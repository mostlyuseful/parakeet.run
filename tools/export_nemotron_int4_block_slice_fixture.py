#!/usr/bin/env python3
"""Materialize a Nemotron int4 feed-forward block-slice parity fixture.

This is offline reference tooling for the no-ORT C++ encoder path. It reads the
custom artifact produced by ``export_nemotron_int4_cpp_artifact.py`` and computes
one real block slice in NumPy:

LayerNorm -> MatMulNBits int4 linear1 -> SiLU -> MatMulNBits int4 linear2 -> scaled residual add

The default node/tensor names target Nemotron layer 0 feed_forward1. The tool does
not import ONNX Runtime.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_LAYER_NORM_WEIGHT = "layers.0.norm_feed_forward1.weight"
DEFAULT_LAYER_NORM_BIAS = "layers.0.norm_feed_forward1.bias"
DEFAULT_LINEAR1_NODE = "/layers.0/feed_forward1/linear1/MatMul_Q4"
DEFAULT_LINEAR2_NODE = "/layers.0/feed_forward1/linear2/MatMul_Q4"


@dataclass(frozen=True)
class FixtureReport:
    artifact_dir: str
    output_npz: str
    graph_label: str
    input_shape: tuple[int, int]
    output_shape: tuple[int, int]
    layer_norm_weight: str
    layer_norm_bias: str
    linear1_node: str
    linear2_node: str
    residual_scale: float
    layer_norm_epsilon: float
    default_zero_point: int
    input_seed: int
    output_sum: float
    output_mean: float
    output_std: float


def _graph(manifest: dict[str, Any], label: str) -> dict[str, Any]:
    for graph in manifest["graphs"]:
        if graph["label"] == label:
            return graph
    raise ValueError(f"artifact manifest has no graph label {label!r}")


def _tensor_record(graph: dict[str, Any], name: str) -> dict[str, Any]:
    for tensor in graph["tensors"]:
        if tensor["name"] == name:
            return tensor
    raise ValueError(f"artifact graph {graph['label']!r} has no tensor {name!r}")


def _matmul_record(graph: dict[str, Any], node_name: str) -> dict[str, Any]:
    for matmul in graph["matmul_nbits"]:
        if matmul["node_name"] == node_name:
            return matmul
    raise ValueError(f"artifact graph {graph['label']!r} has no MatMulNBits node {node_name!r}")


def _load_tensor(artifact_dir: Path, graph: dict[str, Any], name: str) -> np.ndarray:
    record = _tensor_record(graph, name)
    dtype = np.dtype(record["numpy_dtype"])
    payload = artifact_dir.joinpath(record["file"]).read_bytes()
    return np.frombuffer(payload, dtype=dtype).reshape(tuple(record["shape"])).copy()


def _unpack_int4(byte: int, index: int) -> int:
    return (byte & 0x0F) if index % 2 == 0 else ((byte >> 4) & 0x0F)


def dequantize_matmul_weight(
    artifact_dir: Path,
    graph: dict[str, Any],
    node_name: str,
    *,
    default_zero_point: int = 8,
) -> np.ndarray:
    """Return dequantized MatMulNBits weight shaped [K, N]."""

    matmul = _matmul_record(graph, node_name)
    bits = int(matmul["bits"])
    if bits != 4:
        raise ValueError(f"only 4-bit MatMulNBits is supported, got {bits}")
    k_size = int(matmul["k"])
    n_size = int(matmul["n"])
    block_size = int(matmul["block_size"])
    if block_size <= 0 or block_size % 2 != 0:
        raise ValueError(f"unsupported block_size: {block_size}")
    blocks = (k_size + block_size - 1) // block_size
    bytes_per_block = block_size // 2
    packed = _load_tensor(artifact_dir, graph, matmul["weight"]).astype(np.uint8, copy=False).reshape(-1)
    scales = _load_tensor(artifact_dir, graph, matmul["scales"]).astype(np.float32, copy=False).reshape(n_size, blocks)
    if matmul.get("zero_points"):
        zero_points = _load_tensor(artifact_dir, graph, matmul["zero_points"]).astype(np.uint8, copy=False).reshape(-1)
    else:
        zero_points = np.array([], dtype=np.uint8)
    expected_bytes = n_size * blocks * bytes_per_block
    if packed.size != expected_bytes:
        raise ValueError(f"unexpected packed weight size for {node_name}: {packed.size} != {expected_bytes}")
    weight = np.empty((k_size, n_size), dtype=np.float32)
    for n_idx in range(n_size):
        for k_idx in range(k_size):
            block = k_idx // block_size
            offset = k_idx % block_size
            packed_index = n_idx * blocks * bytes_per_block + block * bytes_per_block + offset // 2
            q_value = float(_unpack_int4(int(packed[packed_index]), offset))
            if zero_points.size == 0:
                zero_point = float(default_zero_point)
            elif zero_points.size == n_size * blocks:
                zero_point = float(int(zero_points[n_idx * blocks + block]) & 0x0F)
            else:
                packed_blocks = (blocks + 1) // 2
                zero_point = float(_unpack_int4(int(zero_points[n_idx * packed_blocks + block // 2]), block))
            weight[k_idx, n_idx] = (q_value - zero_point) * scales[n_idx, block]
    return weight


def feed_forward_residual_reference(
    inputs: np.ndarray,
    *,
    artifact_dir: Path,
    graph: dict[str, Any],
    layer_norm_weight: str,
    layer_norm_bias: str,
    linear1_node: str,
    linear2_node: str,
    residual_scale: float,
    layer_norm_epsilon: float,
    default_zero_point: int,
) -> np.ndarray:
    weight = _load_tensor(artifact_dir, graph, layer_norm_weight).astype(np.float32, copy=False)
    bias = _load_tensor(artifact_dir, graph, layer_norm_bias).astype(np.float32, copy=False)
    linear1 = dequantize_matmul_weight(artifact_dir, graph, linear1_node, default_zero_point=default_zero_point)
    linear2 = dequantize_matmul_weight(artifact_dir, graph, linear2_node, default_zero_point=default_zero_point)
    mean = inputs.mean(axis=1, keepdims=True)
    variance = ((inputs - mean) ** 2).mean(axis=1, keepdims=True)
    normalized = (inputs - mean) / np.sqrt(variance + layer_norm_epsilon)
    normalized = normalized * weight + bias
    hidden = normalized @ linear1
    activated = hidden / (1.0 + np.exp(-hidden))
    projected = activated @ linear2
    return inputs + residual_scale * projected


def write_fixture(
    *,
    artifact_dir: Path,
    output_npz: Path,
    graph_label: str,
    rows: int,
    seed: int,
    layer_norm_weight: str = DEFAULT_LAYER_NORM_WEIGHT,
    layer_norm_bias: str = DEFAULT_LAYER_NORM_BIAS,
    linear1_node: str = DEFAULT_LINEAR1_NODE,
    linear2_node: str = DEFAULT_LINEAR2_NODE,
    residual_scale: float = 0.5,
    layer_norm_epsilon: float = 1.0e-5,
    default_zero_point: int = 8,
) -> FixtureReport:
    manifest = json.loads(artifact_dir.joinpath("manifest.json").read_text(encoding="utf-8"))
    graph = _graph(manifest, graph_label)
    linear1 = _matmul_record(graph, linear1_node)
    input_size = int(linear1["k"])
    rng = np.random.default_rng(seed)
    inputs = rng.normal(loc=0.0, scale=0.25, size=(rows, input_size)).astype(np.float32)
    expected = feed_forward_residual_reference(
        inputs,
        artifact_dir=artifact_dir,
        graph=graph,
        layer_norm_weight=layer_norm_weight,
        layer_norm_bias=layer_norm_bias,
        linear1_node=linear1_node,
        linear2_node=linear2_node,
        residual_scale=residual_scale,
        layer_norm_epsilon=layer_norm_epsilon,
        default_zero_point=default_zero_point,
    ).astype(np.float32)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_npz,
        inputs=inputs,
        expected=expected,
        graph_label=np.array(graph_label),
        layer_norm_weight=np.array(layer_norm_weight),
        layer_norm_bias=np.array(layer_norm_bias),
        linear1_node=np.array(linear1_node),
        linear2_node=np.array(linear2_node),
        residual_scale=np.array(residual_scale, dtype=np.float32),
        layer_norm_epsilon=np.array(layer_norm_epsilon, dtype=np.float32),
        default_zero_point=np.array(default_zero_point, dtype=np.int32),
    )
    return FixtureReport(
        artifact_dir=str(artifact_dir),
        output_npz=str(output_npz),
        graph_label=graph_label,
        input_shape=tuple(int(dim) for dim in inputs.shape),
        output_shape=tuple(int(dim) for dim in expected.shape),
        layer_norm_weight=layer_norm_weight,
        layer_norm_bias=layer_norm_bias,
        linear1_node=linear1_node,
        linear2_node=linear2_node,
        residual_scale=residual_scale,
        layer_norm_epsilon=layer_norm_epsilon,
        default_zero_point=default_zero_point,
        input_seed=seed,
        output_sum=float(expected.sum()),
        output_mean=float(expected.mean()),
        output_std=float(expected.std()),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--graph-label", choices={"steady", "step0"}, default="steady")
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layer-norm-weight", default=DEFAULT_LAYER_NORM_WEIGHT)
    parser.add_argument("--layer-norm-bias", default=DEFAULT_LAYER_NORM_BIAS)
    parser.add_argument("--linear1-node", default=DEFAULT_LINEAR1_NODE)
    parser.add_argument("--linear2-node", default=DEFAULT_LINEAR2_NODE)
    parser.add_argument("--residual-scale", type=float, default=0.5)
    parser.add_argument("--layer-norm-epsilon", type=float, default=1.0e-5)
    parser.add_argument("--default-zero-point", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = write_fixture(
        artifact_dir=args.artifact_dir,
        output_npz=args.output_npz,
        graph_label=args.graph_label,
        rows=args.rows,
        seed=args.seed,
        layer_norm_weight=args.layer_norm_weight,
        layer_norm_bias=args.layer_norm_bias,
        linear1_node=args.linear1_node,
        linear2_node=args.linear2_node,
        residual_scale=args.residual_scale,
        layer_norm_epsilon=args.layer_norm_epsilon,
        default_zero_point=args.default_zero_point,
    )
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
