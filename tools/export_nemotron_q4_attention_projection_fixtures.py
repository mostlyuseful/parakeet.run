#!/usr/bin/env python3
"""Export real Nemotron q4 attention projection fixtures for native fused-q4 spikes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

PROJECTIONS = {
    "q": "/layers.0/self_attn/linear_q/MatMul_Q4",
    "k": "/layers.0/self_attn/linear_k/MatMul_Q4",
    "v": "/layers.0/self_attn/linear_v/MatMul_Q4",
    "out": "/layers.0/self_attn/linear_out/MatMul_Q4",
}


def load_tensor(root: Path, tensor: dict[str, Any]) -> np.ndarray:
    data = np.fromfile(root / tensor["file"], dtype=np.dtype(tensor["numpy_dtype"]))
    return data.reshape(tuple(tensor["shape"]))


def find_matmul(graph: dict[str, Any], node_name: str) -> dict[str, Any]:
    for mm in graph["matmul_nbits"]:
        if mm["node_name"] == node_name:
            return mm
    raise KeyError(f"MatMulNBits node not found: {node_name}")


def representative_activation(projection: str, fixture_npz: Path, k: int) -> np.ndarray:
    fx = np.load(fixture_npz)
    current = np.ascontiguousarray(fx["__Slice_output_0"][0], dtype=np.float32)
    channel = np.ascontiguousarray(fx["__Gather_2_output_0"][0], dtype=np.float32)
    if projection in {"q", "out"}:
        activation = current
    elif projection in {"k", "v"}:
        activation = np.ascontiguousarray(np.concatenate([channel, current], axis=0), dtype=np.float32)
    else:
        raise ValueError(f"unknown projection: {projection}")
    if activation.ndim != 2 or activation.shape[1] != k:
        raise ValueError(f"unexpected activation shape for {projection}: {activation.shape}, expected [M,{k}]")
    return activation


def export_one(
    *,
    artifact: Path,
    graph: dict[str, Any],
    projection: str,
    fixture_npz: Path,
    output_root: Path,
) -> dict[str, Any]:
    tensors = {t["name"]: t for t in graph["tensors"]}
    node = PROJECTIONS[projection]
    mm = find_matmul(graph, node)
    k = int(mm["k"])
    n = int(mm["n"])
    block_size = int(mm["block_size"])
    q4 = np.ascontiguousarray(load_tensor(artifact, tensors[mm["weight"]]), dtype=np.uint8)
    scales = np.ascontiguousarray(load_tensor(artifact, tensors[mm["scales"]]), dtype=np.float32)
    activation = representative_activation(projection, fixture_npz, k)
    if q4.shape != (n, k // block_size, block_size // 2):
        raise ValueError(f"unexpected q4 shape for {projection}: {q4.shape}")
    if scales.shape != (n, k // block_size):
        raise ValueError(f"unexpected scale shape for {projection}: {scales.shape}")
    output = output_root / f"steady_layer0_attn_{projection}"
    output.mkdir(parents=True, exist_ok=True)
    q4.tofile(output / "weight_q4_u8.bin")
    scales.tofile(output / "scales_f32.bin")
    activation.tofile(output / "activation_f32.bin")
    meta = {
        "projection": projection,
        "graph": graph["label"],
        "node": node,
        "activation_name": mm["input"],
        "fixture_activation_source": "current frames for q/out; channel cache + current frames for k/v",
        "m": int(activation.shape[0]),
        "k": k,
        "n": n,
        "block_size": block_size,
        "q4_shape": list(q4.shape),
        "scales_shape": list(scales.shape),
        "activation_shape": list(activation.shape),
        "activation_min": float(activation.min()),
        "activation_max": float(activation.max()),
        "activation_mean": float(activation.mean()),
        "activation_std": float(activation.std()),
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
        "output": str(output),
    }
    (output / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=Path(".tmp/nemotron-cpp-int4-graph-plan/artifact"))
    parser.add_argument("--graph", default="steady")
    parser.add_argument("--fixture-npz", type=Path, default=Path(".tmp/direct_layer0_steady_fixture.npz"))
    parser.add_argument("--output-root", type=Path, default=Path(".tmp/nemotron-native-kernels-fixtures"))
    parser.add_argument(
        "--projection",
        action="append",
        choices=tuple(PROJECTIONS),
        help="projection to export; repeatable",
    )
    args = parser.parse_args()

    manifest = json.loads((args.artifact / "manifest.json").read_text(encoding="utf-8"))
    graph = next(g for g in manifest["graphs"] if g["label"] == args.graph)
    projections = args.projection or ["q", "k", "v", "out"]
    result = [
        export_one(
            artifact=args.artifact,
            graph=graph,
            projection=projection,
            fixture_npz=args.fixture_npz,
            output_root=args.output_root,
        )
        for projection in projections
    ]
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
