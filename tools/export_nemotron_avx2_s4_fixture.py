#!/usr/bin/env python3
"""Export a real Nemotron MatMulNBits + activation fixture for native AVX2 s4/u8 spikes.

This is an offline helper only. It may use Python and the local C++ graph-plan extension to
materialize representative activation tensors, but the benchmark hot path remains native.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def load_tensor(root: Path, tensor: dict[str, Any]) -> np.ndarray:
    data = np.fromfile(root / tensor["file"], dtype=np.dtype(tensor["numpy_dtype"]))
    return data.reshape(tuple(tensor["shape"]))


def find_matmul(graph: dict[str, Any], node_name: str) -> dict[str, Any]:
    for mm in graph["matmul_nbits"]:
        if mm["node_name"] == node_name:
            return mm
    raise KeyError(f"MatMulNBits node not found: {node_name}")


def make_audio(case: str, frames: int) -> np.ndarray:
    if case == "zero":
        return np.zeros((1, 128, frames), np.float32)
    if case == "random_normal_0p01":
        rng = np.random.default_rng(1234)
        return rng.normal(0.0, 0.01, size=(1, 128, frames)).astype(np.float32)
    if case == "random_normal_1p0":
        rng = np.random.default_rng(1234)
        return rng.normal(0.0, 1.0, size=(1, 128, frames)).astype(np.float32)
    raise ValueError(f"unknown case: {case}")


def materialize_activation(
    artifact: Path, extension_build: Path, graph_label: str, activation_name: str, case: str
) -> np.ndarray:
    sys.path.insert(0, str(extension_build))
    import _nemotron_int4_encoder as ext  # type: ignore

    frames = 41 if graph_label == "steady" else 33
    audio = make_audio(case, frames)
    inputs = {
        "audio_signal": audio,
        "length": np.array([frames], np.int64),
        "cache_last_channel": np.zeros((1, 24, 56, 1024), np.float32),
        "cache_last_time": np.zeros((1, 24, 1024, 8), np.float32),
        "cache_last_channel_len": np.array([0], np.int64),
    }
    result = ext.execute_plan_subset_named(str(artifact), graph_label, inputs, [activation_name])
    activation = np.asarray(result[activation_name], dtype=np.float32)
    if activation.ndim != 3 or activation.shape[0] != 1:
        raise ValueError(f"expected activation [1,M,K], got {activation.shape}")
    return np.ascontiguousarray(activation[0])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=Path(".tmp/nemotron-cpp-int4-graph-plan/artifact"))
    parser.add_argument(
        "--extension-build", type=Path, default=Path(".tmp/nemotron-int4-openblas-release-extension-build")
    )
    parser.add_argument("--graph", default="steady")
    parser.add_argument("--case", choices=["zero", "random_normal_0p01", "random_normal_1p0"], default="zero")
    parser.add_argument("--node", default="/layers.0/feed_forward1/linear1/MatMul_Q4")
    parser.add_argument(
        "--output", type=Path, default=Path(".tmp/nemotron-native-kernels-fixtures/steady_zero_layer0_ffn1")
    )
    args = parser.parse_args()

    manifest = json.loads((args.artifact / "manifest.json").read_text())
    graph = next(g for g in manifest["graphs"] if g["label"] == args.graph)
    tensors = {t["name"]: t for t in graph["tensors"]}
    mm = find_matmul(graph, args.node)
    q4 = np.ascontiguousarray(load_tensor(args.artifact, tensors[mm["weight"]]), dtype=np.uint8)
    scales = np.ascontiguousarray(load_tensor(args.artifact, tensors[mm["scales"]]), dtype=np.float32)
    activation = materialize_activation(args.artifact, args.extension_build, args.graph, mm["input"], args.case)

    if activation.shape != (4, int(mm["k"])):
        raise ValueError(f"expected activation shape (4,{mm['k']}), got {activation.shape}")
    if q4.shape != (int(mm["n"]), int(mm["k"]) // int(mm["block_size"]), int(mm["block_size"]) // 2):
        raise ValueError(f"unexpected q4 shape {q4.shape}")
    if scales.shape != (int(mm["n"]), int(mm["k"]) // int(mm["block_size"])):
        raise ValueError(f"unexpected scale shape {scales.shape}")

    args.output.mkdir(parents=True, exist_ok=True)
    q4.tofile(args.output / "weight_q4_u8.bin")
    scales.tofile(args.output / "scales_f32.bin")
    activation.tofile(args.output / "activation_f32.bin")
    stats = {
        "graph": args.graph,
        "case": args.case,
        "node": args.node,
        "activation_name": mm["input"],
        "m": int(activation.shape[0]),
        "k": int(mm["k"]),
        "n": int(mm["n"]),
        "block_size": int(mm["block_size"]),
        "q4_shape": list(q4.shape),
        "scales_shape": list(scales.shape),
        "activation_shape": list(activation.shape),
        "activation_min": float(activation.min()),
        "activation_max": float(activation.max()),
        "activation_p99_9": float(np.percentile(activation, 99.9)),
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
    }
    (args.output / "meta.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
