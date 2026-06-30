#!/usr/bin/env python3
"""Measure current RSS for Nemotron encoder session layouts in a fresh process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

from parakeet_run.nemotron_onnx_backend import _make_nemotron_ort_session_options_from_env

OUTPUT_NAMES = [
    "outputs",
    "encoded_lengths",
    "cache_last_channel_next",
    "cache_last_time_next",
    "cache_last_channel_next_len",
]


def current_rss_mb() -> float:
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                return float(parts[1]) / 1024.0
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def max_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def make_feeds() -> dict[str, np.ndarray]:
    return {
        "audio_signal": np.zeros((1, 128, 41), dtype=np.float32),
        "length": np.array([41], dtype=np.int64),
        "cache_last_channel": np.zeros((1, 24, 56, 1024), dtype=np.float32),
        "cache_last_time": np.zeros((1, 24, 1024, 8), dtype=np.float32),
        "cache_last_channel_len": np.zeros((1,), dtype=np.int64),
    }


def _encoder_paths(model_path: Path, steady_path: Path | None, step0_path: Path | None) -> tuple[Path, Path]:
    return (
        steady_path or model_path / "encoder-model.onnx",
        step0_path or model_path / "encoder-step0" / "encoder-model.onnx",
    )


def run_separate(
    *,
    model_path: Path,
    steady_path: Path | None,
    step0_path: Path | None,
    providers: list[str],
    warm: bool,
) -> dict[str, Any]:
    options = _make_nemotron_ort_session_options_from_env()
    steady_model, step0_model = _encoder_paths(model_path, steady_path, step0_path)
    started = time.perf_counter()
    steady = ort.InferenceSession(str(steady_model), sess_options=options, providers=providers)
    after_steady = current_rss_mb()
    step0 = ort.InferenceSession(str(step0_model), sess_options=options, providers=providers)
    after_step0 = current_rss_mb()
    feeds = make_feeds()
    if warm:
        step0.run(OUTPUT_NAMES, feeds)
        steady.run(OUTPUT_NAMES, feeds)
    finished = time.perf_counter()
    return {
        "mode": "separate-resident-step0",
        "load_and_warm_seconds": finished - started,
        "current_rss_mb": current_rss_mb(),
        "max_rss_mb": max_rss_mb(),
        "after_steady_rss_mb": after_steady,
        "after_step0_rss_mb": after_step0,
        "warm": warm,
        "session_count": 2,
        "steady_path": str(steady_model),
        "step0_path": str(step0_model),
    }


def _tensor_signature(tensor: onnx.TensorProto) -> tuple[int, tuple[int, ...], str]:
    array = np.ascontiguousarray(numpy_helper.to_array(tensor))
    return (int(tensor.data_type), tuple(int(dim) for dim in array.shape), hashlib.sha256(array.tobytes()).hexdigest())


def _build_external_initializer_options(
    path: Path,
    shared_values: dict[tuple[int, tuple[int, ...], str], tuple[np.ndarray, ort.OrtValue]],
) -> tuple[ort.SessionOptions, list[ort.OrtValue]]:
    options = _make_nemotron_ort_session_options_from_env() or ort.SessionOptions()
    model = onnx.load(path)
    added: list[ort.OrtValue] = []
    for tensor in model.graph.initializer:
        signature = _tensor_signature(tensor)
        if signature not in shared_values:
            array = np.ascontiguousarray(numpy_helper.to_array(tensor))
            shared_values[signature] = (array, ort.OrtValue.ortvalue_from_numpy(array))
        value = shared_values[signature][1]
        options.add_initializer(tensor.name, value)
        added.append(value)
    return options, added


def run_shared_initializers(
    *,
    model_path: Path,
    steady_path: Path | None,
    step0_path: Path | None,
    providers: list[str],
    warm: bool,
) -> dict[str, Any]:
    steady_model, step0_model = _encoder_paths(model_path, steady_path, step0_path)
    started = time.perf_counter()
    shared_values: dict[tuple[int, tuple[int, ...], str], tuple[np.ndarray, ort.OrtValue]] = {}
    steady_options, steady_values = _build_external_initializer_options(steady_model, shared_values)
    after_external_values = current_rss_mb()
    steady = ort.InferenceSession(str(steady_model), sess_options=steady_options, providers=providers)
    after_steady = current_rss_mb()
    step0_options, step0_values = _build_external_initializer_options(step0_model, shared_values)
    after_step0_external_values = current_rss_mb()
    step0 = ort.InferenceSession(str(step0_model), sess_options=step0_options, providers=providers)
    after_step0 = current_rss_mb()
    feeds = make_feeds()
    if warm:
        step0.run(OUTPUT_NAMES, feeds)
        steady.run(OUTPUT_NAMES, feeds)
    finished = time.perf_counter()
    # Keep OrtValues/arrays/options alive until after session construction and warmup.
    keepalive = (shared_values, steady_options, step0_options, steady_values, step0_values, steady, step0)
    return {
        "mode": "separate-sessions-python-shared-initializers",
        "load_and_warm_seconds": finished - started,
        "current_rss_mb": current_rss_mb(),
        "max_rss_mb": max_rss_mb(),
        "after_external_values_rss_mb": after_external_values,
        "after_steady_rss_mb": after_steady,
        "after_step0_external_values_rss_mb": after_step0_external_values,
        "after_step0_rss_mb": after_step0,
        "warm": warm,
        "session_count": 2,
        "unique_external_initializer_count": len(shared_values),
        "steady_path": str(steady_model),
        "step0_path": str(step0_model),
        "_keepalive_count": len(keepalive),
    }


def run_combined(*, combined_path: Path, providers: list[str], warm: bool) -> dict[str, Any]:
    options = _make_nemotron_ort_session_options_from_env()
    started = time.perf_counter()
    session = ort.InferenceSession(str(combined_path), sess_options=options, providers=providers)
    after_load = current_rss_mb()
    feeds = make_feeds()
    if warm:
        session.run(OUTPUT_NAMES, {**feeds, "is_first_chunk": np.array(True)})
        session.run(OUTPUT_NAMES, {**feeds, "is_first_chunk": np.array(False)})
    finished = time.perf_counter()
    return {
        "mode": "combined-if-shared-initializers",
        "load_and_warm_seconds": finished - started,
        "current_rss_mb": current_rss_mb(),
        "max_rss_mb": max_rss_mb(),
        "after_load_rss_mb": after_load,
        "warm": warm,
        "session_count": 1,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices={"separate", "combined", "shared-initializers"}, required=True)
    parser.add_argument("--model-path", type=Path, default=Path(".tmp/nemotron-quant-dynamic-encoder-both-fresh"))
    parser.add_argument("--steady-path", type=Path)
    parser.add_argument("--step0-path", type=Path)
    parser.add_argument("--combined-path", type=Path)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--no-warm", action="store_true")
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    providers = [args.provider]
    if args.mode == "separate":
        result = run_separate(
            model_path=args.model_path,
            steady_path=args.steady_path,
            step0_path=args.step0_path,
            providers=providers,
            warm=not args.no_warm,
        )
    elif args.mode == "shared-initializers":
        result = run_shared_initializers(
            model_path=args.model_path,
            steady_path=args.steady_path,
            step0_path=args.step0_path,
            providers=providers,
            warm=not args.no_warm,
        )
    else:
        if args.combined_path is None:
            raise SystemExit("--combined-path is required for --mode combined")
        result = run_combined(combined_path=args.combined_path, providers=providers, warm=not args.no_warm)
    result["model_path"] = str(args.model_path)
    result["combined_path"] = str(args.combined_path) if args.combined_path is not None else None
    result["provider"] = args.provider
    result["runtime_knobs"] = {
        name: value
        for name in (
            "PARAKEET_NEMOTRON_ORT_INTRA_OP_THREADS",
            "PARAKEET_NEMOTRON_ORT_INTER_OP_THREADS",
            "PARAKEET_NEMOTRON_ORT_EXECUTION_MODE",
            "PARAKEET_NEMOTRON_ORT_GRAPH_OPTIMIZATION",
            "PARAKEET_NEMOTRON_ORT_MEM_PATTERN",
            "PARAKEET_NEMOTRON_ORT_CPU_MEM_ARENA",
            "PARAKEET_NEMOTRON_ORT_DISABLE_PREPACKING",
        )
        if (value := os.environ.get(name)) is not None
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
