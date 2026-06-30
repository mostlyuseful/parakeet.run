#!/usr/bin/env python3
"""Run an opt-in CPU vs Vulkan smoke benchmark for the first encoder partition."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from parakeet_run.benchmark import format_smoke_benchmark_report, run_onnx_cpu_vulkan_smoke_benchmark
from parakeet_run.config import Precision

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_PATH = REPO_ROOT / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio_path",
        nargs="?",
        type=Path,
        default=Path(os.environ.get("PARAKEET_TEST_AUDIO_PATH", DEFAULT_AUDIO_PATH)),
        help="audio fixture to benchmark; defaults to PARAKEET_TEST_AUDIO_PATH or the committed LibriSpeech fixture",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(os.environ["PARAKEET_TEST_MODEL_PATH"])
        if os.environ.get("PARAKEET_TEST_MODEL_PATH")
        else Path(os.environ["PARAKEET_MODEL_PATH"])
        if os.environ.get("PARAKEET_MODEL_PATH")
        else None,
        help="local ONNX Parakeet export; defaults to PARAKEET_TEST_MODEL_PATH or PARAKEET_MODEL_PATH",
    )
    parser.add_argument("--precision", choices=[Precision.fp32.value], default=Precision.fp32.value)
    parser.add_argument("--iterations", type=int, default=3, help="timed steady-state recognize iterations")
    parser.add_argument("--warmup-iterations", type=int, default=1, help="untimed warmup recognize iterations")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--json-out", type=Path, help="optional path to write machine-readable JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.model_path is None:
        print("set PARAKEET_TEST_MODEL_PATH/PARAKEET_MODEL_PATH or pass --model-path", file=sys.stderr)
        return 2
    if not args.audio_path.is_file():
        print(f"audio fixture does not exist: {args.audio_path}", file=sys.stderr)
        return 2

    try:
        report = run_onnx_cpu_vulkan_smoke_benchmark(
            input_path=str(args.audio_path),
            model_path=args.model_path,
            precision=Precision(args.precision),
            iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
        )
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    payload = report.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_smoke_benchmark_report(report))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
