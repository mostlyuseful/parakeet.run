#!/usr/bin/env python3
"""Compare CPU and explicit Vulkan ONNX boundary tensors/logits for one fixture."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from parakeet_run.config import Precision
from parakeet_run.tensor_parity import DEFAULT_TENSOR_ATOL, DEFAULT_TENSOR_RTOL
from parakeet_run.vulkan_tensor_parity import (
    format_vulkan_tensor_parity_report,
    run_vulkan_tensor_parity,
    write_failure_diagnostics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_PATH = REPO_ROOT / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"


def _default_model_path() -> Path | None:
    for env_name in ("PARAKEET_TEST_MODEL_PATH", "PARAKEET_MODEL_PATH"):
        value = os.environ.get(env_name)
        if value:
            return Path(value)
    return None


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio_path",
        nargs="?",
        type=Path,
        default=Path(os.environ.get("PARAKEET_TEST_AUDIO_PATH", DEFAULT_AUDIO_PATH)),
        help="audio fixture to compare; defaults to PARAKEET_TEST_AUDIO_PATH or the committed LibriSpeech fixture",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=_default_model_path(),
        help="local ONNX Parakeet export; defaults to PARAKEET_TEST_MODEL_PATH or PARAKEET_MODEL_PATH",
    )
    parser.add_argument("--precision", choices=[Precision.fp32.value], default=Precision.fp32.value)
    parser.add_argument("--atol", type=float, default=DEFAULT_TENSOR_ATOL)
    parser.add_argument("--rtol", type=float, default=DEFAULT_TENSOR_RTOL)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--json-out", type=Path, help="optional path to write machine-readable JSON")
    parser.add_argument(
        "--diagnostics-dir",
        type=Path,
        help="optional directory for failure JSON plus CPU/Vulkan NPZ tensor dumps",
    )
    parser.add_argument(
        "--no-fail-on-mismatch",
        action="store_true",
        help="return 0 even when transcript/tensor parity mismatches are found",
    )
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
        report, cpu_capture, vulkan_capture = run_vulkan_tensor_parity(
            audio_path=args.audio_path,
            model_path=args.model_path,
            precision=Precision(args.precision),
            atol=args.atol,
            rtol=args.rtol,
        )
        should_write_diagnostics = args.diagnostics_dir is not None and not report.all_passed
        if should_write_diagnostics:
            diagnostics = write_failure_diagnostics(
                diagnostics_dir=args.diagnostics_dir,
                report=report,
                cpu_capture=cpu_capture,
                vulkan_capture=vulkan_capture,
            )
            report = replace(report, diagnostics=diagnostics)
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
        print(format_vulkan_tensor_parity_report(report))

    mismatch = (not report.transcript_comparison.exact_match) or (not report.all_passed)
    return 1 if mismatch and not args.no_fail_on_mismatch else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
