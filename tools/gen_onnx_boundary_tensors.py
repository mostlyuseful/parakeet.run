#!/usr/bin/env python3
"""Generate ONNX boundary tensor baselines for a local Parakeet fixture."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from parakeet_run.config import Precision, Provider
from parakeet_run.tensor_parity import capture_onnx_boundary_tensors, write_tensor_baseline

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tests/fixtures/tensor_baselines"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_path", type=Path, help="audio fixture to capture")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(os.environ["PARAKEET_TEST_MODEL_PATH"]) if os.environ.get("PARAKEET_TEST_MODEL_PATH") else None,
        help="local ONNX Parakeet export; defaults to PARAKEET_TEST_MODEL_PATH",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--provider", choices=[Provider.cpu.value], default=Provider.cpu.value)
    parser.add_argument("--precision", choices=[Precision.fp32.value], default=Precision.fp32.value)
    parser.add_argument("--json", action="store_true", help="print output paths as JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.model_path is None:
        print("set PARAKEET_TEST_MODEL_PATH or pass --model-path", file=sys.stderr)
        return 2
    if not args.audio_path.is_file():
        print(f"audio fixture does not exist: {args.audio_path}", file=sys.stderr)
        return 2

    capture = capture_onnx_boundary_tensors(
        audio_path=args.audio_path,
        model_path=args.model_path,
        precision=Precision(args.precision),
        provider=Provider(args.provider),
    )
    stem = args.audio_path.stem
    metadata_path = args.output_dir / f"{stem}.onnx-boundary.json"
    npz_path = args.output_dir / f"{stem}.onnx-boundary.npz"
    write_tensor_baseline(metadata_path=metadata_path, npz_path=npz_path, capture=capture)

    if args.json:
        print(json.dumps({"metadata_path": str(metadata_path), "npz_path": str(npz_path)}, indent=2))
    else:
        print(metadata_path)
        print(npz_path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
