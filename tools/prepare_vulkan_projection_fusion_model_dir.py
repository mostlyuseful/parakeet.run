#!/usr/bin/env python3
"""Prepare a full Parakeet model directory with the audited projection-fusion rewrite applied to encoder-model.onnx."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from parakeet_run.vulkan_projection_fusion import rewrite_projection_elementwise_fusion_model


def _hardlink_or_copy(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--ops", default="Add,Mul", help="comma-separated audited ops to fuse; default Add,Mul")
    args = parser.parse_args()

    if not args.model_dir.is_dir():
        raise SystemExit(f"model_dir must be a directory: {args.model_dir}")
    if args.output_dir.exists():
        raise SystemExit(f"output_dir already exists: {args.output_dir}")
    if not (args.model_dir / "encoder-model.onnx").is_file():
        raise SystemExit(f"encoder-model.onnx not found under: {args.model_dir}")

    include_ops = {part.strip() for part in args.ops.split(",") if part.strip()}
    if not include_ops:
        raise SystemExit("at least one op must be selected")

    shutil.copytree(args.model_dir, args.output_dir, copy_function=_hardlink_or_copy)
    result = rewrite_projection_elementwise_fusion_model(
        args.model_dir,
        args.output_dir / "encoder-model.onnx",
        include_ops=include_ops,
    )

    print(f"prepared model dir: {args.output_dir}")
    print(f"rewritten nodes: {result.rewritten_nodes}")
    print(f"rewritten op counts: {result.rewritten_op_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
