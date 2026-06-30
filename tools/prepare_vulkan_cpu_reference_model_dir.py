#!/usr/bin/env python3
"""Prepare a CPU-loadable reference model dir by expanding custom Vulkan rewrite ops back to standard ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

from parakeet_run.vulkan_rewrite_reference import prepare_cpu_reference_model_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    output_dir = prepare_cpu_reference_model_dir(args.model_dir, args.output_dir)
    print(f"prepared cpu reference model dir: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
