#!/usr/bin/env python3
"""Audit residual Add + LayerNormalization Vulkan fusion candidates."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from parakeet_run.vulkan_residual_layernorm_fusion import (
    audit_residual_layernorm_fusion,
    summarize_residual_layernorm_fusion,
    write_residual_layernorm_fusion_report,
)


def _default_model_path() -> str | None:
    return os.environ.get("PARAKEET_TEST_MODEL_PATH")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", nargs="?", default=_default_model_path())
    parser.add_argument("--json-out", type=Path, default=Path("docs/vulkan-residual-layernorm-fusion-audit.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("docs/vulkan-residual-layernorm-fusion-audit.md"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path:
        raise SystemExit("model_path is required or set PARAKEET_TEST_MODEL_PATH")

    patterns = audit_residual_layernorm_fusion(Path(args.model_path))
    report = {
        "model_path": str(args.model_path),
        "summary": summarize_residual_layernorm_fusion(patterns),
    }
    write_residual_layernorm_fusion_report(report, args.json_out, args.markdown_out)
    summary = report["summary"]
    print(f"patterns: {summary['patterns']}")
    print(f"safe_candidates: {summary['safe_candidates']}")
    print(f"skipped_candidates: {summary['skipped_candidates']}")
    print(f"consumer_combo_counts: {summary['consumer_combo_counts']}")
    print(f"Wrote JSON report: {args.json_out}")
    print(f"Wrote Markdown report: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
