#!/usr/bin/env python3
"""Audit post-fusion Reshape -> Transpose layout residency opportunities."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from parakeet_run.vulkan_projection_fusion import rewrite_projection_multi_output_mul_fusion_model
from parakeet_run.vulkan_reshape_transpose_frontier import (
    audit_reshape_transpose_frontier,
    summarize_reshape_transpose_frontier,
    write_reshape_transpose_frontier_report,
)


def _default_model_path() -> str | None:
    return os.environ.get("PARAKEET_TEST_MODEL_PATH")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", nargs="?", default=_default_model_path())
    parser.add_argument(
        "--rewrite",
        choices=["none", "projection-silu"],
        default="projection-silu",
        help="optionally audit a temporary graph-rewritten model variant",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("docs/vulkan-reshape-transpose-frontier.json"),
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=Path("docs/vulkan-reshape-transpose-frontier.md"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path:
        raise SystemExit("model_path is required or set PARAKEET_TEST_MODEL_PATH")

    source_model_path = Path(args.model_path)
    with tempfile.TemporaryDirectory() as tmpdir:
        audited_model_path = source_model_path
        if args.rewrite == "projection-silu":
            audited_model_path = Path(tmpdir) / "encoder-model.onnx"
            rewrite_projection_multi_output_mul_fusion_model(source_model_path, audited_model_path)

        patterns = audit_reshape_transpose_frontier(audited_model_path)
        report = summarize_reshape_transpose_frontier(patterns)
        report.update(
            {
                "model_path": str(source_model_path),
                "audited_model_path": "<temporary projection-silu rewrite>"
                if args.rewrite != "none"
                else str(source_model_path),
                "rewrite": args.rewrite,
                "pattern_examples": [pattern.__dict__ for pattern in patterns[:20]],
            }
        )

    write_reshape_transpose_frontier_report(report, args.json_out, args.markdown_out)
    print(f"reshape_transpose_patterns: {report['reshape_transpose_patterns']}")
    print(f"layout_chain_candidates: {report['layout_chain_candidates']}")
    print(f"recommended_target: {report['recommendation']['target']}")
    print(f"Wrote JSON report: {args.json_out}")
    print(f"Wrote Markdown report: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
