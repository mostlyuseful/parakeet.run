#!/usr/bin/env python3
"""Audit safe Vulkan projection MatMul + Add/Mul fusion patterns."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from parakeet_run.vulkan_projection_fusion import (
    audit_projection_elementwise_fusion,
    summarize_projection_elementwise_fusion,
    write_projection_elementwise_fusion_report,
)


def _default_model_path() -> str | None:
    return os.environ.get("PARAKEET_TEST_MODEL_PATH")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", nargs="?", default=_default_model_path())
    parser.add_argument("--json-out", type=Path, default=Path("docs/vulkan-projection-elementwise-fusion.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("docs/vulkan-projection-elementwise-fusion.md"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path:
        raise SystemExit("model_path is required or set PARAKEET_TEST_MODEL_PATH")

    patterns = audit_projection_elementwise_fusion(Path(args.model_path))
    report = summarize_projection_elementwise_fusion(patterns)
    report.update(
        {
            "model_path": str(args.model_path),
            "pattern_examples": [pattern.__dict__ for pattern in patterns[:20]],
        }
    )
    write_projection_elementwise_fusion_report(report, args.json_out, args.markdown_out)
    print(f"total_patterns: {report['total_patterns']}")
    print(f"safe_fusion_candidates: {report['safe_fusion_candidates']}")
    print(f"consumer_op_counts: {report['consumer_op_counts']}")
    print(f"selected_strategy: {report['decision']['selected_strategy']}")
    print(f"Wrote JSON report: {args.json_out}")
    print(f"Wrote Markdown report: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
