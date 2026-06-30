#!/usr/bin/env python3
"""Audit safe Vulkan command submission batching opportunities."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from parakeet_run.vulkan_command_batching import (
    audit_command_batching_edges,
    summarize_command_batching_plan,
    write_command_batching_report,
)


def _default_model_path() -> str | None:
    return os.environ.get("PARAKEET_TEST_MODEL_PATH")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", nargs="?", default=_default_model_path())
    parser.add_argument(
        "--phase-report",
        type=Path,
        default=Path("docs/vulkan-kernel-phase-timing.json"),
        help="Phase timing JSON used to confirm submit/wait cost.",
    )
    parser.add_argument("--json-out", type=Path, default=Path("docs/vulkan-command-batching-plan.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("docs/vulkan-command-batching-plan.md"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path:
        raise SystemExit("model_path is required or set PARAKEET_TEST_MODEL_PATH")

    phase_report = json.loads(args.phase_report.read_text()) if args.phase_report.exists() else None
    edges = audit_command_batching_edges(Path(args.model_path))
    report = summarize_command_batching_plan(edges, phase_report)
    report.update(
        {
            "model_path": str(args.model_path),
            "phase_report_path": str(args.phase_report) if phase_report is not None else None,
            "edge_examples": [edge.__dict__ for edge in edges[:20]],
        }
    )
    write_command_batching_report(report, args.json_out, args.markdown_out)
    print(f"combined_wait_ms: {report['phase_estimate_us']['combined_wait_us'] / 1000:.3f}")
    print(f"batchable_now_edges: {report['batchable_now_edges']} / {report['total_projection_edges']}")
    print(f"safe_adjacent_command_region_found: {report['safe_adjacent_command_region_found']}")
    print(f"Wrote JSON report: {args.json_out}")
    print(f"Wrote Markdown report: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
