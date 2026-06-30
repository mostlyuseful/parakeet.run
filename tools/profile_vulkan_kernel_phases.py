#!/usr/bin/env python3
"""Collect opt-in Vulkan MatMul/Add/Mul phase timings from the custom ORT wheel."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from parakeet_run.vulkan_phase_timing import (
    aggregate_phase_events,
    load_phase_events,
    phase_report_to_markdown,
)


def _default_model_path() -> str | None:
    return os.environ.get("PARAKEET_TEST_MODEL_PATH")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", nargs="?", default=_default_model_path())
    parser.add_argument("--provider", default="VulkanExecutionProvider")
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--runs", type=int, default=1, help="Number of encoder runs to profile in one ORT session")
    parser.add_argument("--warmup-runs", type=int, default=0, help="Untimed encoder runs before measured phase events")
    parser.add_argument("--json-out", type=Path, default=Path("docs/vulkan-kernel-phase-timing.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("docs/vulkan-kernel-phase-timing.md"))
    parser.add_argument("--keep-raw-log", action="store_true")
    parser.add_argument("--raw-log-out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path:
        print("model_path is required or set PARAKEET_TEST_MODEL_PATH", file=sys.stderr)
        return 2

    raw_log_path = args.raw_log_out
    with tempfile.TemporaryDirectory(prefix="parakeet-vulkan-phases-") as tmpdir:
        tmp = Path(tmpdir)
        if raw_log_path is None:
            raw_log_path = tmp / "vulkan-phase-timing.jsonl"
        assignment_path = tmp / "assignment.json"
        env = os.environ.copy()
        env["PARAKEET_VULKAN_PHASE_TIMING"] = str(raw_log_path)
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("verify_vulkan_encoder_assignment.py")),
            str(args.model_path),
            "--provider",
            args.provider,
            "--frames",
            str(args.frames),
            "--runs",
            str(args.runs),
            "--warmup-runs",
            str(args.warmup_runs),
            "--json-out",
            str(assignment_path),
        ]
        subprocess.run(cmd, check=True, env=env)

        events = load_phase_events(raw_log_path)
        report = aggregate_phase_events(events)
        report.update(
            {
                "provider": args.provider,
                "model_path": str(args.model_path),
                "frames": args.frames,
                "runs": args.runs,
                "warmup_runs": args.warmup_runs,
                "raw_log_path": str(raw_log_path) if args.keep_raw_log or args.raw_log_out else None,
                "assignment_report": json.loads(assignment_path.read_text()),
                "instrumentation_env": "PARAKEET_VULKAN_PHASE_TIMING",
            }
        )

        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(phase_report_to_markdown(report))
        print(phase_report_to_markdown(report))
        print(f"Wrote JSON report: {args.json_out}")
        print(f"Wrote Markdown summary: {args.markdown_out}")
        if args.keep_raw_log and args.raw_log_out is None:
            print("Raw log was in a temporary directory and was removed; use --raw-log-out to keep it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
