"""Utilities for Vulkan kernel phase-timing reports."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

PHASE_KEYS = ("buffer_us", "upload_us", "setup_us", "submit_wait_us", "download_us")
UPLOAD_DETAIL_KEYS = ("lhs_upload_us", "rhs_upload_us")


@dataclass(frozen=True)
class VulkanPhaseEvent:
    op: str
    provider: str
    elements: int
    input_bytes: int
    output_bytes: int
    lhs_input_bytes: int = 0
    rhs_input_bytes: int = 0
    rhs_upload_bytes: int = 0
    buffer_us: int = 0
    upload_us: int = 0
    lhs_upload_us: int = 0
    rhs_upload_us: int = 0
    setup_us: int = 0
    submit_wait_us: int = 0
    download_us: int = 0
    total_us: int = 0
    rhs_upload_skipped: bool = False

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "VulkanPhaseEvent":
        return cls(
            op=str(raw["op"]),
            provider=str(raw.get("provider", "VulkanExecutionProvider")),
            elements=int(raw.get("elements", 0)),
            input_bytes=int(raw.get("input_bytes", 0)),
            output_bytes=int(raw.get("output_bytes", 0)),
            lhs_input_bytes=int(raw.get("lhs_input_bytes", 0)),
            rhs_input_bytes=int(raw.get("rhs_input_bytes", 0)),
            rhs_upload_bytes=int(raw.get("rhs_upload_bytes", 0)),
            buffer_us=int(raw.get("buffer_us", 0)),
            upload_us=int(raw.get("upload_us", 0)),
            lhs_upload_us=int(raw.get("lhs_upload_us", 0)),
            rhs_upload_us=int(raw.get("rhs_upload_us", 0)),
            setup_us=int(raw.get("setup_us", 0)),
            submit_wait_us=int(raw.get("submit_wait_us", 0)),
            download_us=int(raw.get("download_us", 0)),
            total_us=int(raw.get("total_us", 0)),
            rhs_upload_skipped=bool(raw.get("rhs_upload_skipped", False)),
        )


def load_phase_events(path: Path) -> list[VulkanPhaseEvent]:
    events: list[VulkanPhaseEvent] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(VulkanPhaseEvent.from_mapping(json.loads(line)))
    return events


def aggregate_phase_events(events: Iterable[VulkanPhaseEvent]) -> dict[str, Any]:
    grouped: dict[str, list[VulkanPhaseEvent]] = defaultdict(list)
    for event in events:
        grouped[event.op].append(event)

    ops: dict[str, Any] = {}
    for op, op_events in sorted(grouped.items()):
        count = len(op_events)
        phase_totals = {phase: sum(getattr(event, phase) for event in op_events) for phase in PHASE_KEYS}
        total_us = sum(event.total_us for event in op_events)
        largest_phase = max(PHASE_KEYS, key=lambda phase: phase_totals[phase]) if count else None
        upload_detail_totals = {
            phase: sum(getattr(event, phase) for event in op_events) for phase in UPLOAD_DETAIL_KEYS
        }
        ops[op] = {
            "count": count,
            "total_us": total_us,
            "avg_total_us": total_us / count if count else 0.0,
            "phase_totals_us": phase_totals,
            "phase_avg_us": {phase: phase_totals[phase] / count if count else 0.0 for phase in PHASE_KEYS},
            "upload_detail_totals_us": upload_detail_totals,
            "upload_detail_avg_us": {
                phase: upload_detail_totals[phase] / count if count else 0.0 for phase in UPLOAD_DETAIL_KEYS
            },
            "largest_phase": largest_phase,
            "input_bytes": sum(event.input_bytes for event in op_events),
            "output_bytes": sum(event.output_bytes for event in op_events),
            "lhs_input_bytes": sum(event.lhs_input_bytes for event in op_events),
            "rhs_input_bytes": sum(event.rhs_input_bytes for event in op_events),
            "rhs_upload_bytes": sum(event.rhs_upload_bytes for event in op_events),
            "rhs_upload_skipped_count": sum(1 for event in op_events if event.rhs_upload_skipped),
        }

    return {"event_count": sum(op["count"] for op in ops.values()), "ops": ops}


def phase_report_to_markdown(report: dict[str, Any]) -> str:
    lines = ["# Vulkan kernel phase-timing report", ""]
    if provider := report.get("provider"):
        lines.append(f"provider: {provider}")
    if model_path := report.get("model_path"):
        lines.append(f"model_path: {model_path}")
    if frames := report.get("frames"):
        lines.append(f"frames: {frames}")
    if warmup_runs := report.get("warmup_runs"):
        lines.append(f"warmup_runs: {warmup_runs}")
    if runs := report.get("runs"):
        lines.append(f"runs: {runs}")
    if instrumentation_env := report.get("instrumentation_env"):
        lines.append(f"instrumentation_env: `{instrumentation_env}`")
    lines.extend(
        [
            "",
            "Run with the custom ORT wheel installed:",
            "",
            "```bash",
            "PARAKEET_TEST_MODEL_PATH=/path/to/parakeet-tdt-0.6b-v3-onnx \\",
            "  uv run --no-sync tools/profile_vulkan_kernel_phases.py --frames 256 --warmup-runs 1 --runs 1",
            "```",
            "",
            "Instrumentation is disabled unless `PARAKEET_VULKAN_PHASE_TIMING` is set by the profiling tool.",
            "",
            f"events: {report.get('event_count', 0)}",
            "",
        ]
    )
    header = (
        "| op | count | total ms | avg us | largest phase | buffer ms | upload ms | lhs upload ms | "
        "rhs upload ms | setup ms | submit/wait ms | download ms | rhs upload skipped |"
    )
    lines.extend(
        [
            header,
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    row_template = (
        "| {op} | {count} | {total_ms:.3f} | {avg:.1f} | {largest} | "
        "{buffer:.3f} | {upload:.3f} | {lhs_upload:.3f} | {rhs_upload:.3f} | {setup:.3f} | "
        "{submit:.3f} | {download:.3f} | {rhs_skipped} |"
    )
    for op, info in report.get("ops", {}).items():
        phases = info["phase_totals_us"]
        upload_details = info.get("upload_detail_totals_us", {})
        lines.append(
            row_template.format(
                op=op,
                count=info["count"],
                total_ms=info["total_us"] / 1000,
                avg=info["avg_total_us"],
                largest=info["largest_phase"],
                buffer=phases["buffer_us"] / 1000,
                upload=phases["upload_us"] / 1000,
                lhs_upload=upload_details.get("lhs_upload_us", 0) / 1000,
                rhs_upload=upload_details.get("rhs_upload_us", 0) / 1000,
                setup=phases["setup_us"] / 1000,
                submit=phases["submit_wait_us"] / 1000,
                download=phases["download_us"] / 1000,
                rhs_skipped=info.get("rhs_upload_skipped_count", 0),
            )
        )
    lines.append("")
    return "\n".join(lines)
