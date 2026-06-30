"""Utilities for Vulkan CPU tensor residency trace reports."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class VulkanResidencyTraceEvent:
    op: str
    provider: str
    input0: int
    input1: int
    output: int
    input0_elements: int
    input1_elements: int
    output_elements: int
    host_glue: bool = False
    host_copy: bool = False
    resident_input: bool = False
    deferred_wait: bool = False
    materialization_reason: str = "none"
    output_layout: str | None = None
    output_shape: tuple[int, ...] = ()
    output_owns_device_buffer: bool = False
    output_aliases_runtime_buffer: bool = True
    cache_invalidated: bool = False
    cache_invalidation_reason: str = "none"
    cache_replaced: bool = False

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "VulkanResidencyTraceEvent":
        return cls(
            op=str(raw["op"]),
            provider=str(raw.get("provider", "VulkanExecutionProvider")),
            input0=int(raw.get("input0", 0)),
            input1=int(raw.get("input1", 0)),
            output=int(raw.get("output", 0)),
            input0_elements=int(raw.get("input0_elements", 0)),
            input1_elements=int(raw.get("input1_elements", 0)),
            output_elements=int(raw.get("output_elements", 0)),
            host_glue=bool(raw.get("host_glue", False)),
            host_copy=bool(raw.get("host_copy", False)),
            resident_input=bool(raw.get("resident_input", False)),
            deferred_wait=bool(raw.get("deferred_wait", False)),
            materialization_reason=str(raw.get("materialization_reason", "none")),
            output_layout=(str(raw["output_layout"]) if raw.get("output_layout") is not None else None),
            output_shape=tuple(int(v) for v in raw.get("output_shape", [])),
            output_owns_device_buffer=bool(raw.get("output_owns_device_buffer", False)),
            output_aliases_runtime_buffer=bool(raw.get("output_aliases_runtime_buffer", True)),
            cache_invalidated=bool(raw.get("cache_invalidated", False)),
            cache_invalidation_reason=str(raw.get("cache_invalidation_reason", "none")),
            cache_replaced=bool(raw.get("cache_replaced", False)),
        )


def load_residency_trace_events(path: Path) -> list[VulkanResidencyTraceEvent]:
    if not path.exists():
        return []
    events: list[VulkanResidencyTraceEvent] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(VulkanResidencyTraceEvent.from_mapping(json.loads(line)))
    return events


def summarize_residency_trace(events: Iterable[VulkanResidencyTraceEvent]) -> dict[str, Any]:
    event_list = list(events)
    matmul_outputs: dict[int, VulkanResidencyTraceEvent] = {}
    matmul_output_events = 0
    matmul_output_event_bytes = 0
    consumer_matches: Counter[str] = Counter()
    consumer_match_edges = 0
    consumer_matmul_output_bytes = 0
    host_glue_counts: Counter[str] = Counter()
    host_copy_counts: Counter[str] = Counter()
    resident_propagation_counts: Counter[str] = Counter()
    resident_input_counts: Counter[str] = Counter()
    deferred_wait_counts: Counter[str] = Counter()
    materialization_reason_counts: Counter[str] = Counter()
    cache_invalidation_counts: Counter[str] = Counter()
    cache_invalidation_reason_counts: Counter[str] = Counter()
    cache_replaced_counts: Counter[str] = Counter()
    layout_counts: Counter[str] = Counter()
    op_counts: Counter[str] = Counter()

    for event in event_list:
        op_counts[event.op] += 1
        if event.host_glue:
            host_glue_counts[event.op] += 1
        if event.host_copy:
            host_copy_counts[event.op] += 1
        if event.resident_input:
            resident_input_counts[event.op] += 1
        if event.deferred_wait:
            deferred_wait_counts[event.op] += 1
        if event.materialization_reason != "none":
            materialization_reason_counts[event.materialization_reason] += 1
        if event.cache_invalidated:
            cache_invalidation_counts[event.op] += 1
        if event.cache_invalidation_reason != "none":
            cache_invalidation_reason_counts[event.cache_invalidation_reason] += 1
        if event.cache_replaced:
            cache_replaced_counts[event.op] += 1
        if event.output_layout is not None:
            layout_counts[event.output_layout] += 1
        if event.op != "MatMul" and not event.host_glue and not event.host_copy:
            resident_propagation_counts[event.op] += 1

        if event.op == "MatMul":
            matmul_output_events += 1
            matmul_output_event_bytes += event.output_elements * 4
            matmul_outputs[event.output] = event
            continue

        matched = False
        if event.input0 in matmul_outputs:
            matched = True
        if event.input1 and event.input1 in matmul_outputs:
            matched = True
        if matched:
            consumer_matches[event.op] += 1
            consumer_match_edges += 1
            consumer_matmul_output_bytes += event.output_elements * 4

    matmul_output_bytes = sum(event.output_elements * 4 for event in matmul_outputs.values())
    if not event_list:
        interpretation = {
            "matched_consumer_input": "No Vulkan residency trace events were emitted in this run.",
            "next_residency_step": (
                "This usually means the current mode delegated Vulkan-owned work to host/CPU code paths; "
                "enable experimental shader/glue mode to profile device-resident boundaries."
            ),
        }
    else:
        interpretation = {
            "matched_consumer_input": (
                "A consumer input CPU pointer matched a prior Vulkan MatMul output CPU pointer. "
                "This proves the current ORT contract materializes the producer as a CPU tensor before the consumer."
            ),
            "next_residency_step": (
                "Use these producer/consumer identities to attach a device-buffer handle to the MatMul output and "
                "materialize only at incompatible CPU boundaries."
            ),
        }
    return {
        "event_count": len(event_list),
        "op_counts": dict(sorted(op_counts.items())),
        "matmul_output_events": matmul_output_events,
        "matmul_output_event_bytes": matmul_output_event_bytes,
        "unique_matmul_output_addresses": len(matmul_outputs),
        "unique_matmul_output_address_bytes": matmul_output_bytes,
        "consumer_matches": dict(sorted(consumer_matches.items())),
        "consumer_match_edges": consumer_match_edges,
        "consumer_matmul_output_bytes": consumer_matmul_output_bytes,
        "host_glue_counts": dict(sorted(host_glue_counts.items())),
        "host_copy_counts": dict(sorted(host_copy_counts.items())),
        "resident_propagation_counts": dict(sorted(resident_propagation_counts.items())),
        "resident_input_counts": dict(sorted(resident_input_counts.items())),
        "deferred_wait_counts": dict(sorted(deferred_wait_counts.items())),
        "materialization_reason_counts": dict(sorted(materialization_reason_counts.items())),
        "cache_invalidation_counts": dict(sorted(cache_invalidation_counts.items())),
        "cache_invalidation_reason_counts": dict(sorted(cache_invalidation_reason_counts.items())),
        "cache_replaced_counts": dict(sorted(cache_replaced_counts.items())),
        "layout_counts": dict(sorted(layout_counts.items())),
        "interpretation": interpretation,
    }


def residency_trace_report_to_markdown(report: dict[str, Any]) -> str:
    lines = ["# Vulkan residency trace report", ""]
    if provider := report.get("provider"):
        lines.append(f"provider: {provider}")
    if model_path := report.get("model_path"):
        lines.append(f"model_path: {model_path}")
    if frames := report.get("frames"):
        lines.append(f"frames: {frames}")
    if instrumentation_env := report.get("instrumentation_env"):
        lines.append(f"instrumentation_env: `{instrumentation_env}`")
    lines.extend(
        [
            "",
            "This opt-in trace records ORT CPU tensor addresses at Vulkan EP-owned `MatMul`, `Add`, `Mul`, "
            "and `Reshape` kernels.",
            "It is diagnostic only; normal runs do not emit the trace.",
            "",
            f"events: `{report.get('event_count', 0)}`",
            f"MatMul output events observed: `{report.get('matmul_output_events', 0)}`",
            f"unique MatMul output CPU addresses: `{report.get('unique_matmul_output_addresses', 0)}`",
            f"MatMul output bytes materialized through ORT CPU tensors: `{report.get('matmul_output_event_bytes', 0)}`",
            f"consumer inputs matching prior MatMul outputs: `{report.get('consumer_match_edges', 0)}`",
            "",
            "## Operator counts",
            "",
            "| op | events | host glue | host copy | resident input | deferred wait | "
            "cache invalidated | cache replaced | resident/device propagation | "
            "matched MatMul-output inputs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    op_counts = report.get("op_counts", {})
    host_glue = report.get("host_glue_counts", {})
    host_copy = report.get("host_copy_counts", {})
    resident_propagation = report.get("resident_propagation_counts", {})
    resident_inputs = report.get("resident_input_counts", {})
    deferred_waits = report.get("deferred_wait_counts", {})
    cache_invalidations = report.get("cache_invalidation_counts", {})
    cache_replacements = report.get("cache_replaced_counts", {})
    matches = report.get("consumer_matches", {})
    for op, count in op_counts.items():
        lines.append(
            f"| {op} | {count} | {host_glue.get(op, 0)} | {host_copy.get(op, 0)} | "
            f"{resident_inputs.get(op, 0)} | {deferred_waits.get(op, 0)} | "
            f"{cache_invalidations.get(op, 0)} | {cache_replacements.get(op, 0)} | "
            f"{resident_propagation.get(op, 0)} | {matches.get(op, 0)} |"
        )
    lines.extend(
        [
            "",
            "",
            "## Materialization/layout summary",
            "",
            f"materialization reasons: `{report.get('materialization_reason_counts', {})}`",
            f"cache invalidation reasons: `{report.get('cache_invalidation_reason_counts', {})}`",
            f"output layouts: `{report.get('layout_counts', {})}`",
            "",
            "## Interpretation",
            "",
            f"- {report.get('interpretation', {}).get('matched_consumer_input', '')}",
            f"- {report.get('interpretation', {}).get('next_residency_step', '')}",
            "",
        ]
    )
    return "\n".join(lines)
