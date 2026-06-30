"""Audit helpers for Vulkan command submission batching feasibility."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import onnx
except ImportError:  # pragma: no cover - exercised only in minimal environments
    onnx = None  # type: ignore[assignment]

# Kernels that currently represent audited device command regions in the safe
# stacked path. `VulkanProjectionAttentionMatMul` is included because the
# device-value contract now lets it consume resident Vulkan producer values
# across the ORT-visible boundary.
VULKAN_COMMAND_OPS = frozenset({"MatMul", "VulkanProjectionAttentionMatMul"})
TIMED_VULKAN_COMMAND_OPS = frozenset({"MatMul", "VulkanProjectionAttentionMatMul"})
DEFERRED_WAIT_OPS = frozenset({"MatMulDeferredWait"})
VULKAN_HOST_GLUE_OPS = frozenset({"Add", "Mul", "Reshape"})
CPU_BOUNDARY_OPS = frozenset({"Sigmoid"})


@dataclass(frozen=True)
class CommandBatchingEdge:
    producer: str
    producer_op: str
    consumer: str
    consumer_op: str
    value: str
    batchable_now: bool
    reason: str


def _resolve_encoder_model(path: Path) -> Path:
    return path / "encoder-model.onnx" if path.is_dir() else path


def audit_command_batching_edges(model_path: Path) -> list[CommandBatchingEdge]:
    """Find direct projection edges and mark whether they can share a Vulkan submission now."""
    if onnx is None:
        raise RuntimeError("onnx is required to audit Vulkan command batching edges")

    resolved = _resolve_encoder_model(model_path)
    model = onnx.load(str(resolved), load_external_data=False)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            consumers[input_name].append(node)

    edges: list[CommandBatchingEdge] = []
    for node in model.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2 or not node.output:
            continue
        if node.input[1] not in initializer_names:
            continue
        output = node.output[0]
        for consumer in consumers.get(output, []):
            batchable = consumer.op_type in VULKAN_COMMAND_OPS
            if batchable:
                reason = "direct consumer is another timed Vulkan command kernel"
            elif consumer.op_type in VULKAN_HOST_GLUE_OPS:
                reason = "direct consumer is Vulkan-owned host glue and needs a completed/mapped producer value"
            elif consumer.op_type in CPU_BOUNDARY_OPS:
                reason = "direct consumer is a CPU boundary that requires producer materialization"
            else:
                reason = "direct consumer is outside the current Vulkan command-kernel set"
            edges.append(
                CommandBatchingEdge(
                    producer=node.name or output,
                    producer_op=node.op_type,
                    consumer=consumer.name or (consumer.output[0] if consumer.output else consumer.op_type),
                    consumer_op=consumer.op_type,
                    value=output,
                    batchable_now=batchable,
                    reason=reason,
                )
            )
    return edges


def summarize_command_batching_plan(
    edges: list[CommandBatchingEdge], phase_report: dict[str, Any] | None = None
) -> dict[str, Any]:
    consumer_counts = Counter(edge.consumer_op for edge in edges)
    batchable_counts = Counter(edge.consumer_op for edge in edges if edge.batchable_now)
    host_glue_counts = Counter(edge.consumer_op for edge in edges if edge.consumer_op in VULKAN_HOST_GLUE_OPS)
    cpu_boundary_counts = Counter(edge.consumer_op for edge in edges if edge.consumer_op in CPU_BOUNDARY_OPS)

    phase_ops = (phase_report or {}).get("ops") or {}
    timed_command_submit_wait_us = sum(
        int((phase_ops.get(op, {}) or {}).get("phase_totals_us", {}).get("submit_wait_us", 0))
        for op in TIMED_VULKAN_COMMAND_OPS
    )
    deferred_wait_us = sum(
        int((phase_ops.get(op, {}) or {}).get("phase_totals_us", {}).get("submit_wait_us", 0))
        for op in DEFERRED_WAIT_OPS
    )
    timed_command_total_us = sum(
        int((phase_ops.get(op, {}) or {}).get("total_us", 0)) for op in TIMED_VULKAN_COMMAND_OPS
    )
    deferred_wait_total_us = sum(int((phase_ops.get(op, {}) or {}).get("total_us", 0)) for op in DEFERRED_WAIT_OPS)
    combined_wait_us = timed_command_submit_wait_us + deferred_wait_us
    combined_total_us = timed_command_total_us + deferred_wait_total_us
    combined_wait_share = (combined_wait_us / combined_total_us) if combined_total_us else 0.0

    batchable_now_edges = sum(batchable_counts.values())
    safe_region_found = batchable_now_edges > 0

    if safe_region_found:
        blocking_reason = (
            "The contract-bearing safe-stacked graph now contains true adjacent command-kernel regions: direct "
            "`MatMul -> VulkanProjectionAttentionMatMul` edges can stay device-resident across the ORT-visible "
            "boundary. However, the remaining direct projection consumers still include host-glue Add/Reshape edges, "
            "so batching is only newly plausible for the audited command-kernel subset rather than the full frontier."
        )
        recommended_next_step = (
            "use these direct `MatMul -> VulkanProjectionAttentionMatMul` regions as the proof that adjacent command "
            "regions now exist, but do not broaden batching beyond that subset until a scheduler/runtime path can "
            "submit multiple command buffers before the remaining host-visible boundaries"
        )
    else:
        blocking_reason = (
            "The audited projection graph has no direct MatMul -> Vulkan command-kernel chain. Direct consumers are "
            "host-glue Add/Mul/Reshape kernels or CPU Sigmoid boundaries, so each producer must be complete before "
            "the next observable host read/materialization."
        )
        recommended_next_step = (
            "do not batch current per-node Vulkan command submissions until either adjacent consumers are true Vulkan "
            "command kernels or ORT value-level async/device handles let producers return before host reads"
        )

    return {
        "total_projection_edges": len(edges),
        "consumer_op_counts": dict(sorted(consumer_counts.items())),
        "batchable_now_edges": batchable_now_edges,
        "batchable_now_consumer_op_counts": dict(sorted(batchable_counts.items())),
        "vulkan_host_glue_edges": sum(host_glue_counts.values()),
        "vulkan_host_glue_consumer_op_counts": dict(sorted(host_glue_counts.items())),
        "cpu_boundary_edges": sum(cpu_boundary_counts.values()),
        "cpu_boundary_consumer_op_counts": dict(sorted(cpu_boundary_counts.items())),
        "phase_estimate_us": {
            "timed_command_submit_wait_us": timed_command_submit_wait_us,
            "deferred_wait_us": deferred_wait_us,
            "combined_wait_us": combined_wait_us,
            "timed_command_total_us": timed_command_total_us,
            "combined_total_us": combined_total_us,
            "combined_wait_share": combined_wait_share,
        },
        "safe_adjacent_command_region_found": safe_region_found,
        "minimal_strategy": {
            "recommended_next_step": recommended_next_step,
            "blocking_reason": blocking_reason,
            "required_runtime_state": [
                "device-resident values that are not exposed as ready CPU tensors at every ORT kernel boundary",
                "consumer-side materialization waits for CPU boundaries",
                "a scheduler/runtime path that can submit multiple command buffers before waiting",
                "diagnostics that attribute deferred waits separately from submit calls",
            ],
        },
    }


def command_batching_report_to_markdown(report: dict[str, Any]) -> str:
    estimate = report["phase_estimate_us"]
    lines = [
        "# Vulkan command submission batching plan",
        "",
        "This report checks whether the current audited encoder partition has adjacent Vulkan command kernels that can",
        "safely share fewer queue submissions without changing ORT execution semantics.",
        "",
        "## Submit/wait bottleneck",
        "",
        f"- Timed command-kernel submit/wait aggregate: `{estimate['timed_command_submit_wait_us'] / 1000:.3f} ms`.",
        f"- Deferred consumer wait aggregate: `{estimate['deferred_wait_us'] / 1000:.3f} ms`.",
        f"- Combined wait aggregate: `{estimate['combined_wait_us'] / 1000:.3f} ms`.",
        f"- Timed command-kernel total aggregate: `{estimate['timed_command_total_us'] / 1000:.3f} ms`.",
        f"- Combined timed-command + deferred-wait total aggregate: `{estimate['combined_total_us'] / 1000:.3f} ms`.",
        f"- Submit/wait share of timed command-kernel time: `{estimate['combined_wait_share']:.1%}`.",
        "",
        "## Direct projection consumers",
        "",
        "| consumer op | edges | batchable command edges now |",
        "| --- | ---: | ---: |",
    ]
    consumer_counts = report["consumer_op_counts"]
    batchable_counts = report["batchable_now_consumer_op_counts"]
    for op, count in consumer_counts.items():
        lines.append(f"| `{op}` | {count} | {batchable_counts.get(op, 0)} |")

    lines.extend(
        [
            "",
            f"Safe adjacent command region found now: `{report['safe_adjacent_command_region_found']}`.",
            "",
            "## Interpretation",
            "",
            report["minimal_strategy"]["blocking_reason"],
            "",
            f"Recommended next step: {report['minimal_strategy']['recommended_next_step']}.",
            "",
            "Required runtime state before batching is safe/useful:",
        ]
    )
    lines.extend(f"- {item}" for item in report["minimal_strategy"]["required_runtime_state"])
    lines.append("")
    return "\n".join(lines)


def write_command_batching_report(report: dict[str, Any], json_out: Path, markdown_out: Path) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown_out.parent.mkdir(parents=True, exist_ok=True)
    markdown_out.write_text(command_batching_report_to_markdown(report))
