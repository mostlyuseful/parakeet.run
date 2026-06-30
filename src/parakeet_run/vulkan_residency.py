"""Audit and planning helpers for Vulkan device-resident boundaries."""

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

VULKAN_ADJACENT_OPS = frozenset({"Add", "Mul", "Reshape"})
CPU_BOUNDARY_OPS = frozenset({"Sigmoid"})


@dataclass(frozen=True)
class ResidencyEdge:
    producer: str
    producer_op: str
    consumer: str
    consumer_op: str
    value: str
    residency_candidate: bool
    reason: str


def _resolve_encoder_model(path: Path) -> Path:
    return path / "encoder-model.onnx" if path.is_dir() else path


def audit_residency_edges(model_path: Path) -> list[ResidencyEdge]:
    if onnx is None:
        raise RuntimeError("onnx is required to audit encoder graph residency edges")

    resolved = _resolve_encoder_model(model_path)
    model = onnx.load(str(resolved), load_external_data=False)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            consumers[input_name].append(node)

    edges: list[ResidencyEdge] = []
    for node in model.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2 or not node.output:
            continue
        if node.input[1] not in initializer_names:
            continue
        output = node.output[0]
        for consumer in consumers.get(output, []):
            candidate = consumer.op_type in VULKAN_ADJACENT_OPS
            if candidate:
                reason = "direct audited projection consumer already assigned to Vulkan"
            elif consumer.op_type in CPU_BOUNDARY_OPS:
                reason = "direct consumer currently remains on CPU, so host materialization is required"
            else:
                reason = "consumer is not in the current narrow Vulkan adjacency set"
            edges.append(
                ResidencyEdge(
                    producer=node.name or output,
                    producer_op=node.op_type,
                    consumer=consumer.name or consumer.output[0],
                    consumer_op=consumer.op_type,
                    value=output,
                    residency_candidate=candidate,
                    reason=reason,
                )
            )
    return edges


def summarize_residency_plan(edges: list[ResidencyEdge], phase_report: dict[str, Any] | None = None) -> dict[str, Any]:
    consumer_counts = Counter(edge.consumer_op for edge in edges)
    candidate_counts = Counter(edge.consumer_op for edge in edges if edge.residency_candidate)
    cpu_boundary_counts = Counter(edge.consumer_op for edge in edges if not edge.residency_candidate)

    phase_ops = (phase_report or {}).get("ops", {})
    avoidable_download_us = 0
    avoidable_upload_us = 0
    for op, count in candidate_counts.items():
        phase = phase_ops.get(op)
        if not phase:
            continue
        op_count = max(int(phase.get("count", 0)), 1)
        avoidable_download_us += int(phase.get("phase_totals_us", {}).get("download_us", 0) * count / op_count)
        avoidable_upload_us += int(phase.get("phase_totals_us", {}).get("upload_us", 0) * count / op_count)

    matmul_phase = phase_ops.get("MatMul", {})
    matmul_download_us = int(matmul_phase.get("phase_totals_us", {}).get("download_us", 0))

    return {
        "total_projection_edges": len(edges),
        "candidate_edges": sum(candidate_counts.values()),
        "cpu_boundary_edges": sum(cpu_boundary_counts.values()),
        "consumer_op_counts": dict(sorted(consumer_counts.items())),
        "candidate_consumer_op_counts": dict(sorted(candidate_counts.items())),
        "cpu_boundary_op_counts": dict(sorted(cpu_boundary_counts.items())),
        "phase_estimate_us": {
            "matmul_download_total_us": matmul_download_us,
            "candidate_consumer_download_us": avoidable_download_us,
            "candidate_consumer_upload_us": avoidable_upload_us,
            "first_order_transfer_opportunity_us": matmul_download_us + avoidable_download_us + avoidable_upload_us,
        },
        "minimal_strategy": {
            "recommended_next_step": (
                "value-level residency plan plus guarded fused/device handles for MatMul -> Add/Mul/Reshape"
            ),
            "why_not_skip_download_unconditionally": (
                "ORT CPU tensors remain the observable contract between kernels. Skipping a producer download is safe "
                "only when every consumer is known to read the device-resident value or when a CPU boundary "
                "materializes it."
            ),
            "required_runtime_state": [
                "stable value identity for audited intermediate tensors",
                "device buffer handle cache with shape/byte-size metadata",
                "consumer-aware materialization at CPU boundaries",
                "diagnostics for resident hits, host materializations, and stale-handle invalidations",
            ],
        },
    }


def residency_report_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Vulkan device-resident boundary plan",
        "",
        "This report scopes the first safe residency target for the mixed Vulkan encoder path.",
        "",
        "## Candidate edges",
        "",
        f"- total direct projection edges: `{report['total_projection_edges']}`",
        f"- candidate Vulkan-resident edges: `{report['candidate_edges']}`",
        f"- CPU-boundary edges requiring materialization: `{report['cpu_boundary_edges']}`",
        "",
        "| consumer op | total edges | resident candidates | CPU/materialized edges |",
        "| --- | ---: | ---: | ---: |",
    ]
    consumer_counts = report["consumer_op_counts"]
    candidate_counts = report["candidate_consumer_op_counts"]
    cpu_counts = report["cpu_boundary_op_counts"]
    for op, count in consumer_counts.items():
        lines.append(f"| `{op}` | {count} | {candidate_counts.get(op, 0)} | {cpu_counts.get(op, 0)} |")

    estimate = report["phase_estimate_us"]
    lines.extend(
        [
            "",
            "## First-order transfer opportunity",
            "",
            (
                "Using the latest phase timing report, the narrow MatMul -> Add/Mul/Reshape residency "
                "target could first attack:"
            ),
            "",
            f"- MatMul host downloads: `{estimate['matmul_download_total_us'] / 1000:.3f} ms` aggregate.",
            (
                "- Candidate consumer host uploads: "
                f"`{estimate['candidate_consumer_upload_us'] / 1000:.3f} ms` aggregate."
            ),
            (
                "- Candidate consumer host downloads: "
                f"`{estimate['candidate_consumer_download_us'] / 1000:.3f} ms` aggregate."
            ),
            (
                "- First-order transfer opportunity: "
                f"`{estimate['first_order_transfer_opportunity_us'] / 1000:.3f} ms` aggregate."
            ),
            "",
            (
                "This excludes queue submit/wait savings; those require command batching or fused execution "
                "after residency exists."
            ),
            "",
            "## Minimal strategy",
            "",
            f"Recommended next step: {report['minimal_strategy']['recommended_next_step']}.",
            "",
            report["minimal_strategy"]["why_not_skip_download_unconditionally"],
            "",
            "Required runtime state:",
        ]
    )
    lines.extend(f"- {item}" for item in report["minimal_strategy"]["required_runtime_state"])
    lines.append("")
    return "\n".join(lines)


def write_residency_report(report: dict[str, Any], json_out: Path, markdown_out: Path) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown_out.parent.mkdir(parents=True, exist_ok=True)
    markdown_out.write_text(residency_report_to_markdown(report))
