"""Audit next Vulkan device-residency frontiers beyond first-hop host glue."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import onnx
    from onnx import TensorProto
except ImportError:  # pragma: no cover - exercised only in minimal environments
    onnx = None  # type: ignore[assignment]
    TensorProto = None  # type: ignore[assignment]

PROJECTION_RHS_SHAPES = frozenset({(1024, 1024), (1024, 4096), (4096, 1024)})
FIRST_HOP_VULKAN_OPS = frozenset({"Add", "Mul", "Reshape"})
TRUE_COMMAND_CONSUMER_OPS = frozenset({"MatMul"})
CPU_BOUNDARY_OPS = frozenset({"LayerNormalization", "Shape", "Sigmoid", "Transpose"})


@dataclass(frozen=True)
class ResidencyFrontierEdge:
    first_hop_op: str
    second_hop_op: str
    first_hop_node: str
    second_hop_node: str
    value: str
    device_chain_candidate: bool
    reason: str


def _resolve_encoder_model(path: Path) -> Path:
    return path / "encoder-model.onnx" if path.is_dir() else path


def _is_projection_matmul(
    node: Any, initializer_shapes: dict[str, tuple[int, ...]], initializer_dtypes: dict[str, int]
) -> bool:
    if node.op_type != "MatMul" or len(node.input) < 2:
        return False
    rhs_name = node.input[1]
    return (
        initializer_shapes.get(rhs_name) in PROJECTION_RHS_SHAPES
        and initializer_dtypes.get(rhs_name) == TensorProto.FLOAT
    )


def audit_residency_frontier(model_path: Path) -> list[ResidencyFrontierEdge]:
    """Audit second-hop consumers after audited MatMul -> Add/Mul/Reshape first-hop edges."""
    if onnx is None or TensorProto is None:
        raise RuntimeError("onnx is required to audit Vulkan residency frontiers")

    resolved = _resolve_encoder_model(model_path)
    model = onnx.load(str(resolved), load_external_data=False)
    initializer_shapes = {init.name: tuple(int(dim) for dim in init.dims) for init in model.graph.initializer}
    initializer_dtypes = {init.name: init.data_type for init in model.graph.initializer}
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            consumers[input_name].append(node)

    edges: list[ResidencyFrontierEdge] = []
    for node in model.graph.node:
        if not _is_projection_matmul(node, initializer_shapes, initializer_dtypes) or not node.output:
            continue
        for first_hop in consumers.get(node.output[0], []):
            if first_hop.op_type not in FIRST_HOP_VULKAN_OPS:
                continue
            for value in first_hop.output:
                second_hops = consumers.get(value, [])
                if not second_hops:
                    edges.append(
                        ResidencyFrontierEdge(
                            first_hop_op=first_hop.op_type,
                            second_hop_op="<graph-output>",
                            first_hop_node=first_hop.name or value,
                            second_hop_node="<graph-output>",
                            value=value,
                            device_chain_candidate=False,
                            reason="first-hop output leaves the audited graph region",
                        )
                    )
                for second_hop in second_hops:
                    candidate = first_hop.op_type == "Mul" and second_hop.op_type in TRUE_COMMAND_CONSUMER_OPS
                    if candidate:
                        reason = (
                            "Mul output feeds a Vulkan-capable MatMul, forming the first useful device chain target"
                        )
                    elif second_hop.op_type in TRUE_COMMAND_CONSUMER_OPS:
                        reason = (
                            "second hop is a command kernel, but first-hop op is not prioritized "
                            "for the narrow Mul chain"
                        )
                    elif second_hop.op_type in CPU_BOUNDARY_OPS:
                        reason = "second hop remains a CPU/materialization boundary or shape/layout boundary"
                    else:
                        reason = "second hop is outside the current true device-command target set"
                    edges.append(
                        ResidencyFrontierEdge(
                            first_hop_op=first_hop.op_type,
                            second_hop_op=second_hop.op_type,
                            first_hop_node=first_hop.name or value,
                            second_hop_node=second_hop.name
                            or (second_hop.output[0] if second_hop.output else second_hop.op_type),
                            value=value,
                            device_chain_candidate=candidate,
                            reason=reason,
                        )
                    )
    return edges


def _build_recommendation(candidate_count: int) -> dict[str, Any]:
    if candidate_count == 0:
        return {
            "target": "No Mul->MatMul resident command chain in this graph",
            "why": (
                "The current audited graph has no Mul outputs feeding MatMul after the selected rewrites, so the "
                "previous Mul->MatMul residency target is stale for this graph variant. Re-audit the active runtime "
                "graph before implementing residency runtime changes."
            ),
            "implementation_scope": [
                "do not implement Mul->MatMul residency against this graph variant without a candidate edge",
                "keep the original frontier report as historical context for the unfused graph",
                "select the next residency target from the current post-fusion graph or evaluate a combined "
                "rewrite path",
            ],
            "rejected_alternatives": [
                "forcing a resident Mul->MatMul chain when no audited edge exists in the post-fusion graph",
                "using stale unfused graph counts as proof for the current runtime/model path",
            ],
        }
    return {
        "target": "Mul->MatMul resident command chain",
        "why": (
            f"{candidate_count} audited first-hop Mul outputs feed another MatMul. This is the only observed "
            "second-hop path that can become a true Vulkan command-kernel chain without broad "
            "LayerNormalization/Transpose support."
        ),
        "implementation_scope": [
            "make VulkanElementwiseRuntime accept resident input VkBuffer(s) and produce a resident output buffer",
            "teach Vulkan MatMul to consume a resident A-input buffer without CPU upload",
            "keep host-side glue/materialization for all non-resident or CPU-boundary paths",
            "record diagnostics distinguishing true device Mul execution from host-glue Mul",
        ],
        "rejected_alternatives": [
            "Reshape-only propagation: current graph did not trigger it because downstream consumers are not resident",
            "LayerNormalization next: Add outputs hit LayerNormalization, but implementing it is a broader "
            "kernel project",
            "Transpose next: Reshape outputs hit Transpose, but this mostly unlocks attention layout and requires "
            "more shape handling",
        ],
    }


def summarize_residency_frontier(edges: list[ResidencyFrontierEdge]) -> dict[str, Any]:
    first_hop_counts = Counter(edge.first_hop_op for edge in edges)
    second_hop_counts = Counter(edge.second_hop_op for edge in edges)
    pair_counts = Counter(f"{edge.first_hop_op}->{edge.second_hop_op}" for edge in edges)
    candidate_edges = [edge for edge in edges if edge.device_chain_candidate]
    candidate_counts = Counter(f"{edge.first_hop_op}->{edge.second_hop_op}" for edge in candidate_edges)

    return {
        "frontier_edges": len(edges),
        "first_hop_counts": dict(sorted(first_hop_counts.items())),
        "second_hop_counts": dict(sorted(second_hop_counts.items())),
        "pair_counts": dict(sorted(pair_counts.items())),
        "device_chain_candidate_edges": len(candidate_edges),
        "device_chain_candidate_counts": dict(sorted(candidate_counts.items())),
        "recommended_next_increment": _build_recommendation(len(candidate_edges)),
        "examples": [edge.__dict__ for edge in candidate_edges[:20]],
    }


def residency_frontier_report_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Vulkan device-residency frontier report",
        "",
        "This report audits second-hop consumers after the current audited `MatMul -> Add/Mul/Reshape` first-hop set.",
        "It identifies where true device-side consumers could eliminate waits/downloads rather than "
        "merely moving them.",
        "",
    ]
    if report.get("rewrite"):
        lines.extend(
            [
                "## Graph variant",
                "",
                f"- rewrite: `{report['rewrite']}`",
                f"- model path: `{report.get('model_path', '<unknown>')}`",
                f"- audited model path: `{report.get('audited_model_path', '<unknown>')}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Frontier counts",
            "",
            f"- frontier edges: `{report['frontier_edges']}`",
            f"- device-chain candidate edges: `{report['device_chain_candidate_edges']}`",
            "",
            "| first-hop -> second-hop | edges | device-chain candidates |",
            "| --- | ---: | ---: |",
        ]
    )
    candidate_counts = report["device_chain_candidate_counts"]
    for pair, count in report["pair_counts"].items():
        lines.append(f"| `{pair}` | {count} | {candidate_counts.get(pair, 0)} |")

    recommendation = report["recommended_next_increment"]
    lines.extend(
        [
            "",
            "## Recommended next increment",
            "",
            f"Target: **{recommendation['target']}**.",
            "",
            recommendation["why"],
            "",
            "Implementation scope:",
        ]
    )
    lines.extend(f"- {item}" for item in recommendation["implementation_scope"])
    lines.extend(["", "Rejected alternatives:"])
    lines.extend(f"- {item}" for item in recommendation["rejected_alternatives"])
    lines.append("")
    return "\n".join(lines)


def write_residency_frontier_report(report: dict[str, Any], json_out: Path, markdown_out: Path) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown_out.parent.mkdir(parents=True, exist_ok=True)
    markdown_out.write_text(residency_frontier_report_to_markdown(report))
