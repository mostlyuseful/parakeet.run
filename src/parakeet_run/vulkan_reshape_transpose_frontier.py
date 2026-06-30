"""Audit post-fusion Reshape -> Transpose layout frontiers for Vulkan residency work."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import onnx
    from onnx import TensorProto, shape_inference
except ImportError:  # pragma: no cover - exercised only in minimal environments
    onnx = None  # type: ignore[assignment]
    TensorProto = None  # type: ignore[assignment]
    shape_inference = None  # type: ignore[assignment]

PROJECTION_RHS_SHAPES = frozenset({(1024, 1024), (1024, 4096), (4096, 1024)})
Shape = tuple[int | str | None, ...]


@dataclass(frozen=True)
class ReshapeTransposeRewriteResult:
    input_model_path: Path
    output_model_path: Path
    rewritten_nodes: int
    skipped_candidates: int
    skipped_reasons: dict[str, int]


@dataclass(frozen=True)
class ReshapeTransposeFrontierPattern:
    reshape_node: str
    transpose_node: str
    reshape_input: str
    reshape_output: str
    transpose_output: str
    projection_matmul_node: str
    projection_rhs_shape: Shape | None
    reshape_input_shape: Shape | None
    reshape_output_shape: Shape | None
    transpose_output_shape: Shape | None
    reshape_shape_input: str
    reshape_shape_input_shape: Shape | None
    transpose_perm: tuple[int, ...]
    transpose_consumer_ops: tuple[str, ...]
    transpose_matmul_consumers: int
    transpose_shape_consumers: int
    layout_chain_candidate: bool
    reason: str


def _resolve_encoder_model(path: Path) -> Path:
    return path / "encoder-model.onnx" if path.is_dir() else path


def _dim_to_python(dim: Any) -> int | str | None:
    if dim.HasField("dim_value"):
        return int(dim.dim_value)
    if dim.HasField("dim_param"):
        return str(dim.dim_param)
    return None


def _shape_from_value_info(value_info: Any) -> Shape | None:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    return tuple(_dim_to_python(dim) for dim in tensor_type.shape.dim)


def _collect_shape_map(model: Any) -> dict[str, Shape]:
    shape_map: dict[str, Shape] = {}
    for initializer in model.graph.initializer:
        shape_map[initializer.name] = tuple(int(dim) for dim in initializer.dims)
    for value_info in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        if shape := _shape_from_value_info(value_info):
            shape_map[value_info.name] = shape
    return shape_map


def _load_model_with_shapes(path: Path) -> Any:
    if onnx is None or shape_inference is None:
        raise RuntimeError("onnx is required to audit Vulkan Reshape -> Transpose frontiers")

    model = onnx.load(str(_resolve_encoder_model(path)), load_external_data=False)
    try:
        return shape_inference.infer_shapes(model, data_prop=False)
    except Exception:  # pragma: no cover - shape inference can fail on future exported graphs
        return model


def _transpose_perm(node: Any) -> tuple[int, ...]:
    for attr in node.attribute:
        if attr.name == "perm":
            return tuple(int(value) for value in attr.ints)
    return ()


def _producer_by_output(model: Any) -> dict[str, Any]:
    return {output: node for node in model.graph.node for output in node.output}


def _consumers_by_input(model: Any) -> dict[str, list[Any]]:
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            consumers[input_name].append(node)
    return consumers


def _is_projection_matmul(node: Any, shape_map: dict[str, Shape]) -> bool:
    return node.op_type == "MatMul" and len(node.input) >= 2 and shape_map.get(node.input[1]) in PROJECTION_RHS_SHAPES


def audit_reshape_transpose_frontier(model_path: Path) -> list[ReshapeTransposeFrontierPattern]:
    """Audit projection-backed Reshape -> Transpose layout chains."""

    model = _load_model_with_shapes(model_path)
    shape_map = _collect_shape_map(model)
    producers = _producer_by_output(model)
    consumers = _consumers_by_input(model)

    patterns: list[ReshapeTransposeFrontierPattern] = []
    for reshape in model.graph.node:
        if reshape.op_type != "Reshape" or len(reshape.input) < 2 or not reshape.output:
            continue
        projection_matmul = producers.get(reshape.input[0])
        if projection_matmul is None or not _is_projection_matmul(projection_matmul, shape_map):
            continue
        reshape_output = reshape.output[0]
        for transpose in consumers.get(reshape_output, []):
            if transpose.op_type != "Transpose" or not transpose.output:
                continue
            transpose_output = transpose.output[0]
            transpose_consumers = consumers.get(transpose_output, [])
            consumer_ops = tuple(sorted(node.op_type for node in transpose_consumers))
            matmul_consumers = sum(1 for node in transpose_consumers if node.op_type == "MatMul")
            shape_consumers = sum(1 for node in transpose_consumers if node.op_type == "Shape")
            candidate = matmul_consumers > 0
            if not candidate:
                reason = "Transpose output does not feed a MatMul command kernel"
            elif shape_consumers:
                reason = "Transpose output feeds MatMul but also a Shape boundary that may require metadata support"
            else:
                reason = "Transpose output feeds MatMul and is a layout-residency candidate"
            patterns.append(
                ReshapeTransposeFrontierPattern(
                    reshape_node=reshape.name or reshape_output,
                    transpose_node=transpose.name or transpose_output,
                    reshape_input=reshape.input[0],
                    reshape_output=reshape_output,
                    transpose_output=transpose_output,
                    projection_matmul_node=projection_matmul.name or reshape.input[0],
                    projection_rhs_shape=shape_map.get(projection_matmul.input[1]),
                    reshape_input_shape=shape_map.get(reshape.input[0]),
                    reshape_output_shape=shape_map.get(reshape_output),
                    transpose_output_shape=shape_map.get(transpose_output),
                    reshape_shape_input=reshape.input[1],
                    reshape_shape_input_shape=shape_map.get(reshape.input[1]),
                    transpose_perm=_transpose_perm(transpose),
                    transpose_consumer_ops=consumer_ops,
                    transpose_matmul_consumers=matmul_consumers,
                    transpose_shape_consumers=shape_consumers,
                    layout_chain_candidate=candidate,
                    reason=reason,
                )
            )
    return patterns


def _shape_key(shape: Shape | None) -> str:
    if shape is None:
        return "unknown"
    return "[" + ", ".join("?" if dim is None else str(dim) for dim in shape) + "]"


def summarize_reshape_transpose_frontier(patterns: list[ReshapeTransposeFrontierPattern]) -> dict[str, Any]:
    candidate_patterns = [pattern for pattern in patterns if pattern.layout_chain_candidate]
    perm_counts = Counter(str(list(pattern.transpose_perm)) for pattern in patterns)
    consumer_counts = Counter("+".join(pattern.transpose_consumer_ops) for pattern in patterns)
    rhs_counts = Counter(_shape_key(pattern.projection_rhs_shape) for pattern in patterns)
    reason_counts = Counter(pattern.reason for pattern in patterns)

    return {
        "reshape_transpose_patterns": len(patterns),
        "layout_chain_candidates": len(candidate_patterns),
        "perm_counts": dict(sorted(perm_counts.items())),
        "transpose_consumer_op_counts": dict(sorted(consumer_counts.items())),
        "projection_rhs_shape_counts": dict(sorted(rhs_counts.items())),
        "reason_counts": dict(sorted(reason_counts.items())),
        "recommendation": {
            "target": "narrow Reshape->Transpose layout residency for attention inputs",
            "why": (
                f"{len(candidate_patterns)} projection-backed Reshape->Transpose outputs feed attention MatMul "
                "consumers. This is the largest current post-fusion frontier, but the non-identity permutes mean "
                "a useful implementation must preserve logical layout for the following MatMul or fuse layout with "
                "that MatMul, not just alias buffers."
            ),
            "implementation_scope": [
                "support only audited rank-4 permutes [0, 2, 3, 1] and [0, 2, 1, 3] initially",
                "preserve/answer Shape consumers for the 24 value-projection paths before skipping materialization",
                "teach the following attention MatMul path to consume the logical transposed layout or fuse the layout",
                "leave all other Reshape/Transpose paths unchanged",
            ],
        },
        "examples": [pattern.__dict__ for pattern in candidate_patterns[:20]],
    }


def _ensure_ms_opset(model: Any) -> None:
    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan Reshape -> Transpose frontiers")
    for opset in model.opset_import:
        if opset.domain == "com.microsoft":
            opset.version = max(int(opset.version), 1)
            return
    opset = model.opset_import.add()
    opset.domain = "com.microsoft"
    opset.version = 1


def _clone_node_with_inputs(node: Any, inputs: tuple[str, ...]) -> Any:
    cloned = onnx.NodeProto()
    cloned.CopyFrom(node)
    del cloned.input[:]
    cloned.input.extend(inputs)
    return cloned


def _topologically_sort_nodes(model: Any, nodes: list[Any]) -> list[Any]:
    available = {value.name for value in model.graph.input}
    available.update(initializer.name for initializer in model.graph.initializer)
    remaining = list(nodes)
    sorted_nodes: list[Any] = []

    while remaining:
        progressed = False
        next_remaining: list[Any] = []
        for node in remaining:
            if all((not input_name) or (input_name in available) for input_name in node.input):
                sorted_nodes.append(node)
                available.update(output_name for output_name in node.output if output_name)
                progressed = True
            else:
                next_remaining.append(node)
        if not progressed:
            unresolved = sorted(
                {
                    input_name
                    for node in next_remaining
                    for input_name in node.input
                    if input_name and input_name not in available
                }
            )
            raise RuntimeError(
                (
                    "failed to topologically sort rewritten Reshape->Transpose frontier model; "
                    f"unresolved inputs: {unresolved[:10]}"
                )
            )
        remaining = next_remaining

    return sorted_nodes


def rewrite_reshape_transpose_frontier_model(  # noqa: C901
    input_model_path: Path,
    output_model_path: Path,
    *,
    node_name_filter: Callable[[str], bool] | None = None,
) -> ReshapeTransposeRewriteResult:
    """Rewrite audited projection-backed Reshape -> Transpose chains into a layout-aware attention MatMul."""

    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan Reshape -> Transpose frontiers")

    def node_key(node: Any) -> str:
        return node.name or (node.output[0] if node.output else node.op_type)

    resolved_input = _resolve_encoder_model(input_model_path)
    patterns = audit_reshape_transpose_frontier(resolved_input)
    model = onnx.load(str(resolved_input), load_external_data=False)
    consumers = _consumers_by_input(model)
    node_by_key = {node_key(node): node for node in model.graph.node}

    allowed_perms = {(0, 2, 3, 1), (0, 2, 1, 3)}

    replacement_by_node_key: dict[str, Any] = {}
    remove_node_keys: set[str] = set()
    input_rewrites_by_node_key: dict[str, dict[str, str]] = {}
    skipped_reasons: Counter[str] = Counter()
    rewritten_transpose_nodes: set[str] = set()
    rewritten_nodes = 0

    for pattern in patterns:
        if not pattern.layout_chain_candidate:
            continue
        if node_name_filter is not None and not any(
            node_name_filter(name)
            for name in (pattern.reshape_node, pattern.transpose_node, pattern.projection_matmul_node)
        ):
            skipped_reasons["candidate excluded by layer/op selector"] += 1
            continue
        if pattern.transpose_perm not in allowed_perms:
            skipped_reasons["Transpose perm is outside the audited narrow runtime set"] += 1
            continue
        if pattern.transpose_matmul_consumers != 1:
            skipped_reasons["Transpose output does not have exactly one MatMul consumer"] += 1
            continue

        transpose_node = node_by_key.get(pattern.transpose_node)
        reshape_node = node_by_key.get(pattern.reshape_node)
        if transpose_node is None or reshape_node is None:
            skipped_reasons["Transpose or reshape node missing during rewrite"] += 1
            continue
        if len(reshape_node.input) < 2 or not reshape_node.output:
            skipped_reasons["Transpose input is not an audited Reshape"] += 1
            continue
        if len(consumers.get(reshape_node.output[0], [])) != 1:
            skipped_reasons["Reshape output has consumers other than the audited Transpose"] += 1
            continue

        transpose_output_consumers = consumers.get(pattern.transpose_output, [])
        matmul_consumers = [node for node in transpose_output_consumers if node.op_type == "MatMul"]
        if len(matmul_consumers) != 1:
            skipped_reasons["Transpose output does not have a single MatMul consumer"] += 1
            continue

        matmul_node = matmul_consumers[0]
        matmul_consumer_inputs = list(matmul_node.input)
        if len(matmul_consumer_inputs) < 2:
            skipped_reasons["MatMul consumer does not have expected 2+ inputs"] += 1
            continue

        try:
            transpose_input_index = matmul_consumer_inputs.index(pattern.transpose_output)
        except ValueError:
            skipped_reasons["Could not locate transpose output input on the MatMul consumer"] += 1
            continue
        if transpose_input_index != 1:
            skipped_reasons["Non-audited transpose input position for MatMul consumer"] += 1
            continue

        unsupported_consumers = [
            node for node in transpose_output_consumers if node is not matmul_node and node.op_type != "Shape"
        ]
        if unsupported_consumers:
            skipped_reasons["Transpose output has unsupported non-MatMul, non-Shape consumers"] += 1
            continue

        fused_matmul_output = matmul_node.output[0]
        output_attr_kwargs: dict[str, int] = {}
        downstream_output_consumers = consumers.get(fused_matmul_output, []) if matmul_node.output else []
        output_transpose_consumers = [node for node in downstream_output_consumers if node.op_type == "Transpose"]
        if (
            pattern.transpose_perm == (0, 2, 1, 3)
            and len(downstream_output_consumers) == 1
            and len(output_transpose_consumers) == 1
            and tuple(_transpose_perm(output_transpose_consumers[0])) == (0, 2, 1, 3)
            and output_transpose_consumers[0].output
        ):
            fused_matmul_output = output_transpose_consumers[0].output[0]
            remove_node_keys.add(node_key(output_transpose_consumers[0]))
            output_attr_kwargs["output_transpose"] = 1

        fused_shape_output = f"{pattern.transpose_output}_shape"
        for transpose_output_consumer in transpose_output_consumers:
            consumer_key = node_key(transpose_output_consumer)
            if transpose_output_consumer.op_type == "MatMul":
                continue

            if transpose_output_consumer.op_type == "Shape" and transpose_output_consumer.output:
                remove_node_keys.add(consumer_key)
                for shape_output in transpose_output_consumer.output:
                    for downstream_consumer in consumers.get(shape_output, []):
                        downstream_key = node_key(downstream_consumer)
                        downstream_rewrites = input_rewrites_by_node_key.setdefault(downstream_key, {})
                        downstream_rewrites[shape_output] = fused_shape_output
                continue

        replacement_by_node_key[node_key(matmul_node)] = onnx.helper.make_node(
            "VulkanProjectionAttentionMatMul",
            [matmul_consumer_inputs[0], reshape_node.input[0], pattern.reshape_shape_input],
            [fused_matmul_output, fused_shape_output],
            name=f"{node_key(transpose_node)}__VulkanProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=list(pattern.transpose_perm),
            **output_attr_kwargs,
        )
        remove_node_keys.update({pattern.transpose_node, pattern.reshape_node})
        rewritten_transpose_nodes.add(pattern.transpose_node)
        rewritten_nodes += 1

    new_nodes: list[Any] = []
    for node in model.graph.node:
        current_key = node_key(node)
        replacement = replacement_by_node_key.get(current_key)
        if replacement is not None:
            new_nodes.append(replacement)
            continue
        if current_key in remove_node_keys:
            continue

        rewrites = input_rewrites_by_node_key.get(current_key)
        if rewrites:
            rewritten_inputs = [rewrites.get(name, name) for name in node.input]
            if tuple(rewritten_inputs) != tuple(node.input):
                cloned = _clone_node_with_inputs(node, rewritten_inputs)
                new_nodes.append(cloned)
                continue

        new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(_topologically_sort_nodes(model, new_nodes))

    removed_values = {
        value_name
        for pattern in patterns
        if pattern.transpose_node in rewritten_transpose_nodes
        for value_name in (pattern.reshape_output, pattern.transpose_output)
    }
    removed_values.update(
        output_name for node in model.graph.node if node_key(node) in remove_node_keys for output_name in node.output
    )
    if removed_values:
        kept_value_info = [value_info for value_info in model.graph.value_info if value_info.name not in removed_values]
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept_value_info)

    _ensure_ms_opset(model)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output_model_path))

    return ReshapeTransposeRewriteResult(
        input_model_path=resolved_input,
        output_model_path=output_model_path,
        rewritten_nodes=rewritten_nodes,
        skipped_candidates=len(patterns) - rewritten_nodes,
        skipped_reasons=dict(sorted(skipped_reasons.items())),
    )


def reshape_transpose_frontier_report_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Vulkan Reshape -> Transpose frontier audit",
        "",
        "This report audits projection-backed `Reshape -> Transpose` layout chains after the current fusion rewrites.",
        "",
        "## Counts",
        "",
        f"- reshape-transpose patterns: `{report['reshape_transpose_patterns']}`",
        f"- layout-chain candidates feeding MatMul: `{report['layout_chain_candidates']}`",
        "",
        "| Dimension | Counts |",
        "| --- | --- |",
        f"| transpose perm | `{report['perm_counts']}` |",
        f"| transpose consumers | `{report['transpose_consumer_op_counts']}` |",
        f"| projection RHS shape | `{report['projection_rhs_shape_counts']}` |",
        f"| reasons | `{report['reason_counts']}` |",
        "",
        "## Recommendation",
        "",
        f"Target: **{report['recommendation']['target']}**.",
        "",
        report["recommendation"]["why"],
        "",
        "Implementation scope:",
    ]
    lines.extend(f"- {item}" for item in report["recommendation"]["implementation_scope"])
    lines.append("")
    return "\n".join(lines)


def write_reshape_transpose_frontier_report(report: dict[str, Any], json_out: Path, markdown_out: Path) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown_out.parent.mkdir(parents=True, exist_ok=True)
    markdown_out.write_text(reshape_transpose_frontier_report_to_markdown(report))
