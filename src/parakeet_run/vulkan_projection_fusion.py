"""Audit helpers for Vulkan projection MatMul + elementwise fusion."""

from __future__ import annotations

import json
from collections import Counter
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
FUSIBLE_CONSUMER_OPS = frozenset({"Add", "Mul"})
MULTI_OUTPUT_FUSED_SILU_OP = "VulkanProjectionFusedSiluKeepMatMul"

Shape = tuple[int | str | None, ...]


@dataclass(frozen=True)
class ProjectionElementwiseFusionPattern:
    matmul_node: str
    consumer_node: str
    consumer_op: str
    matmul_output: str
    fused_output: str
    matmul_lhs_shape: Shape | None
    matmul_rhs_shape: Shape | None
    matmul_output_shape: Shape | None
    consumer_other_input: str
    consumer_other_input_kind: str
    consumer_other_shape: Shape | None
    consumer_other_dtype: str | None
    matmul_output_consumer_count: int
    broadcast: str
    safe_fusion_candidate: bool
    reason: str
    consumer_other_constant_kind: str | None = None


@dataclass(frozen=True)
class ProjectionFusionRewriteResult:
    input_model_path: Path
    output_model_path: Path
    rewritten_nodes: int
    rewritten_op_counts: dict[str, int]
    skipped_candidates: int
    skipped_reasons: dict[str, int]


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


def _dtype_name(dtype: int | None) -> str | None:
    if dtype is None or TensorProto is None:
        return None
    try:
        return TensorProto.DataType.Name(dtype)
    except ValueError:  # pragma: no cover - defensive for malformed models
        return str(dtype)


def _collect_shape_and_dtype_maps(model: Any) -> tuple[dict[str, Shape], dict[str, int]]:
    shape_map: dict[str, Shape] = {}
    dtype_map: dict[str, int] = {}

    for initializer in model.graph.initializer:
        shape_map[initializer.name] = tuple(int(dim) for dim in initializer.dims)
        dtype_map[initializer.name] = int(initializer.data_type)

    value_infos = [*model.graph.input, *model.graph.value_info, *model.graph.output]
    for value_info in value_infos:
        if shape := _shape_from_value_info(value_info):
            shape_map[value_info.name] = shape
        tensor_type = value_info.type.tensor_type
        if tensor_type.elem_type:
            dtype_map[value_info.name] = int(tensor_type.elem_type)

    return shape_map, dtype_map


def _load_model_with_shapes(path: Path) -> Any:
    if onnx is None or shape_inference is None:
        raise RuntimeError("onnx is required to audit Vulkan projection fusion patterns")

    model = onnx.load(str(_resolve_encoder_model(path)), load_external_data=False)
    try:
        return shape_inference.infer_shapes(model, data_prop=False)
    except Exception:  # pragma: no cover - shape inference can fail on future exported graphs
        return model


def _is_projection_matmul(node: Any, shape_map: dict[str, Shape], dtype_map: dict[str, int]) -> bool:
    if TensorProto is None or node.op_type != "MatMul" or len(node.input) < 2:
        return False
    rhs_name = node.input[1]
    rhs_shape = shape_map.get(rhs_name)
    return rhs_shape in PROJECTION_RHS_SHAPES and dtype_map.get(rhs_name) == TensorProto.FLOAT


def _input_kind(name: str, initializer_names: set[str], graph_inputs: set[str], produced_values: set[str]) -> str:
    if name in initializer_names:
        return "initializer"
    if name in graph_inputs:
        return "graph-input"
    if name in produced_values:
        return "intermediate"
    return "unknown"


def _broadcast_compatible(target: Shape, other: Shape) -> bool:
    if len(other) > len(target):
        return False
    for target_dim, other_dim in zip(reversed(target), reversed(other), strict=False):
        if other_dim == 1:
            continue
        if target_dim in (None, other_dim) or other_dim is None:
            continue
        if isinstance(target_dim, str) or isinstance(other_dim, str):
            continue
        return False
    return True


def _classify_broadcast(target: Shape | None, other: Shape | None) -> str:
    if target is None or other is None:
        return "unknown-shape"
    if target == other:
        return "same-shape"
    if other in {(), (1,)} or all(dim == 1 for dim in other):
        return "scalar-or-all-ones"
    if not _broadcast_compatible(target, other):
        return "incompatible"
    if len(other) < len(target):
        return "trailing-broadcast"
    return "broadcast-compatible"


def audit_projection_elementwise_fusion(model_path: Path) -> list[ProjectionElementwiseFusionPattern]:
    """Audit real-graph audited projection MatMul -> Add/Mul fusion candidates."""
    if TensorProto is None:
        raise RuntimeError("onnx is required to audit Vulkan projection fusion patterns")

    model = _load_model_with_shapes(model_path)
    shape_map, dtype_map = _collect_shape_and_dtype_maps(model)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    graph_inputs = {value.name for value in model.graph.input}
    produced_values = {output for node in model.graph.node for output in node.output}
    producer_by_output = {output: node for node in model.graph.node for output in node.output}
    consumers: dict[str, list[Any]] = {}
    for node in model.graph.node:
        for input_name in node.input:
            consumers.setdefault(input_name, []).append(node)

    patterns: list[ProjectionElementwiseFusionPattern] = []
    for matmul in model.graph.node:
        if not _is_projection_matmul(matmul, shape_map, dtype_map) or not matmul.output:
            continue
        matmul_output = matmul.output[0]
        output_consumers = consumers.get(matmul_output, [])
        for consumer in output_consumers:
            if consumer.op_type not in FUSIBLE_CONSUMER_OPS or len(consumer.input) < 2 or not consumer.output:
                continue
            other_inputs = [input_name for input_name in consumer.input if input_name != matmul_output]
            other_input = other_inputs[0] if other_inputs else ""
            other_shape = shape_map.get(other_input)
            output_shape = shape_map.get(matmul_output)
            other_dtype = dtype_map.get(other_input)
            broadcast = _classify_broadcast(output_shape, other_shape)
            dtype_ok = other_dtype in (None, TensorProto.FLOAT)
            single_consumer = len(output_consumers) == 1
            output_channels = (
                output_shape[-1] if output_shape is not None and isinstance(output_shape[-1], int) else None
            )
            other_constant_kind = _projection_constant_fold_kind(
                model, producer_by_output, other_input, output_channels
            )
            safe = single_consumer and dtype_ok and broadcast != "incompatible" and output_shape is not None
            if safe:
                reason = "single-consumer fp32 projection with compatible Add/Mul broadcast"
            elif not single_consumer:
                reason = (
                    "MatMul output has multiple consumers, so fusion would also need to preserve the unfused output"
                )
            elif not dtype_ok:
                reason = "consumer side input is not fp32"
            elif broadcast == "incompatible":
                reason = "consumer side input is not broadcast-compatible with MatMul output"
            else:
                reason = "MatMul output shape is unavailable, so fusion safety cannot be proven"

            patterns.append(
                ProjectionElementwiseFusionPattern(
                    matmul_node=matmul.name or matmul_output,
                    consumer_node=consumer.name or consumer.output[0],
                    consumer_op=consumer.op_type,
                    matmul_output=matmul_output,
                    fused_output=consumer.output[0],
                    matmul_lhs_shape=shape_map.get(matmul.input[0]),
                    matmul_rhs_shape=shape_map.get(matmul.input[1]),
                    matmul_output_shape=output_shape,
                    consumer_other_input=other_input,
                    consumer_other_input_kind=_input_kind(
                        other_input, initializer_names, graph_inputs, produced_values
                    ),
                    consumer_other_shape=other_shape,
                    consumer_other_dtype=_dtype_name(other_dtype),
                    matmul_output_consumer_count=len(output_consumers),
                    broadcast=broadcast,
                    safe_fusion_candidate=safe,
                    reason=reason,
                    consumer_other_constant_kind=other_constant_kind,
                )
            )
    return patterns


def _shape_key(shape: Shape | None) -> str:
    if shape is None:
        return "unknown"
    return "[" + ", ".join("?" if dim is None else str(dim) for dim in shape) + "]"


def summarize_projection_elementwise_fusion(
    patterns: list[ProjectionElementwiseFusionPattern],
) -> dict[str, Any]:
    op_counts = Counter(pattern.consumer_op for pattern in patterns)
    safe_counts = Counter(pattern.consumer_op for pattern in patterns if pattern.safe_fusion_candidate)
    rhs_shape_counts = Counter(_shape_key(pattern.matmul_rhs_shape) for pattern in patterns)
    other_shape_counts = Counter(
        f"{pattern.consumer_op}:{_shape_key(pattern.consumer_other_shape)}:{pattern.broadcast}" for pattern in patterns
    )
    input_kind_counts = Counter(f"{pattern.consumer_op}:{pattern.consumer_other_input_kind}" for pattern in patterns)
    constant_fold_counts: Counter[str] = Counter()
    for pattern in patterns:
        if not pattern.safe_fusion_candidate:
            continue
        if pattern.consumer_op == "Mul" and pattern.consumer_other_constant_kind == "scalar":
            constant_fold_counts["Mul:scalar-fold-into-MatMul"] += 1
        elif pattern.consumer_op == "Mul" and pattern.consumer_other_constant_kind == "output_channel_vector":
            constant_fold_counts["Mul:output-channel-vector-fold-into-MatMul"] += 1
        elif pattern.consumer_op == "Add" and pattern.consumer_other_constant_kind in {
            "scalar",
            "output_channel_vector",
        }:
            constant_fold_counts["Add:constant-bias-remains-plain-Add-or-opt-in-fusion"] += 1
        elif pattern.consumer_op == "Add":
            constant_fold_counts["Add:nonconstant-remains-plain-Add"] += 1

    return {
        "total_patterns": len(patterns),
        "safe_fusion_candidates": sum(1 for pattern in patterns if pattern.safe_fusion_candidate),
        "consumer_op_counts": dict(sorted(op_counts.items())),
        "safe_consumer_op_counts": dict(sorted(safe_counts.items())),
        "rhs_shape_counts": dict(sorted(rhs_shape_counts.items())),
        "consumer_other_shape_counts": dict(sorted(other_shape_counts.items())),
        "consumer_other_input_kind_counts": dict(sorted(input_kind_counts.items())),
        "constant_fold_candidate_counts": dict(sorted(constant_fold_counts.items())),
        "decision": {
            "selected_strategy": "narrow fused custom kernel path guarded by an ORT graph rewrite",
            "why": (
                "The real graph exposes direct single-consumer fp32 projection MatMul -> Add/Mul patterns, but ORT "
                "Vulkan kernels still receive one node at a time. Provider capability grouping alone would not give "
                "a MatMul kernel access to the consumer output contract, while a broad generic graph fusion is too "
                "large for this slice. A narrow rewrite to an explicit fused projection-elementwise custom op keeps "
                "the audited shape gates inspectable and lets unsupported patterns remain on existing CPU/Vulkan paths."
            ),
            "rejected_alternatives": [
                "provider capability grouping only: insufficient without a fused op/kernel output contract",
                "general ORT graph rewrite/fusion: too broad and harder to keep tied to audited projection shapes",
                "in-kernel opportunistic side effects from MatMul into Add/Mul outputs: unsafe with ORT's "
                "per-node tensor contract",
            ],
            "next_increment": (
                "Add a synthetic fused MatMul+Add or MatMul+Mul parity harness before implementing the graph "
                "rewrite/kernel."
            ),
        },
        "examples": [pattern.__dict__ for pattern in patterns[:20]],
    }


def _ensure_ms_opset(model: Any) -> None:
    for opset in model.opset_import:
        if opset.domain == "com.microsoft":
            opset.version = max(int(opset.version), 1)
            return
    opset = model.opset_import.add()
    opset.domain = "com.microsoft"
    opset.version = 1


def is_multi_output_silu_fusion_candidate(pattern: ProjectionElementwiseFusionPattern) -> bool:
    """Return whether a skipped Mul pattern has the audited contract for two-output SiLU fusion."""

    if pattern.consumer_op != "Mul" or pattern.matmul_output_consumer_count <= 1:
        return False
    if pattern.matmul_rhs_shape != (1024, 4096):
        return False
    if pattern.broadcast == "same-shape" and pattern.matmul_output_shape is not None:
        return pattern.consumer_other_shape == pattern.matmul_output_shape
    return pattern.broadcast == "unknown-shape"


def _make_fused_node(matmul: Any, consumer: Any, pattern: ProjectionElementwiseFusionPattern) -> Any:
    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan projection fusion patterns")
    other_inputs = [input_name for input_name in consumer.input if input_name != pattern.matmul_output]
    if not other_inputs:
        raise RuntimeError(f"consumer {pattern.consumer_node!r} has no side input")
    fused_op = "VulkanProjectionFusedAdd" if consumer.op_type == "Add" else "VulkanProjectionFusedMul"
    return onnx.helper.make_node(
        fused_op,
        [matmul.input[0], matmul.input[1], other_inputs[0]],
        [consumer.output[0]],
        name=f"{consumer.name or consumer.output[0]}__VulkanProjectionFused{consumer.op_type}",
        domain="com.microsoft",
    )


def _projection_constant_fold_kind(
    model: Any, producer_by_output: dict[str, Any], name: str, output_channels: int | None
) -> str | None:
    if TensorProto is None or onnx is None:
        return None

    def classify_tensor(tensor: Any) -> str | None:
        if tensor.data_type != TensorProto.FLOAT:
            return None
        dims = tuple(int(dim) for dim in tensor.dims)
        if len(dims) == 0 or all(dim == 1 for dim in dims):
            return "scalar"
        if output_channels is not None and dims == (output_channels,):
            return "output_channel_vector"
        return None

    for initializer in model.graph.initializer:
        if initializer.name == name:
            return classify_tensor(initializer)

    producer = producer_by_output.get(name)
    if producer is None or producer.op_type != "Constant":
        return None
    for attr in producer.attribute:
        if attr.name == "value" and attr.HasField("t"):
            return classify_tensor(attr.t)
    return None


def _make_folded_projection_mul_nodes(matmul: Any, consumer: Any, side_input: str) -> list[Any]:
    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan projection fusion patterns")
    scaled_weight = f"{consumer.output[0]}__folded_projection_mul_weight"
    scale_node = onnx.helper.make_node(
        "Mul",
        [matmul.input[1], side_input],
        [scaled_weight],
        name=f"{consumer.name or consumer.output[0]}__FoldProjectionMulScale",
    )
    folded_matmul = onnx.helper.make_node(
        "MatMul",
        [matmul.input[0], scaled_weight],
        [consumer.output[0]],
        name=f"{consumer.name or consumer.output[0]}__FoldedProjectionMulMatMul",
    )
    return [scale_node, folded_matmul]


def _make_multi_output_fused_silu_node(matmul: Any, consumer: Any) -> Any:
    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan projection fusion patterns")
    return onnx.helper.make_node(
        MULTI_OUTPUT_FUSED_SILU_OP,
        [matmul.input[0], matmul.input[1]],
        [matmul.output[0], consumer.output[0]],
        name=f"{consumer.name or consumer.output[0]}__{MULTI_OUTPUT_FUSED_SILU_OP}",
        domain="com.microsoft",
    )


def rewrite_projection_elementwise_fusion_model(
    input_model_path: Path,
    output_model_path: Path,
    *,
    include_ops: set[str] | None = None,
    fuse_dynamic_mul: bool = True,
    node_name_filter: Callable[[str], bool] | None = None,
) -> ProjectionFusionRewriteResult:
    """Rewrite safe audited projection MatMul -> Add/Mul patterns to Vulkan fused custom ops."""
    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan projection fusion patterns")

    resolved_input = _resolve_encoder_model(input_model_path)
    include_ops = include_ops or {"Add", "Mul"}
    patterns = audit_projection_elementwise_fusion(resolved_input)
    candidate_patterns = [pattern for pattern in patterns if pattern.consumer_op in include_ops]
    if node_name_filter is not None:
        selected_patterns = [
            pattern
            for pattern in candidate_patterns
            if node_name_filter(pattern.matmul_node) or node_name_filter(pattern.consumer_node)
        ]
        skipped_by_selector = len(candidate_patterns) - len(selected_patterns)
        candidate_patterns = selected_patterns
    else:
        skipped_by_selector = 0
    safe_patterns = {
        (pattern.matmul_node, pattern.consumer_node): pattern
        for pattern in candidate_patterns
        if pattern.safe_fusion_candidate
    }
    skipped_patterns = [pattern for pattern in candidate_patterns if not pattern.safe_fusion_candidate]
    skipped_reasons: Counter[str] = Counter(pattern.reason for pattern in skipped_patterns)
    if skipped_by_selector:
        skipped_reasons["candidate excluded by layer/op selector"] += skipped_by_selector

    model = onnx.load(str(resolved_input), load_external_data=False)
    producer_by_output = {output: node for node in model.graph.node for output in node.output}
    rewritten_op_counts: Counter[str] = Counter()
    remove_node_names: set[str] = set()
    replacement_by_node_name: dict[str, list[Any]] = {}
    removed_values: set[str] = set()

    for consumer in model.graph.node:
        if consumer.op_type not in include_ops or len(consumer.input) < 2 or not consumer.output:
            continue
        matmul_inputs = [input_name for input_name in consumer.input if producer_by_output.get(input_name) is not None]
        for input_name in matmul_inputs:
            matmul = producer_by_output[input_name]
            if matmul.op_type != "MatMul" or not matmul.output:
                continue
            pattern = safe_patterns.get((matmul.name or matmul.output[0], consumer.name or consumer.output[0]))
            if pattern is None:
                continue
            consumer_key = consumer.name or consumer.output[0]
            matmul_key = matmul.name or matmul.output[0]
            other_inputs = [input_name for input_name in consumer.input if input_name != pattern.matmul_output]
            side_input = other_inputs[0] if other_inputs else ""
            if consumer.op_type == "Mul":
                output_channels = None
                if pattern.matmul_rhs_shape is not None and isinstance(pattern.matmul_rhs_shape[-1], int):
                    output_channels = pattern.matmul_rhs_shape[-1]
                fold_kind = _projection_constant_fold_kind(model, producer_by_output, side_input, output_channels)
                if fold_kind is not None:
                    replacement_by_node_name[consumer_key] = _make_folded_projection_mul_nodes(
                        matmul, consumer, side_input
                    )
                    remove_node_names.add(matmul_key)
                    rewritten_op_counts[
                        "MulVectorFoldedIntoMatMul" if fold_kind == "output_channel_vector" else "MulFoldedIntoMatMul"
                    ] += 1
                elif not fuse_dynamic_mul:
                    skipped_reasons[
                        "safe Mul side input is not foldable constant; dynamic VulkanProjectionFusedMul disabled"
                    ] += 1
                    continue
                else:
                    replacement_by_node_name[consumer_key] = [_make_fused_node(matmul, consumer, pattern)]
                    remove_node_names.add(matmul_key)
                    rewritten_op_counts[consumer.op_type] += 1
            else:
                replacement_by_node_name[consumer_key] = [_make_fused_node(matmul, consumer, pattern)]
                remove_node_names.add(matmul_key)
                rewritten_op_counts[consumer.op_type] += 1
            removed_values.add(pattern.matmul_output)
            break

    rewritten_nodes: list[Any] = []
    for node in model.graph.node:
        node_key = node.name or (node.output[0] if node.output else node.op_type)
        replacement = replacement_by_node_name.get(node_key)
        if replacement is not None:
            rewritten_nodes.extend(replacement)
            continue
        if node_key in remove_node_names:
            continue
        rewritten_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)

    if removed_values:
        kept_value_info = [value_info for value_info in model.graph.value_info if value_info.name not in removed_values]
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept_value_info)

    _ensure_ms_opset(model)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output_model_path))

    return ProjectionFusionRewriteResult(
        input_model_path=resolved_input,
        output_model_path=output_model_path,
        rewritten_nodes=sum(rewritten_op_counts.values()),
        rewritten_op_counts=dict(sorted(rewritten_op_counts.items())),
        skipped_candidates=sum(skipped_reasons.values()),
        skipped_reasons=dict(sorted(skipped_reasons.items())),
    )


def rewrite_projection_multi_output_mul_fusion_model(
    input_model_path: Path,
    output_model_path: Path,
    *,
    node_name_filter: Callable[[str], bool] | None = None,
) -> ProjectionFusionRewriteResult:
    """Rewrite multi-consumer projection MatMul -> Sigmoid/SiLU Mul patterns to a two-output fused custom op."""
    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan projection fusion patterns")

    resolved_input = _resolve_encoder_model(input_model_path)
    patterns = audit_projection_elementwise_fusion(resolved_input)
    candidate_patterns = [
        pattern for pattern in patterns if pattern.consumer_op == "Mul" and pattern.matmul_output_consumer_count > 1
    ]
    if node_name_filter is not None:
        selected_patterns = [
            pattern
            for pattern in candidate_patterns
            if node_name_filter(pattern.matmul_node) or node_name_filter(pattern.consumer_node)
        ]
        skipped_by_selector = len(candidate_patterns) - len(selected_patterns)
        candidate_patterns = selected_patterns
    else:
        skipped_by_selector = 0
    shape_safe_patterns = {
        (pattern.matmul_node, pattern.consumer_node): pattern
        for pattern in candidate_patterns
        if is_multi_output_silu_fusion_candidate(pattern)
    }

    model = onnx.load(str(resolved_input), load_external_data=False)
    producer_by_output = {output: node for node in model.graph.node for output in node.output}
    consumers_by_input: dict[str, list[Any]] = {}
    for node in model.graph.node:
        for input_name in node.input:
            consumers_by_input.setdefault(input_name, []).append(node)
    rewritten_op_counts: Counter[str] = Counter()
    skipped_reasons: Counter[str] = Counter()
    remove_node_names: set[str] = set()
    replacement_by_matmul_name: dict[str, Any] = {}

    for consumer in model.graph.node:
        if consumer.op_type != "Mul" or len(consumer.input) < 2 or not consumer.output:
            continue
        matmul_inputs = [input_name for input_name in consumer.input if producer_by_output.get(input_name) is not None]
        for input_name in matmul_inputs:
            matmul = producer_by_output[input_name]
            if matmul.op_type != "MatMul" or not matmul.output:
                continue
            pattern = shape_safe_patterns.get((matmul.name or matmul.output[0], consumer.name or consumer.output[0]))
            if pattern is None:
                continue
            other_inputs = [name for name in consumer.input if name != pattern.matmul_output]
            sigmoid = producer_by_output.get(other_inputs[0]) if other_inputs else None
            if sigmoid is None or sigmoid.op_type != "Sigmoid" or list(sigmoid.input) != [pattern.matmul_output]:
                skipped_reasons["Mul side input is not Sigmoid(MatMul output)"] += 1
                continue
            if len(consumers_by_input.get(sigmoid.output[0], [])) != 1:
                skipped_reasons["Sigmoid output has consumers other than the fused Mul"] += 1
                continue
            replacement_by_matmul_name[matmul.name or matmul.output[0]] = _make_multi_output_fused_silu_node(
                matmul, consumer
            )
            remove_node_names.add(consumer.name or consumer.output[0])
            remove_node_names.add(sigmoid.name or sigmoid.output[0])
            rewritten_op_counts[consumer.op_type] += 1
            break

    if skipped_by_selector:
        skipped_reasons["candidate excluded by layer/op selector"] += skipped_by_selector
    skipped_candidates = len(candidate_patterns) - sum(rewritten_op_counts.values()) + skipped_by_selector

    rewritten_nodes: list[Any] = []
    for node in model.graph.node:
        node_key = node.name or (node.output[0] if node.output else node.op_type)
        replacement = replacement_by_matmul_name.get(node_key)
        if replacement is not None:
            rewritten_nodes.append(replacement)
            continue
        if node_key in remove_node_names:
            continue
        rewritten_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)

    _ensure_ms_opset(model)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output_model_path))

    return ProjectionFusionRewriteResult(
        input_model_path=resolved_input,
        output_model_path=output_model_path,
        rewritten_nodes=sum(rewritten_op_counts.values()),
        rewritten_op_counts=dict(sorted(rewritten_op_counts.items())),
        skipped_candidates=skipped_candidates,
        skipped_reasons=dict(sorted(skipped_reasons.items())),
    )


def projection_elementwise_fusion_report_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Vulkan projection elementwise fusion audit",
        "",
        "This report audits exact audited-projection `MatMul -> Add` and `MatMul -> Mul` patterns in the real encoder.",
        "",
        "## Pattern counts",
        "",
        f"- total direct `MatMul -> Add/Mul` patterns: `{report['total_patterns']}`",
        f"- safe narrow fusion candidates: `{report['safe_fusion_candidates']}`",
        "",
        "| consumer op | patterns | safe candidates |",
        "| --- | ---: | ---: |",
    ]
    safe_counts = report["safe_consumer_op_counts"]
    for op, count in report["consumer_op_counts"].items():
        lines.append(f"| `{op}` | {count} | {safe_counts.get(op, 0)} |")

    lines.extend(["", "## RHS projection shapes", "", "| MatMul RHS shape | patterns |", "| --- | ---: |"])
    for shape, count in report["rhs_shape_counts"].items():
        lines.append(f"| `{shape}` | {count} |")

    lines.extend(
        [
            "",
            "## Consumer side-input shapes and broadcasts",
            "",
            "| op:shape:broadcast | patterns |",
            "| --- | ---: |",
        ]
    )
    for key, count in report["consumer_other_shape_counts"].items():
        lines.append(f"| `{key}` | {count} |")

    lines.extend(
        [
            "",
            "## Constant fold policy",
            "",
            "| candidate class | patterns |",
            "| --- | ---: |",
        ]
    )
    for key, count in report.get("constant_fold_candidate_counts", {}).items():
        lines.append(f"| `{key}` | {count} |")
    if not report.get("constant_fold_candidate_counts"):
        lines.append("| `none` | 0 |")

    decision = report["decision"]
    lines.extend(
        [
            "",
            "## Implementation strategy decision",
            "",
            f"Selected strategy: **{decision['selected_strategy']}**.",
            "",
            decision["why"],
            "",
            "Rejected alternatives:",
        ]
    )
    lines.extend(f"- {item}" for item in decision["rejected_alternatives"])
    lines.extend(["", f"Next increment: {decision['next_increment']}", ""])
    return "\n".join(lines)


def write_projection_elementwise_fusion_report(report: dict[str, Any], json_out: Path, markdown_out: Path) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown_out.parent.mkdir(parents=True, exist_ok=True)
    markdown_out.write_text(projection_elementwise_fusion_report_to_markdown(report))
