"""Rewrite the audited attention score mask + Softmax chain to a narrow Vulkan custom op."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import onnx
    from onnx import TensorProto, numpy_helper, shape_inference
except ImportError:  # pragma: no cover - exercised only in minimal environments
    onnx = None  # type: ignore[assignment]
    TensorProto = None  # type: ignore[assignment]
    numpy_helper = None  # type: ignore[assignment]
    shape_inference = None  # type: ignore[assignment]


@dataclass(frozen=True)
class AttentionMaskedSoftmaxRewriteResult:
    input_model_path: Path
    output_model_path: Path
    rewritten_nodes: int
    rewritten_op_counts: dict[str, int]
    skipped_candidates: int
    skipped_reasons: dict[str, int]


NEGATIVE_MASK_VALUE = -10000.0
ZERO_MASK_VALUE = 0.0


def _resolve_encoder_model(path: Path) -> Path:
    return path / "encoder-model.onnx" if path.is_dir() else path


def _node_key(node: Any) -> str:
    return node.name or (node.output[0] if node.output else node.op_type)


def _ensure_ms_opset(model: Any) -> None:
    for opset in model.opset_import:
        if opset.domain == "com.microsoft":
            opset.version = max(int(opset.version), 1)
            return
    opset = model.opset_import.add()
    opset.domain = "com.microsoft"
    opset.version = 1


def _load_model_with_shapes(path: Path) -> Any:
    if onnx is None or shape_inference is None:
        raise RuntimeError("onnx is required to rewrite Vulkan attention masked softmax patterns")

    model = onnx.load(str(_resolve_encoder_model(path)), load_external_data=False)
    try:
        return shape_inference.infer_shapes(model, data_prop=False)
    except Exception:  # pragma: no cover - shape inference can fail on future exported graphs
        return model


def _collect_dtype_map(model: Any) -> dict[str, int]:
    dtype_map: dict[str, int] = {}
    for initializer in model.graph.initializer:
        dtype_map[initializer.name] = int(initializer.data_type)
    for value_info in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        tensor_type = value_info.type.tensor_type
        if tensor_type.elem_type:
            dtype_map[value_info.name] = int(tensor_type.elem_type)
    return dtype_map


def _producer_by_output(model: Any) -> dict[str, Any]:
    return {output: node for node in model.graph.node for output in node.output}


def _consumers_by_input(model: Any) -> dict[str, list[Any]]:
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            consumers[input_name].append(node)
    return consumers


def _node_attr_int(node: Any, name: str, default: int | None = None) -> int | None:
    if onnx is None:
        return default
    for attr in node.attribute:
        if attr.name == name:
            return int(onnx.helper.get_attribute_value(attr))
    return default


def _scalar_value_from_name(name: str, *, model: Any, producers: dict[str, Any]) -> float | None:
    if numpy_helper is None or onnx is None:
        return None
    for initializer in model.graph.initializer:
        if initializer.name != name:
            continue
        array = numpy_helper.to_array(initializer)
        if array.size != 1:
            return None
        return float(array.reshape(()))

    producer = producers.get(name)
    if producer is None or producer.op_type != "Constant":
        return None
    for attr in producer.attribute:
        if attr.name != "value":
            continue
        tensor = onnx.helper.get_attribute_value(attr)
        array = numpy_helper.to_array(tensor)
        if array.size != 1:
            return None
        return float(array.reshape(()))
    return None


def _bool_cast_source(name: str, *, producers: dict[str, Any]) -> str | None:
    producer = producers.get(name)
    if producer is None or producer.op_type != "Cast" or len(producer.input) != 1:
        return None
    cast_to = _node_attr_int(producer, "to")
    if cast_to != TensorProto.BOOL:
        return None
    return producer.input[0]


def _shares_audited_mask_source(mask_a: str, mask_b: str, *, producers: dict[str, Any]) -> bool:
    if mask_a == mask_b:
        return True
    cast_source_a = _bool_cast_source(mask_a, producers=producers)
    cast_source_b = _bool_cast_source(mask_b, producers=producers)
    return cast_source_a is not None and cast_source_a == cast_source_b


def rewrite_attention_masked_softmax_model(  # noqa: C901
    input_model_path: Path,
    output_model_path: Path,
    *,
    node_name_filter: Callable[[str], bool] | None = None,
) -> AttentionMaskedSoftmaxRewriteResult:
    """Rewrite the audited `Where -> Softmax -> Where` score chain to a custom op."""

    if onnx is None or TensorProto is None:
        raise RuntimeError("onnx is required to rewrite Vulkan attention masked softmax patterns")

    analyzed_model = _load_model_with_shapes(input_model_path)
    dtype_map = _collect_dtype_map(analyzed_model)
    producers = _producer_by_output(analyzed_model)
    consumers = _consumers_by_input(analyzed_model)

    model = onnx.load(str(_resolve_encoder_model(input_model_path)), load_external_data=False)

    replacement_by_node_key: dict[str, Any] = {}
    remove_node_keys: set[str] = set()
    skipped_reasons: Counter[str] = Counter()
    rewritten_op_counts: Counter[str] = Counter()
    candidate_count = 0

    for post_where in analyzed_model.graph.node:
        if post_where.op_type != "Where" or len(post_where.input) != 3 or not post_where.output:
            continue

        post_where_name = _node_key(post_where)
        softmax = producers.get(post_where.input[2])
        if softmax is None or softmax.op_type != "Softmax" or len(softmax.input) != 1:
            continue

        pre_where = producers.get(softmax.input[0])
        if pre_where is None or pre_where.op_type != "Where" or len(pre_where.input) != 3 or not pre_where.output:
            continue

        candidate_count += 1
        output_consumers = consumers.get(post_where.output[0], [])
        if len(output_consumers) != 1:
            skipped_reasons["post-softmax Where output does not have exactly one consumer"] += 1
            continue
        attention_consumer = output_consumers[0]
        if not (
            attention_consumer.domain == "com.microsoft"
            and attention_consumer.op_type == "VulkanProjectionAttentionMatMul"
            and attention_consumer.input
            and attention_consumer.input[0] == post_where.output[0]
        ):
            skipped_reasons["post-softmax Where does not feed VulkanProjectionAttentionMatMul as lhs"] += 1
            continue
        if len(consumers.get(softmax.output[0], [])) != 1:
            skipped_reasons["Softmax output has non-audited consumers"] += 1
            continue
        if len(consumers.get(pre_where.output[0], [])) != 1:
            skipped_reasons["pre-softmax Where output has non-audited consumers"] += 1
            continue
        if not _shares_audited_mask_source(pre_where.input[0], post_where.input[0], producers=producers):
            skipped_reasons["pre/post Where nodes do not share the same audited mask source"] += 1
            continue
        if _node_attr_int(softmax, "axis", -1) != -1:
            skipped_reasons["Softmax axis is outside the audited last-dimension form"] += 1
            continue
        score_dtype = dtype_map.get(pre_where.input[2])
        if score_dtype not in (None, TensorProto.FLOAT):
            skipped_reasons["score input is not fp32"] += 1
            continue
        mask_dtype = dtype_map.get(pre_where.input[0])
        if mask_dtype not in (None, TensorProto.BOOL):
            skipped_reasons["mask input is not bool"] += 1
            continue

        pre_mask_value = _scalar_value_from_name(pre_where.input[1], model=analyzed_model, producers=producers)
        if pre_mask_value != NEGATIVE_MASK_VALUE:
            skipped_reasons["pre-softmax mask fill constant is not the audited -10000.0 scalar"] += 1
            continue
        post_mask_value = _scalar_value_from_name(post_where.input[1], model=analyzed_model, producers=producers)
        if post_mask_value != ZERO_MASK_VALUE:
            skipped_reasons["post-softmax mask fill constant is not the audited 0.0 scalar"] += 1
            continue
        if node_name_filter is not None and not any(
            node_name_filter(name)
            for name in (_node_key(pre_where), _node_key(softmax), post_where_name, _node_key(attention_consumer))
        ):
            skipped_reasons["candidate excluded by layer/op selector"] += 1
            continue

        replacement_by_node_key[post_where_name] = onnx.helper.make_node(
            "VulkanAttentionMaskedSoftmax",
            [pre_where.input[2], pre_where.input[0]],
            list(post_where.output),
            name=f"{post_where_name}__VulkanAttentionMaskedSoftmax",
            domain="com.microsoft",
        )
        remove_node_keys.update({_node_key(pre_where), _node_key(softmax)})
        rewritten_op_counts["VulkanAttentionMaskedSoftmax"] += 1

    rewritten_nodes: list[Any] = []
    for node in model.graph.node:
        current_key = _node_key(node)
        replacement = replacement_by_node_key.get(current_key)
        if replacement is not None:
            rewritten_nodes.append(replacement)
            continue
        if current_key in remove_node_keys:
            continue
        rewritten_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)

    if rewritten_op_counts:
        _ensure_ms_opset(model)

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output_model_path))
    rewritten_node_count = sum(rewritten_op_counts.values())

    return AttentionMaskedSoftmaxRewriteResult(
        input_model_path=_resolve_encoder_model(input_model_path),
        output_model_path=output_model_path,
        rewritten_nodes=rewritten_node_count,
        rewritten_op_counts=dict(sorted(rewritten_op_counts.items())),
        skipped_candidates=candidate_count - rewritten_node_count,
        skipped_reasons=dict(sorted(skipped_reasons.items())),
    )
