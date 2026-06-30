"""Rewrite a narrow audited encoder layer to a large-region Vulkan custom op."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.vulkan_attention_block_island_fusion import (
    EXPECTED_Q_TRANSPOSE_PERM,
    EXPECTED_VALUE_TRANSPOSE_PERM,
    _collect_region_nodes,
    _consumers_by_input,
    _ensure_ms_opset,
    _graph_input_names,
    _initializer_names,
    _node_attr_ints,
    _node_key,
    _other_input,
    _producer,
    _producer_by_output,
)
from parakeet_run.vulkan_layer_island import build_vulkan_encoder_layer_block_node

try:
    import onnx
except ImportError:  # pragma: no cover
    onnx = None  # type: ignore[assignment]


@dataclass(frozen=True)
class LayerIslandRewriteResult:
    input_model_path: Path
    output_model_path: Path
    rewritten_nodes: int
    rewritten_op_counts: dict[str, int]
    skipped_candidates: int
    skipped_reasons: dict[str, int]


@dataclass(frozen=True)
class _MatchedLayerAttentionRegion:
    layer_input: str
    pos_enc: str
    attn_mask: str
    attn_mask_boundary_input: str
    residual_output: str
    contract_inputs_tail: tuple[str, ...]
    region_nodes: set[str]


def _resolve_encoder_model(path: Path) -> Path:
    return path / "encoder-model.onnx" if path.is_dir() else path


def _unwrap_conv_mask_source(mask_input: str, *, producers: dict[str, Any]) -> str:
    mask_producer = producers.get(mask_input)
    if mask_producer is None:
        return mask_input
    if mask_producer.op_type == "Cast" and mask_producer.input:
        return _unwrap_conv_mask_source(mask_producer.input[0], producers=producers)
    if mask_producer.op_type == "Unsqueeze" and mask_producer.input:
        return _unwrap_conv_mask_source(mask_producer.input[0], producers=producers)
    return mask_input


def _unwrap_attention_mask_source(mask_input: str, *, producers: dict[str, Any]) -> str:
    mask_producer = producers.get(mask_input)
    if mask_producer is None:
        return mask_input
    if mask_producer.op_type in {"Cast", "Unsqueeze"} and mask_producer.input:
        return _unwrap_attention_mask_source(mask_producer.input[0], producers=producers)
    return mask_input


def _node_attr_int_or_default(node: Any, name: str, default: int) -> int:
    if onnx is None:
        return default
    for attr in node.attribute:
        if attr.name == name:
            return int(onnx.helper.get_attribute_value(attr))
    return default


def _match_value_attention_output(
    merged: Any,
    *,
    producers: dict[str, Any],
) -> tuple[Any, set[str]] | tuple[None, str]:
    merged_input_producer = _producer(merged.input[0], producers=producers)
    if merged_input_producer is None:
        return None, "merged attention output path is malformed"

    value_attention = None
    value_attention_regions: set[str] = set()
    seen_transpose_output = False
    current = merged_input_producer
    while True:
        if current.op_type == "Identity":
            if len(current.input) != 1:
                return None, "value attention path has non-unary Identity"
            value_attention_regions.add(_node_key(current))
            current = _producer(current.input[0], producers=producers)
            if current is None:
                return None, "value attention path has malformed Identity"
            continue
        if current.op_type == "Transpose":
            if _node_attr_ints(current, "perm") != EXPECTED_VALUE_TRANSPOSE_PERM:
                return None, "value transpose perm is outside the audited form"
            value_attention_regions.add(_node_key(current))
            seen_transpose_output = True
            if len(current.input) != 1:
                return None, "value attention transpose is malformed"
            current = _producer(current.input[0], producers=producers)
            if current is None:
                return None, "value attention path has malformed Transpose"
            continue
        break

    value_attention = current
    if value_attention is None or value_attention.op_type != "VulkanProjectionAttentionMatMul":
        return None, "value path does not use VulkanProjectionAttentionMatMul"
    if len(value_attention.input) != 3:
        return None, "value attention custom op is malformed"
    if seen_transpose_output:
        return value_attention, value_attention_regions
    if _node_attr_ints(value_attention, "perm") != EXPECTED_VALUE_TRANSPOSE_PERM:
        return None, "value attention perm is outside the audited form"
    if _node_attr_int_or_default(value_attention, "output_transpose", 0) != 1:
        return None, "merged attention output does not come from a Transpose"
    return value_attention, value_attention_regions


def _match_masked_softmax_input(
    value_attention: Any,
    *,
    producers: dict[str, Any],
) -> tuple[Any, str, str, set[str]] | tuple[None, str]:
    masked_probs = _producer(value_attention.input[0], producers=producers)
    if masked_probs is None:
        return None, "value attention lhs is malformed"
    if masked_probs.op_type == "VulkanAttentionMaskedSoftmax":
        if len(masked_probs.input) != 2:
            return None, "masked softmax custom op is malformed"
        score_div = _producer(masked_probs.input[0], producers=producers)
        if score_div is None or score_div.op_type != "Div" or len(score_div.input) != 2:
            return None, "masked softmax input is not the audited score Div"
        attn_mask_boundary_input = masked_probs.input[1]
        attn_mask = _unwrap_attention_mask_source(attn_mask_boundary_input, producers=producers)
        return score_div, attn_mask_boundary_input, attn_mask, {_node_key(masked_probs)}
    if masked_probs.op_type == "Where":
        if len(masked_probs.input) != 3:
            return None, "outer masked-softmax Where is malformed"
        softmax = _producer(masked_probs.input[2], producers=producers)
        if softmax is None or softmax.op_type != "Softmax" or len(softmax.input) != 1:
            return None, "value attention lhs is not VulkanAttentionMaskedSoftmax or audited explicit masked-softmax"
        score_mask_where = _producer(softmax.input[0], producers=producers)
        if score_mask_where is None or score_mask_where.op_type != "Where" or len(score_mask_where.input) != 3:
            return None, "score masking Where is malformed"
        score_div = _producer(score_mask_where.input[2], producers=producers)
        if score_div is None or score_div.op_type != "Div" or len(score_div.input) != 2:
            return None, "explicit masked-softmax input is not the audited score Div"
        attn_mask = _unwrap_attention_mask_source(masked_probs.input[0], producers=producers)
        score_mask = _unwrap_attention_mask_source(score_mask_where.input[0], producers=producers)
        if attn_mask != score_mask:
            return None, "explicit masked-softmax Where nodes do not share the same mask source"
        return (
            score_div,
            attn_mask,
            attn_mask,
            {_node_key(masked_probs), _node_key(softmax), _node_key(score_mask_where)},
        )
    return None, "value attention lhs is not VulkanAttentionMaskedSoftmax or audited explicit masked-softmax"


_VULKAN_PROJECTION_OP_TYPES = {"MatMul", "VulkanProjectionFusedMul", "VulkanProjectionFusedAdd"}


def _is_projection_output_node(node: Any) -> bool:
    return node is not None and node.op_type in _VULKAN_PROJECTION_OP_TYPES


def _unary_identity_input(node: Any, *, producers: dict[str, Any]) -> Any | None:
    """Follow an Identity-only chain to the underlying producer."""
    current = node
    while current is not None and current.op_type == "Identity":
        if len(current.input) != 1:
            return None
        current = _producer(current.input[0], producers=producers)
    return current


def _scalar_constant_value(
    name: str,
    *,
    initializer_by_name: dict[str, Any],
    producers: dict[str, Any],
    base_dir: str,
) -> float | None:
    if name in initializer_by_name:
        try:
            value = np.asarray(onnx.numpy_helper.to_array(initializer_by_name[name], base_dir=base_dir))
        except Exception:
            return None
        if value.size == 1:
            return float(value.reshape(-1)[0])
        return None
    producer = producers.get(name)
    if producer is not None and producer.op_type == "Constant":
        for attr in producer.attribute:
            if attr.name == "value" and onnx is not None:
                value = np.asarray(onnx.numpy_helper.to_array(attr.t))
                if value.size == 1:
                    return float(value.reshape(-1)[0])
                return None
    return None


def _scaled_weight_name(weight_name: str, *, scale: float) -> str:
    if scale == 1.0:
        return weight_name
    normalized = (str(scale).replace(".", "p").replace("-", "neg")).replace("+", "")
    return f"{weight_name}__scaled_by_{normalized}"


def _unwrap_projection_output_node(
    node: Any,
    *,
    producers: dict[str, Any],
) -> Any | None:
    if node is None:
        return None
    if _is_projection_output_node(node):
        return node
    if node.op_type == "Mul" and len(node.input) == 2:
        projection_inputs = []
        for input_name in node.input:
            candidate = _producer(input_name, producers=producers)
            if candidate is not None and _is_projection_output_node(candidate):
                projection_inputs.append(candidate)
        if len(projection_inputs) == 1:
            return projection_inputs[0]
    return None


def _projection_output_scale(
    projection_output_name: str,
    projection_node: Any,
    *,
    producers: dict[str, Any],
    initializer_by_name: dict[str, Any],
    base_dir: str,
) -> float | None:
    if projection_node.op_type == "VulkanProjectionFusedMul":
        if len(projection_node.input) < 3:
            return None
        return _scalar_constant_value(
            projection_node.input[2],
            initializer_by_name=initializer_by_name,
            producers=producers,
            base_dir=base_dir,
        )
    if projection_node.op_type == "MatMul":
        projection_driver = _producer(projection_output_name, producers=producers)
        if projection_driver is not None and projection_driver.op_type == "Mul":
            scale_inputs = [
                input_name
                for input_name in projection_driver.input
                if _producer(input_name, producers=producers) is not projection_node
            ]
            if len(scale_inputs) != 1:
                return None
            return _scalar_constant_value(
                scale_inputs[0],
                initializer_by_name=initializer_by_name,
                producers=producers,
                base_dir=base_dir,
            )
    return 1.0


def _matmul_input_and_residual_input(
    add_node: Any, *, producers: dict[str, Any]
) -> tuple[str, str, Any] | tuple[None, None, None]:
    projection_input = None
    projection_node = None
    residual_input = None
    for input_name in add_node.input:
        producer = _producer(input_name, producers=producers)
        unwrapped_projection_node = _unwrap_projection_output_node(producer, producers=producers)
        if unwrapped_projection_node is not None and projection_input is None:
            projection_input = input_name
            projection_node = unwrapped_projection_node
        elif unwrapped_projection_node is not None and projection_input is not None:
            return None, None, None
        else:
            residual_input = input_name
    if projection_input is None or residual_input is None:
        return None, None, None
    return projection_input, residual_input, projection_node


def _find_split_producer_input(mul_node: Any, *, producers: dict[str, Any]) -> Any | None:
    for input_name in mul_node.input:
        producer = _producer(input_name, producers=producers)
        if producer is not None and producer.op_type == "Split":
            return producer
    return None


def _find_conv_producer_input(mul_node: Any, *, producers: dict[str, Any]) -> Any | None:
    for input_name in mul_node.input:
        producer = _producer(input_name, producers=producers)
        if producer is not None and producer.op_type == "Conv":
            return producer
    return None


def _layer_prefix(node_name: str) -> str | None:
    if "/norm_out/" in node_name:
        return node_name.split("/norm_out/", 1)[0]
    if "__NormOut" in node_name:
        return node_name.rsplit("__NormOut", 1)[0]
    return None


def _expand_region_with_same_layer_consumers(
    *,
    region_nodes: set[str],
    layer_prefix: str,
    consumers: dict[str, list[Any]],
    producers: dict[str, Any],
) -> set[str]:
    expanded = set(region_nodes)
    changed = True
    while changed:
        changed = False
        for output_name, producer in producers.items():
            producer_key = _node_key(producer)
            if producer_key not in expanded:
                continue
            for consumer in consumers.get(output_name, []):
                consumer_key = _node_key(consumer)
                if consumer_key in expanded or not consumer_key.startswith(layer_prefix):
                    continue
                expanded.add(consumer_key)
                changed = True
    return expanded


def _collect_preserved_live_export_nodes(
    *,
    region_nodes: set[str],
    final_output_name: str,
    consumers: dict[str, list[Any]],
    producers: dict[str, Any],
    initializer_names: set[str],
    stop_inputs: set[str],
    live_nodes: set[str],
) -> set[str]:
    preserved: set[str] = set()
    for output_name, producer in producers.items():
        producer_key = _node_key(producer)
        if producer_key not in region_nodes or output_name == final_output_name:
            continue
        has_live_external_consumer = any(
            _node_key(consumer) not in region_nodes and _node_key(consumer) in live_nodes
            for consumer in consumers.get(output_name, [])
        )
        if not has_live_external_consumer:
            continue
        preserved.update(
            _collect_region_nodes(
                start_output=output_name,
                stop_inputs=stop_inputs,
                initializer_names=initializer_names,
                producers=producers,
            )
        )
    return preserved & region_nodes


def _try_match_layer_attention_region(  # noqa: C901
    node: Any,
    *,
    producers: dict[str, Any],
    consumers: dict[str, list[Any]],
    initializer_names: set[str],
    live_nodes: set[str],
) -> tuple[_MatchedLayerAttentionRegion, set[str]] | tuple[None, str]:
    if node.op_type != "LayerNormalization" or len(node.input) != 3 or not node.output:
        return None, "candidate is not a 3-input LayerNormalization"

    residual_add = _producer(node.input[0], producers=producers)
    if residual_add is None or residual_add.op_type not in {"Add", "VulkanProjectionFusedAdd"}:
        return None, "norm_conv input is not a residual Add"
    if residual_add.op_type == "Add" and len(residual_add.input) != 2:
        return None, "norm_conv input is not a 2-input residual Add"

    out_proj: Any
    out_proj_input = None
    x_input = None
    if residual_add.op_type == "Add":
        for input_name in residual_add.input:
            producer = _producer(input_name, producers=producers)
            if producer is not None and _is_projection_output_node(producer):
                out_proj_input = input_name
            else:
                x_input = input_name
        if out_proj_input is None or x_input is None:
            return None, "residual Add does not split into output projection plus layer input"
        out_proj = _producer(out_proj_input, producers=producers)
    else:
        if len(residual_add.input) < 2:
            return None, "norm_conv residual custom add is malformed"
        non_initializer_inputs = [name for name in residual_add.input if name not in initializer_names]
        if len(non_initializer_inputs) < 2:
            return None, "norm_conv residual custom add is malformed"
        residual_candidates = [
            name
            for name in non_initializer_inputs
            if (producer := _producer(name, producers=producers)) is not None
            and producer.op_type in {"Add", "VulkanProjectionFusedMul", "VulkanProjectionFusedAdd"}
        ]
        out_proj_input = non_initializer_inputs[0]
        if residual_candidates:
            x_input = residual_candidates[0]
            if x_input == out_proj_input:
                if len(non_initializer_inputs) < 2:
                    return None, "residual Add does not split into output projection plus layer input"
                x_input = non_initializer_inputs[1]
        else:
            x_input = non_initializer_inputs[-1]
            if x_input != non_initializer_inputs[0]:
                out_proj_input = non_initializer_inputs[0]
        if x_input == out_proj_input:
            return None, "residual Add does not split into output projection plus layer input"
        out_proj = residual_add

    if out_proj is None or not _is_projection_output_node(out_proj) or len(out_proj.input) < 2:
        return None, "output projection is malformed"

    merged = _producer(out_proj.input[0], producers=producers)
    if merged is None or merged.op_type != "Reshape" or len(merged.input) != 2:
        return None, "output projection does not consume merged attention output"

    value_attention_match, value_output_region_or_reason = _match_value_attention_output(merged, producers=producers)
    if value_attention_match is None:
        return None, str(value_output_region_or_reason)
    value_attention = value_attention_match
    value_output_region_nodes = value_output_region_or_reason

    masked_softmax_match = _match_masked_softmax_input(value_attention, producers=producers)
    if masked_softmax_match[0] is None:
        return None, str(masked_softmax_match[1])
    score_div, attn_mask_boundary_input, attn_mask, masked_softmax_region_nodes = masked_softmax_match

    v_matmul = _producer(value_attention.input[1], producers=producers)
    if v_matmul is None or v_matmul.op_type != "MatMul" or len(v_matmul.input) != 2:
        return None, "value projection MatMul is malformed"

    score_add = _producer(score_div.input[0], producers=producers)
    if score_add is None or score_add.op_type != "Add" or len(score_add.input) != 2:
        return None, "score Div input is not an Add of QK and positional scores"

    qk_attention = None
    positional_score_input = None
    for input_name in score_add.input:
        producer = _producer(input_name, producers=producers)
        producer = _unary_identity_input(producer, producers=producers) if producer is not None else None
        if producer is not None and producer.op_type == "VulkanProjectionAttentionMatMul":
            qk_attention = producer
        else:
            positional_score_input = input_name
    if qk_attention is None or positional_score_input is None:
        return None, "score Add does not contain the audited QK attention split"

    q_u_transpose = _producer(qk_attention.input[0], producers=producers)
    if q_u_transpose is None or q_u_transpose.op_type != "Transpose":
        return None, "QK attention lhs is not the audited query transpose"
    if _node_attr_ints(q_u_transpose, "perm") != EXPECTED_Q_TRANSPOSE_PERM:
        return None, "query transpose perm is outside the audited form"

    q_with_u = _producer(q_u_transpose.input[0], producers=producers)
    if q_with_u is None or q_with_u.op_type != "Add" or len(q_with_u.input) != 2:
        return None, "query bias-u add is malformed"

    q_reshape = _producer(q_with_u.input[0], producers=producers)
    if q_reshape is None or q_reshape.op_type != "Reshape" or len(q_reshape.input) != 2:
        return None, "query reshape is malformed"

    q_matmul = _producer(q_reshape.input[0], producers=producers)
    if q_matmul is None or q_matmul.op_type != "MatMul" or len(q_matmul.input) != 2:
        return None, "query projection MatMul is malformed"

    q_with_v = None
    pos_attention = None
    for consumer in consumers.get(q_reshape.output[0], []):
        if _unary_identity_input(consumer, producers=producers) is not None:
            consumer = _unary_identity_input(consumer, producers=producers)
        if (
            consumer is not None
            and consumer.op_type == "Add"
            and len(consumer.input) == 2
            and consumer.input[0] == q_reshape.output[0]
        ):
            transpose_candidates = []
            for next_consumer in consumers.get(consumer.output[0], []):
                next_unwrapped = _unary_identity_input(next_consumer, producers=producers)
                if next_unwrapped is not None and next_unwrapped.op_type == "Transpose":
                    transpose_candidates.append((next_unwrapped, next_consumer))
                elif next_unwrapped is not None:
                    continue
            if not transpose_candidates:
                continue
            for transpose_candidate, original_transpose in transpose_candidates:
                if _node_attr_ints(transpose_candidate, "perm") != EXPECTED_Q_TRANSPOSE_PERM:
                    continue
                for attn_candidate in consumers.get(transpose_candidate.output[0], []):
                    attn_unwrapped = _unary_identity_input(attn_candidate, producers=producers)
                    if (
                        attn_unwrapped is not None
                        and attn_unwrapped.op_type == "VulkanProjectionAttentionMatMul"
                        and attn_unwrapped is not qk_attention
                    ):
                        q_with_v = consumer
                        pos_attention = attn_unwrapped
                        break
                if pos_attention is not None:
                    break
        if pos_attention is not None:
            break
    if q_with_v is None or pos_attention is None:
        return None, "could not find the audited positional-attention query branch"

    k_matmul = _producer(qk_attention.input[1], producers=producers)
    pos_matmul = _producer(pos_attention.input[1], producers=producers)
    if k_matmul is None or k_matmul.op_type != "MatMul" or len(k_matmul.input) != 2:
        return None, "key projection MatMul is malformed"
    if pos_matmul is None or pos_matmul.op_type != "MatMul" or len(pos_matmul.input) != 2:
        return None, "positional projection MatMul is malformed"

    normed_value = q_matmul.input[0]
    if k_matmul.input[0] != normed_value or v_matmul.input[0] != normed_value:
        return None, "Q/K/V projections do not share the same normalized source"

    norm_self_att = _producer(normed_value, producers=producers)
    if norm_self_att is None or norm_self_att.op_type != "LayerNormalization" or len(norm_self_att.input) != 3:
        return None, "Q/K/V source is not the audited pre-attention LayerNormalization"
    if norm_self_att.input[0] != x_input:
        return None, "pre-attention LayerNormalization does not consume the same layer input as residual add"

    pos_enc = pos_matmul.input[0]

    stop_inputs = {x_input, pos_enc, attn_mask_boundary_input}
    region_nodes = _collect_region_nodes(
        start_output=node.output[0],
        stop_inputs=stop_inputs,
        initializer_names=initializer_names,
        producers=producers,
    )
    required_region_nodes = {
        _node_key(norm_self_att),
        _node_key(q_matmul),
        _node_key(k_matmul),
        _node_key(v_matmul),
        _node_key(pos_matmul),
        _node_key(qk_attention),
        _node_key(pos_attention),
        *masked_softmax_region_nodes,
        *value_output_region_nodes,
        _node_key(value_attention),
        _node_key(out_proj),
        _node_key(residual_add),
        _node_key(node),
    }
    if not required_region_nodes.issubset(region_nodes):
        return None, "candidate does not keep the full audited attention region inside the layer island"
    return (
        _MatchedLayerAttentionRegion(
            layer_input=x_input,
            pos_enc=pos_enc,
            attn_mask=attn_mask,
            attn_mask_boundary_input=attn_mask_boundary_input,
            residual_output=residual_add.output[0],
            contract_inputs_tail=(
                norm_self_att.input[1],
                norm_self_att.input[2],
                q_matmul.input[1],
                k_matmul.input[1],
                v_matmul.input[1],
                pos_matmul.input[1],
                _other_input(q_with_u, q_reshape.output[0]) or "",
                _other_input(q_with_v, q_reshape.output[0]) or "",
                out_proj.input[1],
                node.input[1],
                node.input[2],
            ),
            region_nodes=region_nodes,
        ),
        region_nodes,
    )


def _try_match_layer_candidate(  # noqa: C901
    node: Any,
    *,
    producers: dict[str, Any],
    consumers: dict[str, list[Any]],
    initializer_names: set[str],
    initializer_by_name: dict[str, Any],
    base_dir: str,
    live_nodes: set[str],
) -> tuple[Any, set[str], dict[str, float]] | tuple[None, str]:
    node_name = _node_key(node)
    if node.op_type != "LayerNormalization" or len(node.input) != 3 or not node.output:
        return None, "candidate is not a 3-input LayerNormalization"

    ff2_add = _producer(node.input[0], producers=producers)
    if ff2_add is None or ff2_add.op_type != "Add" or len(ff2_add.input) != 2:
        return None, "norm_out input is not the audited FFN residual Add"
    ff2_matmul_input, conv_residual_input, ff2_matmul = _matmul_input_and_residual_input(ff2_add, producers=producers)
    if ff2_matmul_input is None or conv_residual_input is None:
        return None, "norm_out residual Add does not split into FFN output plus conv residual"
    if ff2_matmul is None or not _is_projection_output_node(ff2_matmul) or len(ff2_matmul.input) < 2:
        return None, "FFN2 output MatMul is malformed"
    ff2_linear2_scale = _projection_output_scale(
        ff2_matmul_input,
        ff2_matmul,
        producers=producers,
        initializer_by_name=initializer_by_name,
        base_dir=base_dir,
    )
    if ff2_linear2_scale is None or not (np.isclose(ff2_linear2_scale, 1.0) or np.isclose(ff2_linear2_scale, 0.5)):
        return None, "FFN2 output projection scale is unsupported"
    ff2_silu = _producer(ff2_matmul.input[0], producers=producers)
    if ff2_silu is None or ff2_silu.op_type != "VulkanProjectionFusedSiluKeepMatMul":
        return None, "FFN2 input path is not VulkanProjectionFusedSiluKeepMatMul"
    ff2_norm = _producer(ff2_silu.input[0], producers=producers)
    if ff2_norm is None or ff2_norm.op_type != "LayerNormalization" or len(ff2_norm.input) != 3:
        return None, "FFN2 pre-LayerNormalization is malformed"
    if ff2_norm.input[0] != conv_residual_input:
        return None, "FFN2 pre-LayerNormalization does not consume the conv residual"

    conv_add = _producer(conv_residual_input, producers=producers)
    if conv_add is None or conv_add.op_type != "Add" or len(conv_add.input) != 2:
        return None, "conv residual path is not an Add"
    conv_transpose_input = None
    attention_residual_input = None
    for input_name in conv_add.input:
        producer = _producer(input_name, producers=producers)
        if producer is not None and producer.op_type == "Transpose":
            conv_transpose_input = input_name
        else:
            attention_residual_input = input_name
    if conv_transpose_input is None or attention_residual_input is None:
        return None, "conv residual Add does not split into conv output plus attention bypass"

    conv_transpose_out = _producer(conv_transpose_input, producers=producers)
    if conv_transpose_out is None or conv_transpose_out.op_type != "Transpose":
        return None, "conv output path is not the audited final transpose"
    conv_pw2 = _producer(conv_transpose_out.input[0], producers=producers)
    if conv_pw2 is None or conv_pw2.op_type != "Conv":
        return None, "conv pointwise_conv2 is malformed"
    conv_activation_mul = _producer(conv_pw2.input[0], producers=producers)
    if conv_activation_mul is None or conv_activation_mul.op_type != "Mul":
        return None, "conv activation multiply is malformed"
    conv_depthwise = _find_conv_producer_input(conv_activation_mul, producers=producers)
    if conv_depthwise is None or len(conv_depthwise.input) != 3:
        return None, "conv depthwise Conv is malformed"
    conv_pad = _producer(conv_depthwise.input[0], producers=producers)
    if conv_pad is None:
        return None, "conv depthwise input path is malformed"
    if conv_pad.op_type == "Pad":
        conv_where = _producer(conv_pad.input[0], producers=producers)
    else:
        conv_where = conv_pad
        conv_pad = None
    if conv_where is None or conv_where.op_type != "Where" or len(conv_where.input) != 3:
        return None, "conv mask Where is malformed"
    conv_glu_mul = _producer(conv_where.input[2], producers=producers)
    if conv_glu_mul is None or conv_glu_mul.op_type != "Mul":
        return None, "conv GLU multiply is malformed"
    conv_split = _find_split_producer_input(conv_glu_mul, producers=producers)
    if conv_split is None or len(conv_split.input) != 1:
        return None, "conv GLU split is malformed"
    conv_pw1 = _producer(conv_split.input[0], producers=producers)
    if conv_pw1 is None or conv_pw1.op_type != "Conv":
        return None, "conv pointwise_conv1 is malformed"
    conv_transpose_in = _producer(conv_pw1.input[0], producers=producers)
    if conv_transpose_in is None or conv_transpose_in.op_type != "Transpose":
        return None, "conv input transpose is malformed"
    norm_conv = _producer(conv_transpose_in.input[0], producers=producers)
    if norm_conv is None or norm_conv.op_type != "LayerNormalization" or len(norm_conv.input) != 3:
        return None, "norm_conv LayerNormalization is malformed"

    attention_match, attention_region_or_reason = _try_match_layer_attention_region(
        norm_conv,
        producers=producers,
        consumers=consumers,
        initializer_names=initializer_names,
        live_nodes=live_nodes,
    )
    if attention_match is None:
        return None, f"attention subgraph did not match: {attention_region_or_reason}"
    attention_region = attention_region_or_reason
    if attention_residual_input != attention_match.residual_output:
        return None, "conv residual Add does not use the internal attention residual output as its bypass"
    attention_layer_input = attention_match.layer_input

    ff1_add = _producer(attention_layer_input, producers=producers)
    if ff1_add is None or ff1_add.op_type != "Add" or len(ff1_add.input) != 2:
        return None, "FFN1 residual Add is malformed"
    ff1_matmul_input, layer_input, ff1_matmul = _matmul_input_and_residual_input(ff1_add, producers=producers)
    if ff1_matmul_input is None or layer_input is None:
        return None, "FFN1 residual Add does not split into FFN output plus layer input"
    if ff1_matmul is None or not _is_projection_output_node(ff1_matmul) or len(ff1_matmul.input) < 2:
        return None, "FFN1 output MatMul is malformed"
    ff1_linear2_scale = _projection_output_scale(
        ff1_matmul_input,
        ff1_matmul,
        producers=producers,
        initializer_by_name=initializer_by_name,
        base_dir=base_dir,
    )
    if ff1_linear2_scale is None or not (np.isclose(ff1_linear2_scale, 1.0) or np.isclose(ff1_linear2_scale, 0.5)):
        return None, "FFN1 output projection scale is unsupported"
    ff1_silu = _producer(ff1_matmul.input[0], producers=producers)
    if ff1_silu is None or ff1_silu.op_type != "VulkanProjectionFusedSiluKeepMatMul":
        return None, "FFN1 input path is not VulkanProjectionFusedSiluKeepMatMul"
    ff1_norm = _producer(ff1_silu.input[0], producers=producers)
    if ff1_norm is None or ff1_norm.op_type != "LayerNormalization" or len(ff1_norm.input) != 3:
        return None, "FFN1 pre-LayerNormalization is malformed"
    if ff1_norm.input[0] != layer_input:
        return None, "FFN1 pre-LayerNormalization does not consume the layer input"

    conv_mask = _unwrap_conv_mask_source(conv_where.input[0], producers=producers)
    pos_enc = attention_match.pos_enc
    attn_mask = attention_match.attn_mask

    stop_inputs = {
        layer_input,
        pos_enc,
        attention_match.attn_mask_boundary_input,
        conv_where.input[0],
        ff1_matmul.input[1],
        ff2_matmul.input[1],
    }
    region_nodes = _collect_region_nodes(
        start_output=node.output[0],
        stop_inputs=stop_inputs,
        initializer_names=initializer_names,
        producers=producers,
    )
    required_region_nodes = {
        _node_key(ff1_norm),
        _node_key(ff1_silu),
        _node_key(ff1_matmul),
        _node_key(ff1_add),
        _node_key(norm_conv),
        _node_key(conv_transpose_in),
        _node_key(conv_pw1),
        _node_key(conv_split),
        _node_key(conv_glu_mul),
        _node_key(conv_where),
        *({_node_key(conv_pad)} if conv_pad is not None else set()),
        _node_key(conv_depthwise),
        _node_key(conv_activation_mul),
        _node_key(conv_pw2),
        _node_key(conv_transpose_out),
        _node_key(conv_add),
        _node_key(ff2_norm),
        _node_key(ff2_silu),
        _node_key(ff2_matmul),
        _node_key(ff2_add),
        node_name,
    }
    if not required_region_nodes.issubset(region_nodes):
        return None, "candidate does not keep the full audited layer island inside one internal region"
    if not attention_region.issubset(region_nodes):
        return None, "candidate attention region is not fully internal to the layer island"
    layer_prefix = _layer_prefix(node_name)
    if layer_prefix is not None:
        region_nodes = _expand_region_with_same_layer_consumers(
            region_nodes=region_nodes,
            layer_prefix=layer_prefix,
            consumers=consumers,
            producers=producers,
        )
    preserved_live_export_nodes = _collect_preserved_live_export_nodes(
        region_nodes=region_nodes,
        final_output_name=node.output[0],
        consumers=consumers,
        producers=producers,
        initializer_names=initializer_names,
        stop_inputs=stop_inputs,
        live_nodes=live_nodes,
    )
    removable_region_nodes = region_nodes - preserved_live_export_nodes

    replacement = build_vulkan_encoder_layer_block_node(
        inputs=(
            layer_input,
            pos_enc,
            attn_mask,
            conv_mask,
            ff1_norm.input[1],
            ff1_norm.input[2],
            ff1_silu.input[1],
            ff1_matmul.input[1],
            *attention_match.contract_inputs_tail,
            conv_pw1.input[1],
            conv_depthwise.input[1],
            conv_depthwise.input[2],
            conv_pw2.input[1],
            ff2_norm.input[1],
            ff2_norm.input[2],
            ff2_silu.input[1],
            ff2_matmul.input[1],
            node.input[1],
            node.input[2],
        ),
        output=node.output[0],
        name=f"{node_name}__VulkanEncoderLayerBlock",
    )
    projection_scales = {
        ff1_matmul.input[1]: ff1_linear2_scale,
        ff2_matmul.input[1]: ff2_linear2_scale,
    }
    projection_scales = {name: scale for name, scale in projection_scales.items() if not np.isclose(scale, 1.0)}
    return replacement, removable_region_nodes, projection_scales


def rewrite_layer_island_model(
    input_model_path: Path,
    output_model_path: Path,
    *,
    node_name_filter: Callable[[str], bool] | None = None,
) -> LayerIslandRewriteResult:
    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan layer island patterns")

    encoder_model_path = _resolve_encoder_model(input_model_path)
    input_model = onnx.load(str(encoder_model_path), load_external_data=False)
    model = onnx.load(str(encoder_model_path), load_external_data=False)
    producers = _producer_by_output(input_model)
    consumers = _consumers_by_input(input_model)
    initializer_names = _initializer_names(input_model)
    model_base_dir = str(encoder_model_path.parent)
    initializer_by_name: dict[str, Any] = {
        initializer.name: initializer for initializer in input_model.graph.initializer if initializer.name
    }
    graph_inputs = _graph_input_names(input_model)
    live_nodes: set[str] = set()
    for graph_output in input_model.graph.output:
        live_nodes.update(
            _collect_region_nodes(
                start_output=graph_output.name,
                stop_inputs=set(),
                initializer_names=initializer_names,
                producers=producers,
            )
        )

    replacement_by_node_key: dict[str, Any] = {}
    remove_node_keys: set[str] = set()
    skipped_reasons: Counter[str] = Counter()
    rewritten_op_counts: Counter[str] = Counter()
    candidate_count = 0

    for node in input_model.graph.node:
        if node.op_type != "LayerNormalization" or len(node.input) != 3 or not node.output:
            continue
        node_name = _node_key(node)
        if node_name_filter is not None and not node_name_filter(node_name):
            continue
        if not ("/norm_out/LayerNormalization" in node_name or node_name.endswith("__NormOut")):
            continue
        candidate_count += 1
        match_result = _try_match_layer_candidate(
            node,
            producers=producers,
            consumers=consumers,
            initializer_names=initializer_names,
            initializer_by_name=initializer_by_name,
            base_dir=model_base_dir,
            live_nodes=live_nodes,
        )
        if match_result[0] is None:
            skipped_reasons[str(match_result[1])] += 1
            continue
        replacement, region_or_reason, projection_scales = match_result
        for weight_name, scale in projection_scales.items():
            source_weight_initializer = initializer_by_name.get(weight_name)
            if source_weight_initializer is None:
                skipped_reasons[f"missing weight tensor for scaled FFN projection: {weight_name}"] += 1
                replacement = None
                region_or_reason = f"missing weight tensor for scaled FFN projection: {weight_name}"
                break
            try:
                source_weight = np.asarray(
                    onnx.numpy_helper.to_array(source_weight_initializer, base_dir=model_base_dir),
                    dtype=np.float32,
                )
            except Exception:
                skipped_reasons[f"could not read FFN projection weight for scaling: {weight_name}"] += 1
                replacement = None
                region_or_reason = f"could not read FFN projection weight for scaling: {weight_name}"
                break
            scaled_weight_name = _scaled_weight_name(weight_name, scale=scale)
            if scaled_weight_name not in initializer_by_name:
                scaled_value = (source_weight * float(scale)).astype(np.float32)
                scaled_initializer = onnx.helper.make_tensor(
                    scaled_weight_name,
                    onnx.TensorProto.FLOAT,
                    scaled_value.shape,
                    scaled_value.flatten(),
                )
                model.graph.initializer.append(scaled_initializer)
                initializer_by_name[scaled_weight_name] = scaled_initializer
            replacement.input[:] = [
                scaled_weight_name if value == weight_name else value for value in replacement.input
            ]
        if replacement is None:
            skipped_reasons[str(region_or_reason)] += 1
            continue
        region_nodes = region_or_reason
        stop_inputs = set(replacement.input[:4])
        if not stop_inputs.issubset(graph_inputs | set(producers.keys())):
            skipped_reasons["candidate boundary inputs are outside the supported graph family"] += 1
            continue
        replacement_by_node_key[node_name] = replacement
        remove_node_keys.update(region_nodes - {node_name})
        rewritten_op_counts[replacement.op_type] += 1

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
    return LayerIslandRewriteResult(
        input_model_path=_resolve_encoder_model(input_model_path),
        output_model_path=output_model_path,
        rewritten_nodes=rewritten_node_count,
        rewritten_op_counts=dict(sorted(rewritten_op_counts.items())),
        skipped_candidates=candidate_count - rewritten_node_count,
        skipped_reasons=dict(sorted(skipped_reasons.items())),
    )
