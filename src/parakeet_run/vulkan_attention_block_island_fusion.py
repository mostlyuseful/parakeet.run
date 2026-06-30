"""Rewrite a narrow audited attention block to a large-region Vulkan custom op."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parakeet_run.vulkan_attention_block_island import build_vulkan_encoder_attention_block_node

try:
    import onnx
except ImportError:  # pragma: no cover
    onnx = None  # type: ignore[assignment]


@dataclass(frozen=True)
class AttentionBlockIslandRewriteResult:
    input_model_path: Path
    output_model_path: Path
    rewritten_nodes: int
    rewritten_op_counts: dict[str, int]
    skipped_candidates: int
    skipped_reasons: dict[str, int]


EXPECTED_Q_TRANSPOSE_PERM = [0, 2, 1, 3]
EXPECTED_VALUE_TRANSPOSE_PERM = [0, 2, 1, 3]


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


def _producer_by_output(model: Any) -> dict[str, Any]:
    return {output: node for node in model.graph.node for output in node.output}


def _consumers_by_input(model: Any) -> dict[str, list[Any]]:
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            consumers[input_name].append(node)
    return consumers


def _initializer_names(model: Any) -> set[str]:
    return {initializer.name for initializer in model.graph.initializer}


def _graph_input_names(model: Any) -> set[str]:
    return {value.name for value in model.graph.input}


def _node_attr_ints(node: Any, name: str) -> list[int] | None:
    if onnx is None:
        return None
    for attr in node.attribute:
        if attr.name == name:
            return [int(v) for v in onnx.helper.get_attribute_value(attr)]
    return None


def _producer(name: str, *, producers: dict[str, Any]) -> Any | None:
    return producers.get(name)


def _other_input(node: Any, known_input: str) -> str | None:
    for input_name in node.input:
        if input_name != known_input:
            return input_name
    return None


def _unwrap_mask_source(mask_input: str, *, producers: dict[str, Any]) -> str:
    mask_producer = producers.get(mask_input)
    if mask_producer is not None and mask_producer.op_type == "Unsqueeze" and mask_producer.input:
        return mask_producer.input[0]
    return mask_input


def _all_region_outputs_internal(
    *,
    region_nodes: set[str],
    final_output_name: str,
    consumers: dict[str, list[Any]],
    producers: dict[str, Any],
) -> bool:
    for output_name, producer in producers.items():
        producer_key = _node_key(producer)
        if producer_key not in region_nodes:
            continue
        if output_name == final_output_name:
            continue
        for consumer in consumers.get(output_name, []):
            if _node_key(consumer) not in region_nodes:
                return False
    return True


def _collect_region_nodes(
    *,
    start_output: str,
    stop_inputs: set[str],
    initializer_names: set[str],
    producers: dict[str, Any],
) -> set[str]:
    region: set[str] = set()
    stack = [start_output]
    visited_outputs: set[str] = set()
    while stack:
        output_name = stack.pop()
        if output_name in visited_outputs or output_name in stop_inputs or output_name in initializer_names:
            continue
        visited_outputs.add(output_name)
        producer = producers.get(output_name)
        if producer is None:
            continue
        key = _node_key(producer)
        if key in region:
            continue
        region.add(key)
        stack.extend(producer.input)
    return region


def _try_match_attention_block_candidate(  # noqa: C901
    node: Any,
    *,
    producers: dict[str, Any],
    consumers: dict[str, list[Any]],
    initializer_names: set[str],
) -> tuple[Any, set[str]] | tuple[None, str]:
    node_name = _node_key(node)
    if node.op_type != "LayerNormalization" or len(node.input) != 3 or not node.output:
        return None, "candidate is not a 3-input LayerNormalization"

    residual_add = _producer(node.input[0], producers=producers)
    if residual_add is None or residual_add.op_type != "Add" or len(residual_add.input) != 2:
        return None, "norm_conv input is not a 2-input residual Add"
    residual_add_external_consumers = [
        consumer for consumer in consumers.get(residual_add.output[0], []) if _node_key(consumer) != node_name
    ]
    if residual_add_external_consumers:
        return None, (
            "residual Add output fans out beyond norm_conv; "
            "the current single-output attention-block contract cannot preserve the conv bypass"
        )

    out_proj_input = None
    x_input = None
    for input_name in residual_add.input:
        producer = _producer(input_name, producers=producers)
        if producer is not None and producer.op_type == "MatMul":
            out_proj_input = input_name
        else:
            x_input = input_name
    if out_proj_input is None or x_input is None:
        return None, "residual Add does not split into output projection plus layer input"

    out_proj = _producer(out_proj_input, producers=producers)
    if out_proj is None or len(out_proj.input) != 2:
        return None, "output projection MatMul is malformed"

    merged = _producer(out_proj.input[0], producers=producers)
    if merged is None or merged.op_type != "Reshape" or len(merged.input) != 2:
        return None, "output projection does not consume merged attention output"

    value_transpose = _producer(merged.input[0], producers=producers)
    if value_transpose is None or value_transpose.op_type != "Transpose":
        return None, "merged attention output does not come from a Transpose"
    if _node_attr_ints(value_transpose, "perm") != EXPECTED_VALUE_TRANSPOSE_PERM:
        return None, "value transpose perm is outside the audited form"

    value_attention = _producer(value_transpose.input[0], producers=producers)
    if value_attention is None or value_attention.op_type != "VulkanProjectionAttentionMatMul":
        return None, "value path does not use VulkanProjectionAttentionMatMul"
    if len(value_attention.input) != 3:
        return None, "value attention custom op is malformed"

    masked_softmax = _producer(value_attention.input[0], producers=producers)
    if masked_softmax is None or masked_softmax.op_type != "VulkanAttentionMaskedSoftmax":
        return None, "value attention lhs is not VulkanAttentionMaskedSoftmax"
    if len(masked_softmax.input) != 2:
        return None, "masked softmax custom op is malformed"

    v_matmul = _producer(value_attention.input[1], producers=producers)
    if v_matmul is None or v_matmul.op_type != "MatMul" or len(v_matmul.input) != 2:
        return None, "value projection MatMul is malformed"

    score_div = _producer(masked_softmax.input[0], producers=producers)
    if score_div is None or score_div.op_type != "Div" or len(score_div.input) != 2:
        return None, "masked softmax input is not the audited score Div"

    score_add = _producer(score_div.input[0], producers=producers)
    if score_add is None or score_add.op_type != "Add" or len(score_add.input) != 2:
        return None, "score Div input is not an Add of QK and positional scores"

    qk_attention = None
    positional_score_input = None
    for input_name in score_add.input:
        producer = _producer(input_name, producers=producers)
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
        if consumer.op_type == "Add" and len(consumer.input) == 2 and consumer.input[0] == q_reshape.output[0]:
            transpose_consumer_candidates = [
                next_consumer
                for next_consumer in consumers.get(consumer.output[0], [])
                if next_consumer.op_type == "Transpose"
                and _node_attr_ints(next_consumer, "perm") == EXPECTED_Q_TRANSPOSE_PERM
            ]
            if not transpose_consumer_candidates:
                continue
            for transpose_candidate in transpose_consumer_candidates:
                for attn_candidate in consumers.get(transpose_candidate.output[0], []):
                    if (
                        attn_candidate.op_type == "VulkanProjectionAttentionMatMul"
                        and attn_candidate is not qk_attention
                    ):
                        q_with_v = consumer
                        pos_attention = attn_candidate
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
    attn_mask = _unwrap_mask_source(masked_softmax.input[1], producers=producers)

    stop_inputs = {x_input, pos_enc, attn_mask}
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
        _node_key(masked_softmax),
        _node_key(value_attention),
        _node_key(out_proj),
        _node_key(residual_add),
        node_name,
    }
    if not required_region_nodes.issubset(region_nodes):
        return None, "candidate does not keep the full audited attention block inside one internal region"
    if not _all_region_outputs_internal(
        region_nodes=region_nodes,
        final_output_name=node.output[0],
        consumers=consumers,
        producers=producers,
    ):
        return None, "candidate has non-audited external consumers inside the attention block"

    replacement = build_vulkan_encoder_attention_block_node(
        inputs=(
            x_input,
            pos_enc,
            attn_mask,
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
        output=node.output[0],
        name=f"{node_name}__VulkanEncoderAttentionBlock",
    )
    return replacement, region_nodes


def rewrite_attention_block_island_model(
    input_model_path: Path,
    output_model_path: Path,
    *,
    node_name_filter: Callable[[str], bool] | None = None,
) -> AttentionBlockIslandRewriteResult:
    if onnx is None:
        raise RuntimeError("onnx is required to rewrite Vulkan attention block island patterns")

    input_model = onnx.load(str(_resolve_encoder_model(input_model_path)), load_external_data=False)
    model = onnx.load(str(_resolve_encoder_model(input_model_path)), load_external_data=False)
    producers = _producer_by_output(input_model)
    consumers = _consumers_by_input(input_model)
    initializer_names = _initializer_names(input_model)
    graph_inputs = _graph_input_names(input_model)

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
        if not ("/norm_conv/LayerNormalization" in node_name or node_name.endswith("__NormConv")):
            continue
        candidate_count += 1
        replacement, region_or_reason = _try_match_attention_block_candidate(
            node,
            producers=producers,
            consumers=consumers,
            initializer_names=initializer_names,
        )
        if replacement is None:
            skipped_reasons[str(region_or_reason)] += 1
            continue
        region_nodes = region_or_reason
        stop_inputs = set(replacement.input[:3])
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
    return AttentionBlockIslandRewriteResult(
        input_model_path=_resolve_encoder_model(input_model_path),
        output_model_path=output_model_path,
        rewritten_nodes=rewritten_node_count,
        rewritten_op_counts=dict(sorted(rewritten_op_counts.items())),
        skipped_candidates=candidate_count - rewritten_node_count,
        skipped_reasons=dict(sorted(skipped_reasons.items())),
    )
