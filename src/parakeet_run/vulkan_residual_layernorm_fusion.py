"""Audit residual Add + LayerNormalization fusion candidates for Vulkan."""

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

Shape = tuple[int | str | None, ...]
HIDDEN_SIZE = 1024


@dataclass(frozen=True)
class ResidualLayerNormFusionPattern:
    add_node: str
    layernorm_node: str
    add_output: str
    layernorm_output: str
    add_output_shape: Shape | None
    add_output_dtype: str | None
    add_output_consumer_ops: tuple[str, ...]
    add_output_consumer_count: int
    scale_input: str
    scale_shape: Shape | None
    scale_dtype: str | None
    bias_input: str
    bias_shape: Shape | None
    bias_dtype: str | None
    axis: int | None
    epsilon: float | None
    safe_fusion_candidate: bool
    reason: str


@dataclass(frozen=True)
class ResidualLayerNormRewriteResult:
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

    for value_info in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        if shape := _shape_from_value_info(value_info):
            shape_map[value_info.name] = shape
        tensor_type = value_info.type.tensor_type
        if tensor_type.elem_type:
            dtype_map[value_info.name] = int(tensor_type.elem_type)

    return shape_map, dtype_map


def _load_model_with_shapes(path: Path) -> Any:
    if onnx is None or shape_inference is None:
        raise RuntimeError("onnx is required to audit residual LayerNormalization fusion patterns")

    model = onnx.load(str(_resolve_encoder_model(path)), load_external_data=False)
    try:
        return shape_inference.infer_shapes(model, data_prop=False)
    except Exception:  # pragma: no cover - shape inference can fail on future exported graphs
        return model


def _node_attr_int(node: Any, name: str, default: int | None = None) -> int | None:
    if onnx is None:
        return default
    for attr in node.attribute:
        if attr.name == name:
            return int(onnx.helper.get_attribute_value(attr))
    return default


def _node_attr_float(node: Any, name: str, default: float | None = None) -> float | None:
    if onnx is None:
        return default
    for attr in node.attribute:
        if attr.name == name:
            return float(onnx.helper.get_attribute_value(attr))
    return default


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


def _consumer_combo(consumers: list[Any]) -> tuple[str, ...]:
    return tuple(sorted(node.op_type for node in consumers))


def _is_hidden_compatible(add_shape: Shape | None, scale_shape: Shape | None) -> bool:
    if scale_shape != (HIDDEN_SIZE,):
        return False
    if add_shape is None:
        return True
    if len(add_shape) < 1:
        return False
    last_dim = add_shape[-1]
    return last_dim in (HIDDEN_SIZE, None, "?") or isinstance(last_dim, str)


def _classify_pattern(
    *,
    add_shape: Shape | None,
    add_dtype: int | None,
    scale_shape: Shape | None,
    scale_dtype: int | None,
    bias_shape: Shape | None,
    bias_dtype: int | None,
    axis: int | None,
    layernorm_outputs: int,
) -> tuple[bool, str]:
    if TensorProto is None:
        return False, "onnx TensorProto is unavailable"
    if add_dtype not in (None, TensorProto.FLOAT):
        return False, "Add output is not fp32"
    if scale_dtype != TensorProto.FLOAT or bias_dtype != TensorProto.FLOAT:
        return False, "LayerNormalization scale/bias are not fp32 initializers"
    if not _is_hidden_compatible(add_shape, scale_shape):
        return False, "LayerNormalization scale shape or Add hidden dimension is not the audited 1024-wide encoder form"
    if bias_shape != (HIDDEN_SIZE,):
        return False, "LayerNormalization bias shape is not the audited 1024-wide encoder form"
    if axis != -1:
        return False, "LayerNormalization axis is not the audited last-dimension form"
    if layernorm_outputs != 1:
        return False, "LayerNormalization has optional extra outputs, which are not handled by the narrow fusion"
    return True, "fp32 residual Add feeds last-dimension 1024-wide LayerNormalization"


def audit_residual_layernorm_fusion(model_path: Path) -> list[ResidualLayerNormFusionPattern]:
    """Audit Add outputs consumed by LayerNormalization nodes."""

    if TensorProto is None:
        raise RuntimeError("onnx is required to audit residual LayerNormalization fusion patterns")

    model = _load_model_with_shapes(model_path)
    shape_map, dtype_map = _collect_shape_and_dtype_maps(model)
    consumers: dict[str, list[Any]] = defaultdict(list)
    producer_by_output: dict[str, Any] = {}
    for node in model.graph.node:
        for output in node.output:
            producer_by_output[output] = node
        for input_name in node.input:
            consumers[input_name].append(node)

    patterns: list[ResidualLayerNormFusionPattern] = []
    for add in model.graph.node:
        if add.op_type != "Add" or not add.output:
            continue
        add_output = add.output[0]
        add_consumers = consumers.get(add_output, [])
        for layernorm in add_consumers:
            if layernorm.op_type != "LayerNormalization" or len(layernorm.input) < 3 or not layernorm.output:
                continue
            scale_input = layernorm.input[1]
            bias_input = layernorm.input[2]
            axis = _node_attr_int(layernorm, "axis", -1)
            epsilon = _node_attr_float(layernorm, "epsilon", 1e-5)
            safe, reason = _classify_pattern(
                add_shape=shape_map.get(add_output),
                add_dtype=dtype_map.get(add_output),
                scale_shape=shape_map.get(scale_input),
                scale_dtype=dtype_map.get(scale_input),
                bias_shape=shape_map.get(bias_input),
                bias_dtype=dtype_map.get(bias_input),
                axis=axis,
                layernorm_outputs=len(layernorm.output),
            )
            patterns.append(
                ResidualLayerNormFusionPattern(
                    add_node=add.name or add_output,
                    layernorm_node=layernorm.name or layernorm.output[0],
                    add_output=add_output,
                    layernorm_output=layernorm.output[0],
                    add_output_shape=shape_map.get(add_output),
                    add_output_dtype=_dtype_name(dtype_map.get(add_output)),
                    add_output_consumer_ops=_consumer_combo(add_consumers),
                    add_output_consumer_count=len(add_consumers),
                    scale_input=scale_input,
                    scale_shape=shape_map.get(scale_input),
                    scale_dtype=_dtype_name(dtype_map.get(scale_input)),
                    bias_input=bias_input,
                    bias_shape=shape_map.get(bias_input),
                    bias_dtype=_dtype_name(dtype_map.get(bias_input)),
                    axis=axis,
                    epsilon=epsilon,
                    safe_fusion_candidate=safe,
                    reason=reason,
                )
            )
    return patterns


def _shape_key(shape: Shape | None) -> str:
    if shape is None:
        return "unknown"
    return "[" + ", ".join("?" if dim is None else str(dim) for dim in shape) + "]"


def rewrite_residual_layernorm_fusion_model(
    input_model_path: Path,
    output_model_path: Path,
    *,
    node_name_filter: Callable[[str], bool] | None = None,
) -> ResidualLayerNormRewriteResult:
    """Rewrite safe residual Add -> LayerNormalization pairs to a Vulkan custom op."""

    if onnx is None:
        raise RuntimeError("onnx is required to rewrite residual LayerNormalization fusion patterns")

    patterns = audit_residual_layernorm_fusion(input_model_path)
    safe_patterns = [pattern for pattern in patterns if pattern.safe_fusion_candidate]
    if node_name_filter is not None:
        selected_patterns = [
            pattern
            for pattern in safe_patterns
            if node_name_filter(pattern.add_node) or node_name_filter(pattern.layernorm_node)
        ]
        skipped_by_selector = len(safe_patterns) - len(selected_patterns)
        safe_patterns = selected_patterns
    else:
        skipped_by_selector = 0

    selected_by_layernorm = {pattern.layernorm_node: pattern for pattern in safe_patterns}
    skipped_reasons: Counter[str] = Counter(pattern.reason for pattern in patterns if not pattern.safe_fusion_candidate)
    if skipped_by_selector:
        skipped_reasons["candidate excluded by layer/op selector"] += skipped_by_selector

    model = onnx.load(str(_resolve_encoder_model(input_model_path)), load_external_data=False)
    replacement_by_node_key: dict[str, Any] = {}
    rewritten_op_counts: Counter[str] = Counter()

    for layernorm_name, pattern in selected_by_layernorm.items():
        replacement_by_node_key[layernorm_name] = onnx.helper.make_node(
            "VulkanResidualAddLayerNorm",
            [pattern.add_output, pattern.scale_input, pattern.bias_input],
            [pattern.layernorm_output],
            name=f"{layernorm_name}__VulkanResidualAddLayerNorm",
            domain="com.microsoft",
            axis=pattern.axis,
            epsilon=pattern.epsilon if pattern.epsilon is not None else 1e-5,
        )
        rewritten_op_counts["LayerNormalization"] += 1

    rewritten_nodes: list[Any] = []
    for node in model.graph.node:
        replacement = replacement_by_node_key.get(_node_key(node))
        if replacement is None:
            rewritten_nodes.append(node)
            continue
        rewritten_nodes.append(replacement)

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)

    if rewritten_op_counts:
        _ensure_ms_opset(model)

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output_model_path))
    rewritten_node_count = sum(rewritten_op_counts.values())

    return ResidualLayerNormRewriteResult(
        input_model_path=_resolve_encoder_model(input_model_path),
        output_model_path=output_model_path,
        rewritten_nodes=rewritten_node_count,
        rewritten_op_counts=dict(sorted(rewritten_op_counts.items())),
        skipped_candidates=len(patterns) - rewritten_node_count,
        skipped_reasons=dict(sorted(skipped_reasons.items())),
    )


def summarize_residual_layernorm_fusion(patterns: list[ResidualLayerNormFusionPattern]) -> dict[str, Any]:
    safe_patterns = [pattern for pattern in patterns if pattern.safe_fusion_candidate]
    skipped_patterns = [pattern for pattern in patterns if not pattern.safe_fusion_candidate]
    consumer_combo_counts = Counter("+".join(pattern.add_output_consumer_ops) for pattern in patterns)
    safe_consumer_combo_counts = Counter("+".join(pattern.add_output_consumer_ops) for pattern in safe_patterns)
    shape_counts = Counter(_shape_key(pattern.add_output_shape) for pattern in patterns)
    scale_shape_counts = Counter(_shape_key(pattern.scale_shape) for pattern in patterns)
    epsilon_counts = Counter(str(pattern.epsilon) for pattern in patterns)
    skipped_reasons = Counter(pattern.reason for pattern in skipped_patterns)

    return {
        "patterns": len(patterns),
        "safe_candidates": len(safe_patterns),
        "skipped_candidates": len(skipped_patterns),
        "consumer_combo_counts": dict(sorted(consumer_combo_counts.items())),
        "safe_consumer_combo_counts": dict(sorted(safe_consumer_combo_counts.items())),
        "add_output_shape_counts": dict(sorted(shape_counts.items())),
        "scale_shape_counts": dict(sorted(scale_shape_counts.items())),
        "epsilon_counts": dict(sorted(epsilon_counts.items())),
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "safe_examples": [pattern.__dict__ for pattern in safe_patterns[:10]],
        "skipped_examples": [pattern.__dict__ for pattern in skipped_patterns[:10]],
    }


def residual_layernorm_fusion_report_to_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "# Residual Add + LayerNormalization Vulkan fusion audit",
        "",
        "This report audits residual `Add` outputs that feed `LayerNormalization` and classifies the narrow ",
        "1024-wide fp32 encoder cases that are candidates for a future Vulkan fused/device-resident path.",
        "",
        "## Graph variant",
        "",
        f"- model path: `{report.get('model_path', '<unknown>')}`",
        "",
        "## Summary",
        "",
        f"- patterns: `{summary['patterns']}`",
        f"- safe candidates: `{summary['safe_candidates']}`",
        f"- skipped candidates: `{summary['skipped_candidates']}`",
        "",
        "## Consumer fanout",
        "",
        "| Add output consumers | all patterns | safe candidates |",
        "| --- | ---: | ---: |",
    ]
    safe_combo_counts = summary["safe_consumer_combo_counts"]
    for combo, count in summary["consumer_combo_counts"].items():
        lines.append(f"| `{combo}` | {count} | {safe_combo_counts.get(combo, 0)} |")

    lines.extend(
        [
            "",
            "## Shape and attribute counts",
            "",
            "| field | value | count |",
            "| --- | --- | ---: |",
        ]
    )
    for value, count in summary["add_output_shape_counts"].items():
        lines.append(f"| Add output shape | `{value}` | {count} |")
    for value, count in summary["scale_shape_counts"].items():
        lines.append(f"| scale shape | `{value}` | {count} |")
    for value, count in summary["epsilon_counts"].items():
        lines.append(f"| epsilon | `{value}` | {count} |")

    lines.extend(
        [
            "",
            "## Skipped reasons",
            "",
        ]
    )
    if summary["skipped_reasons"]:
        lines.extend(f"- `{reason}`: {count}" for reason, count in summary["skipped_reasons"].items())
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            "## Implementation invariants",
            "",
            "- fp32 Add output feeding an ONNX `LayerNormalization` node",
            "- last-dimension normalization (`axis=-1`)",
            "- gamma and beta initializers are fp32 tensors with shape `[1024]`",
            "- Add output hidden dimension is known or symbolically compatible with `1024`",
            "- LayerNormalization has only the normalized output; optional mean/inv-std outputs "
            "stay on the existing path",
            "- fanout patterns are allowed only if the future rewrite preserves the exact Add "
            "output for other consumers",
            "- unsupported ranks, dtypes, hidden sizes, attrs, or optional outputs are skipped",
            "",
            "## Next implementation step",
            "",
            "Build a synthetic parity harness and guarded custom-op/rewrite design for terminal "
            "and fanout variants before enabling any real encoder rewrite.",
            "",
        ]
    )
    return "\n".join(lines)


def write_residual_layernorm_fusion_report(report: dict[str, Any], json_out: Path, markdown_out: Path) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    markdown_out.parent.mkdir(parents=True, exist_ok=True)
    markdown_out.write_text(residual_layernorm_fusion_report_to_markdown(report))
