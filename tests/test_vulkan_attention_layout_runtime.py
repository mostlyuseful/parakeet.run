from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from parakeet_run.vulkan_verify import extract_profile_kernel_providers

VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"
CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"


@dataclass(frozen=True)
class AttentionLayoutCase:
    name: str
    reshape_dims: tuple[int, int, int, int]
    perm: tuple[int, int, int, int]
    lhs_shape: tuple[int, int, int, int]
    expected_output_shape: tuple[int, int, int, int]
    with_shape_consumer: bool


CASES = (
    AttentionLayoutCase(
        name="qk-4",
        reshape_dims=(1, 4, 8, 128),
        perm=(0, 2, 3, 1),
        lhs_shape=(1, 8, 4, 128),
        expected_output_shape=(1, 8, 4, 4),
        with_shape_consumer=False,
    ),
    AttentionLayoutCase(
        name="value-128",
        reshape_dims=(1, 4, 8, 128),
        perm=(0, 2, 1, 3),
        lhs_shape=(1, 8, 4, 4),
        expected_output_shape=(1, 8, 4, 128),
        with_shape_consumer=True,
    ),
)


def _vulkan_execution_provider_available() -> bool:
    ort = pytest.importorskip("onnxruntime")
    return VULKAN_EXECUTION_PROVIDER in ort.get_available_providers()


def _deterministic_inputs(case: AttentionLayoutCase) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(20260604)
    projection_input = rng.normal(
        loc=0.0,
        scale=0.2,
        size=(case.reshape_dims[0], case.reshape_dims[1], 1024),
    ).astype(np.float32)
    lhs = rng.normal(loc=0.0, scale=0.2, size=case.lhs_shape).astype(np.float32)
    weights = rng.normal(loc=0.0, scale=0.2, size=(1024, 1024)).astype(np.float32)
    return {
        "projection_input": projection_input,
        "lhs": lhs,
        "shape": np.asarray(case.reshape_dims, dtype=np.int64),
    }, weights


def _write_reference_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    outputs = [helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, list(case.expected_output_shape))]
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node("Reshape", ["projection_output", "shape"], ["reshape_out"], name="ProjectionReshape"),
        helper.make_node(
            "Transpose", ["reshape_out"], ["transpose_out"], name="ProjectionTranspose", perm=list(case.perm)
        ),
        helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_out"], name="AttentionMatMul"),
    ]
    if case.with_shape_consumer:
        outputs.append(helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4]))
        nodes.extend(
            [
                helper.make_node("Shape", ["transpose_out"], ["transpose_shape"], name="TransposeShapeConsumer"),
                helper.make_node("Identity", ["transpose_shape"], ["shape_out"], name="ShapeSink"),
            ]
        )

    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-layout-reference-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            outputs,
            initializer=[numpy_helper.from_array(weights, name="projection_weight")],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_fused_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    outputs = [helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, list(case.expected_output_shape))]
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["lhs", "projection_output", "shape"],
            ["attn_out", "transpose_shape"],
            name="VulkanProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=list(case.perm),
        ),
    ]
    if case.with_shape_consumer:
        outputs.append(helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4]))
        nodes.append(helper.make_node("Identity", ["transpose_shape"], ["shape_out"], name="ShapeSink"))

    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-layout-fused-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            outputs,
            initializer=[numpy_helper.from_array(weights, name="projection_weight")],
        ),
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_reference_add_shape_consumer_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    bias_shape = list(case.expected_output_shape)
    outputs = [
        helper.make_tensor_value_info("add_out", TensorProto.FLOAT, bias_shape),
        helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4]),
    ]
    bias = numpy_helper.from_array(np.full(case.expected_output_shape, 0.25, dtype=np.float32), name="attention_bias")
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node("Reshape", ["projection_output", "shape"], ["reshape_out"], name="ProjectionReshape"),
        helper.make_node(
            "Transpose", ["reshape_out"], ["transpose_out"], name="ProjectionTranspose", perm=list(case.perm)
        ),
        helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_out"], name="AttentionMatMul"),
        helper.make_node("Add", ["attn_out", "attention_bias"], ["add_out"], name="AttentionBiasAdd"),
        helper.make_node("Shape", ["attn_out"], ["shape_out"], name="AttentionShapeConsumer"),
    ]

    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-layout-add-shape-reference-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            outputs,
            initializer=[numpy_helper.from_array(weights, name="projection_weight"), bias],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_fused_add_shape_consumer_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    bias_shape = list(case.expected_output_shape)
    outputs = [
        helper.make_tensor_value_info("add_out", TensorProto.FLOAT, bias_shape),
        helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4]),
    ]
    bias = numpy_helper.from_array(np.full(case.expected_output_shape, 0.25, dtype=np.float32), name="attention_bias")
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["lhs", "projection_output", "shape"],
            ["attn_out", "transpose_shape"],
            name="VulkanProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=list(case.perm),
        ),
        helper.make_node("Add", ["attn_out", "attention_bias"], ["add_out"], name="AttentionBiasAdd"),
        helper.make_node("Shape", ["attn_out"], ["shape_out"], name="AttentionShapeConsumer"),
    ]

    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-layout-add-shape-fused-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            outputs,
            initializer=[numpy_helper.from_array(weights, name="projection_weight"), bias],
        ),
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_reference_add_div_shape_consumer_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    output_shape = list(case.expected_output_shape)
    outputs = [
        helper.make_tensor_value_info("div_out", TensorProto.FLOAT, output_shape),
        helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4]),
    ]
    bias = numpy_helper.from_array(np.full(case.expected_output_shape, 0.25, dtype=np.float32), name="attention_bias")
    scale = numpy_helper.from_array(np.asarray([2.0], dtype=np.float32), name="attention_divisor")
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node("Reshape", ["projection_output", "shape"], ["reshape_out"], name="ProjectionReshape"),
        helper.make_node(
            "Transpose", ["reshape_out"], ["transpose_out"], name="ProjectionTranspose", perm=list(case.perm)
        ),
        helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_out"], name="AttentionMatMul"),
        helper.make_node("Add", ["attn_out", "attention_bias"], ["add_out"], name="AttentionBiasAdd"),
        helper.make_node("Div", ["add_out", "attention_divisor"], ["div_out"], name="AttentionBiasDiv"),
        helper.make_node("Shape", ["attn_out"], ["shape_out"], name="AttentionShapeConsumer"),
    ]

    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-layout-add-div-shape-reference-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            outputs,
            initializer=[numpy_helper.from_array(weights, name="projection_weight"), bias, scale],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_fused_add_div_shape_consumer_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    output_shape = list(case.expected_output_shape)
    outputs = [
        helper.make_tensor_value_info("div_out", TensorProto.FLOAT, output_shape),
        helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4]),
    ]
    bias = numpy_helper.from_array(np.full(case.expected_output_shape, 0.25, dtype=np.float32), name="attention_bias")
    scale = numpy_helper.from_array(np.asarray([2.0], dtype=np.float32), name="attention_divisor")
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["lhs", "projection_output", "shape"],
            ["attn_out", "transpose_shape"],
            name="VulkanProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=list(case.perm),
        ),
        helper.make_node("Add", ["attn_out", "attention_bias"], ["add_out"], name="AttentionBiasAdd"),
        helper.make_node("Div", ["add_out", "attention_divisor"], ["div_out"], name="AttentionBiasDiv"),
        helper.make_node("Shape", ["attn_out"], ["shape_out"], name="AttentionShapeConsumer"),
    ]

    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-layout-add-div-shape-fused-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            outputs,
            initializer=[numpy_helper.from_array(weights, name="projection_weight"), bias, scale],
        ),
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_reference_attention_output_transpose_model(
    path: Path, case: AttentionLayoutCase, weights: np.ndarray
) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    merged_shape = [case.lhs_shape[0], case.lhs_shape[2], case.lhs_shape[1] * case.expected_output_shape[-1]]
    minus_one = numpy_helper.from_array(np.asarray([-1], dtype=np.int64), name="minus_one")
    batch_index = numpy_helper.from_array(np.asarray(0, dtype=np.int64), name="batch_index")
    hidden = numpy_helper.from_array(
        np.asarray([case.lhs_shape[1] * case.expected_output_shape[-1]], dtype=np.int64), name="hidden"
    )
    outputs = [
        helper.make_tensor_value_info("merged_out", TensorProto.FLOAT, merged_shape),
        helper.make_tensor_value_info("batch_dim", TensorProto.INT64, []),
    ]
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node("Reshape", ["projection_output", "shape"], ["reshape_out"], name="ProjectionReshape"),
        helper.make_node(
            "Transpose", ["reshape_out"], ["transpose_out"], name="ProjectionTranspose", perm=list(case.perm)
        ),
        helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_value"], name="AttentionValueMatMul"),
        helper.make_node(
            "Transpose", ["attn_value"], ["attn_value_transpose"], name="ValueTranspose", perm=[0, 2, 1, 3]
        ),
        helper.make_node("Shape", ["transpose_out"], ["transpose_shape"], name="TransposeShapeConsumer"),
        helper.make_node("Gather", ["transpose_shape", "batch_index"], ["batch_dim"], name="BatchDimGather", axis=0),
        helper.make_node("Unsqueeze", ["batch_dim", "minus_one"], ["batch_dim_unsqueezed"], name="BatchDimUnsqueeze"),
        helper.make_node(
            "Concat", ["batch_dim_unsqueezed", "minus_one", "hidden"], ["merged_shape"], name="MergedShape", axis=0
        ),
        helper.make_node("Reshape", ["attn_value_transpose", "merged_shape"], ["merged_out"], name="ValueMerge"),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-layout-output-transpose-reference-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            outputs,
            initializer=[numpy_helper.from_array(weights, name="projection_weight"), minus_one, batch_index, hidden],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_fused_attention_output_transpose_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    merged_shape = [case.lhs_shape[0], case.lhs_shape[2], case.lhs_shape[1] * case.expected_output_shape[-1]]
    minus_one = numpy_helper.from_array(np.asarray([-1], dtype=np.int64), name="minus_one")
    batch_index = numpy_helper.from_array(np.asarray(0, dtype=np.int64), name="batch_index")
    hidden = numpy_helper.from_array(
        np.asarray([case.lhs_shape[1] * case.expected_output_shape[-1]], dtype=np.int64), name="hidden"
    )
    outputs = [
        helper.make_tensor_value_info("merged_out", TensorProto.FLOAT, merged_shape),
        helper.make_tensor_value_info("batch_dim", TensorProto.INT64, []),
    ]
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["lhs", "projection_output", "shape"],
            ["attn_value_transpose", "transpose_shape"],
            name="VulkanProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=list(case.perm),
            output_transpose=1,
        ),
        helper.make_node("Gather", ["transpose_shape", "batch_index"], ["batch_dim"], name="BatchDimGather", axis=0),
        helper.make_node("Unsqueeze", ["batch_dim", "minus_one"], ["batch_dim_unsqueezed"], name="BatchDimUnsqueeze"),
        helper.make_node(
            "Concat", ["batch_dim_unsqueezed", "minus_one", "hidden"], ["merged_shape"], name="MergedShape", axis=0
        ),
        helper.make_node("Reshape", ["attn_value_transpose", "merged_shape"], ["merged_out"], name="ValueMerge"),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-layout-output-transpose-fused-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            outputs,
            initializer=[numpy_helper.from_array(weights, name="projection_weight"), minus_one, batch_index, hidden],
        ),
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_reference_attention_masked_softmax_model(
    path: Path,
    case: AttentionLayoutCase,
    weights: np.ndarray,
    value_weights: np.ndarray,
) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    score_shape = list(case.expected_output_shape)
    context_shape = [case.lhs_shape[0], case.lhs_shape[1], case.lhs_shape[2], value_weights.shape[-1]]
    divisor = numpy_helper.from_array(np.asarray([11.313708], dtype=np.float32), name="attention_divisor")
    neg_inf = numpy_helper.from_array(np.asarray([-10000.0], dtype=np.float32), name="mask_neg_inf")
    zero = numpy_helper.from_array(np.asarray([0.0], dtype=np.float32), name="mask_zero")
    value = numpy_helper.from_array(value_weights, name="value_tensor")
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node("Reshape", ["projection_output", "shape"], ["reshape_out"], name="ProjectionReshape"),
        helper.make_node(
            "Transpose", ["reshape_out"], ["transpose_out"], name="ProjectionTranspose", perm=list(case.perm)
        ),
        helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_scores"], name="AttentionScoreMatMul"),
        helper.make_node("Div", ["attn_scores", "attention_divisor"], ["scaled_scores"], name="AttentionScaleDiv"),
        helper.make_node(
            "Where", ["mask", "mask_neg_inf", "scaled_scores"], ["masked_scores"], name="AttentionMaskWhere"
        ),
        helper.make_node("Softmax", ["masked_scores"], ["softmax_out"], name="AttentionSoftmax", axis=-1),
        helper.make_node("Where", ["mask", "mask_zero", "softmax_out"], ["masked_probs"], name="AttentionZeroWhere"),
        helper.make_node("MatMul", ["masked_probs", "value_tensor"], ["context_out"], name="AttentionValueMatMul"),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-masked-softmax-reference-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
                helper.make_tensor_value_info("mask", TensorProto.BOOL, [1, 1, 1, case.expected_output_shape[-1]]),
            ],
            [
                helper.make_tensor_value_info("masked_probs", TensorProto.FLOAT, score_shape),
                helper.make_tensor_value_info("context_out", TensorProto.FLOAT, context_shape),
            ],
            initializer=[
                numpy_helper.from_array(weights, name="projection_weight"),
                divisor,
                neg_inf,
                zero,
                value,
            ],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_fused_attention_masked_softmax_model(
    path: Path,
    case: AttentionLayoutCase,
    weights: np.ndarray,
    value_weights: np.ndarray,
) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    score_shape = list(case.expected_output_shape)
    context_shape = [case.lhs_shape[0], case.lhs_shape[1], case.lhs_shape[2], value_weights.shape[-1]]
    divisor = numpy_helper.from_array(np.asarray([11.313708], dtype=np.float32), name="attention_divisor")
    value = numpy_helper.from_array(value_weights, name="value_tensor")
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["lhs", "projection_output", "shape"],
            ["attn_scores", "transpose_shape"],
            name="VulkanProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=list(case.perm),
        ),
        helper.make_node("Div", ["attn_scores", "attention_divisor"], ["scaled_scores"], name="AttentionScaleDiv"),
        helper.make_node(
            "VulkanAttentionMaskedSoftmax",
            ["scaled_scores", "mask"],
            ["masked_probs"],
            name="VulkanAttentionMaskedSoftmax",
            domain="com.microsoft",
        ),
        helper.make_node("MatMul", ["masked_probs", "value_tensor"], ["context_out"], name="AttentionValueMatMul"),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            f"attention-masked-softmax-fused-{case.name}",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
                helper.make_tensor_value_info("mask", TensorProto.BOOL, [1, 1, 1, case.expected_output_shape[-1]]),
            ],
            [
                helper.make_tensor_value_info("masked_probs", TensorProto.FLOAT, score_shape),
                helper.make_tensor_value_info("context_out", TensorProto.FLOAT, context_shape),
            ],
            initializer=[
                numpy_helper.from_array(weights, name="projection_weight"),
                divisor,
                value,
            ],
        ),
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_reference_attention_masked_softmax_handoff_model(
    path: Path,
    qk_weights: np.ndarray,
    value_weights: np.ndarray,
) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    divisor = numpy_helper.from_array(np.asarray([11.313708], dtype=np.float32), name="attention_divisor")
    neg_inf = numpy_helper.from_array(np.asarray([-10000.0], dtype=np.float32), name="mask_neg_inf")
    zero = numpy_helper.from_array(np.asarray([0.0], dtype=np.float32), name="mask_zero")
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["qk_projection"], name="QKProjectionMatMul"
        ),
        helper.make_node("Reshape", ["qk_projection", "shape"], ["qk_reshape"], name="QKProjectionReshape"),
        helper.make_node(
            "Transpose", ["qk_reshape"], ["qk_transpose"], name="QKProjectionTranspose", perm=[0, 2, 3, 1]
        ),
        helper.make_node("MatMul", ["lhs", "qk_transpose"], ["attn_scores"], name="AttentionScoreMatMul"),
        helper.make_node("Div", ["attn_scores", "attention_divisor"], ["scaled_scores"], name="AttentionScaleDiv"),
        helper.make_node(
            "Where", ["mask", "mask_neg_inf", "scaled_scores"], ["masked_scores"], name="AttentionMaskWhere"
        ),
        helper.make_node("Softmax", ["masked_scores"], ["softmax_out"], name="AttentionSoftmax", axis=-1),
        helper.make_node("Where", ["mask", "mask_zero", "softmax_out"], ["masked_probs"], name="AttentionZeroWhere"),
        helper.make_node(
            "MatMul",
            ["value_projection_input", "value_projection_weight"],
            ["value_projection"],
            name="ValueProjectionMatMul",
        ),
        helper.make_node("Reshape", ["value_projection", "shape"], ["value_reshape"], name="ValueProjectionReshape"),
        helper.make_node(
            "Transpose", ["value_reshape"], ["value_transpose"], name="ValueProjectionTranspose", perm=[0, 2, 1, 3]
        ),
        helper.make_node("MatMul", ["masked_probs", "value_transpose"], ["context_out"], name="AttentionValueMatMul"),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "attention-masked-softmax-handoff-reference",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [1, 4, 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, [1, 8, 4, 128]),
                helper.make_tensor_value_info("value_projection_input", TensorProto.FLOAT, [1, 4, 1024]),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
                helper.make_tensor_value_info("mask", TensorProto.BOOL, [1, 1, 1, 4]),
            ],
            [helper.make_tensor_value_info("context_out", TensorProto.FLOAT, [1, 8, 4, 128])],
            initializer=[
                numpy_helper.from_array(qk_weights, name="projection_weight"),
                numpy_helper.from_array(value_weights, name="value_projection_weight"),
                divisor,
                neg_inf,
                zero,
            ],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_fused_attention_masked_softmax_handoff_model(
    path: Path,
    qk_weights: np.ndarray,
    value_weights: np.ndarray,
) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    divisor = numpy_helper.from_array(np.asarray([11.313708], dtype=np.float32), name="attention_divisor")
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["qk_projection"], name="QKProjectionMatMul"
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["lhs", "qk_projection", "shape"],
            ["attn_scores", "qk_transpose_shape"],
            name="QKProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=[0, 2, 3, 1],
        ),
        helper.make_node("Div", ["attn_scores", "attention_divisor"], ["scaled_scores"], name="AttentionScaleDiv"),
        helper.make_node(
            "VulkanAttentionMaskedSoftmax",
            ["scaled_scores", "mask"],
            ["masked_probs"],
            name="VulkanAttentionMaskedSoftmax",
            domain="com.microsoft",
        ),
        helper.make_node(
            "MatMul",
            ["value_projection_input", "value_projection_weight"],
            ["value_projection"],
            name="ValueProjectionMatMul",
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["masked_probs", "value_projection", "shape"],
            ["context_out", "value_transpose_shape"],
            name="ValueProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=[0, 2, 1, 3],
        ),
    ]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "attention-masked-softmax-handoff-fused",
            [
                helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [1, 4, 1024]),
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, [1, 8, 4, 128]),
                helper.make_tensor_value_info("value_projection_input", TensorProto.FLOAT, [1, 4, 1024]),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
                helper.make_tensor_value_info("mask", TensorProto.BOOL, [1, 1, 1, 4]),
            ],
            [helper.make_tensor_value_info("context_out", TensorProto.FLOAT, [1, 8, 4, 128])],
            initializer=[
                numpy_helper.from_array(qk_weights, name="projection_weight"),
                numpy_helper.from_array(value_weights, name="value_projection_weight"),
                divisor,
            ],
        ),
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_vulkan_projection_attention_matmul_matches_reference(tmp_path: Path, case: AttentionLayoutCase) -> None:
    ort = pytest.importorskip("onnxruntime")

    inputs, weights = _deterministic_inputs(case)
    reference_model = tmp_path / f"{case.name}-reference.onnx"
    fused_model = tmp_path / f"{case.name}-fused.onnx"
    _write_reference_model(reference_model, case, weights)
    _write_fused_model(fused_model, case, weights)

    reference_session = ort.InferenceSession(str(reference_model), providers=[CPU_EXECUTION_PROVIDER])
    try:
        fused_session = ort.InferenceSession(
            str(fused_model),
            providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
        )
    except Exception as exc:  # pragma: no cover - depends on the locally installed ORT wheel
        if "VulkanProjectionAttentionMatMul" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanProjectionAttentionMatMul yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    if case.with_shape_consumer:
        assert np.array_equal(actual[1], expected[1])


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
def test_vulkan_projection_attention_matmul_can_skip_materialization_for_add_plus_shape_consumers(
    tmp_path: Path, monkeypatch
) -> None:
    ort = pytest.importorskip("onnxruntime")
    case = CASES[0]
    inputs, weights = _deterministic_inputs(case)
    reference_model = tmp_path / "add-shape-reference.onnx"
    fused_model = tmp_path / "add-shape-fused.onnx"
    profile_path = tmp_path / "attention-add-shape-profile.json"
    phase_log_path = tmp_path / "attention-add-shape-phase.jsonl"
    _write_reference_add_shape_consumer_model(reference_model, case, weights)
    _write_fused_add_shape_consumer_model(fused_model, case, weights)

    monkeypatch.setenv("PARAKEET_VULKAN_ATTENTION_ADJACENT_ADD", "1")
    monkeypatch.setenv("PARAKEET_VULKAN_PHASE_TIMING", str(phase_log_path))

    reference_session = ort.InferenceSession(str(reference_model), providers=[CPU_EXECUTION_PROVIDER])
    options = ort.SessionOptions()
    options.enable_profiling = True
    try:
        fused_session = ort.InferenceSession(
            str(fused_model),
            sess_options=options,
            providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
        )
    except Exception as exc:  # pragma: no cover - depends on the locally installed ORT wheel
        if "VulkanProjectionAttentionMatMul" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanProjectionAttentionMatMul yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)
    profile_path.write_text(Path(fused_session.end_profiling()).read_text())

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    assert np.array_equal(actual[1], expected[1])

    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(profile_path, {"Add"})
    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(
        profile_path, {"VulkanProjectionAttentionMatMul"}
    )

    phase_events = [json.loads(line) for line in phase_log_path.read_text().splitlines() if line.strip()]
    attention_events = [event for event in phase_events if event.get("op") == "VulkanProjectionAttentionMatMul"]
    assert attention_events
    assert all(int(event.get("download_us", 0)) == 0 for event in attention_events)


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
def test_vulkan_projection_attention_matmul_can_keep_add_resident_until_div(tmp_path: Path, monkeypatch) -> None:
    ort = pytest.importorskip("onnxruntime")
    case = CASES[0]
    inputs, weights = _deterministic_inputs(case)
    reference_model = tmp_path / "add-div-shape-reference.onnx"
    fused_model = tmp_path / "add-div-shape-fused.onnx"
    profile_path = tmp_path / "attention-add-div-shape-profile.json"
    phase_log_path = tmp_path / "attention-add-div-shape-phase.jsonl"
    _write_reference_add_div_shape_consumer_model(reference_model, case, weights)
    _write_fused_add_div_shape_consumer_model(fused_model, case, weights)

    monkeypatch.setenv("PARAKEET_VULKAN_ATTENTION_ADJACENT_ADD_DIV", "1")
    monkeypatch.setenv("PARAKEET_VULKAN_PHASE_TIMING", str(phase_log_path))

    reference_session = ort.InferenceSession(str(reference_model), providers=[CPU_EXECUTION_PROVIDER])
    options = ort.SessionOptions()
    options.enable_profiling = True
    try:
        fused_session = ort.InferenceSession(
            str(fused_model),
            sess_options=options,
            providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
        )
    except Exception as exc:  # pragma: no cover - depends on the locally installed ORT wheel
        if "VulkanProjectionAttentionMatMul" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanProjectionAttentionMatMul yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)
    profile_path.write_text(Path(fused_session.end_profiling()).read_text())

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    assert np.array_equal(actual[1], expected[1])

    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(profile_path, {"MatMul"})
    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(profile_path, {"Add"})
    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(profile_path, {"Div"})
    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(
        profile_path, {"VulkanProjectionAttentionMatMul"}
    )

    phase_events = [json.loads(line) for line in phase_log_path.read_text().splitlines() if line.strip()]
    generic_matmul_events = [event for event in phase_events if event.get("op") == "MatMul"]
    attention_events = [event for event in phase_events if event.get("op") == "VulkanProjectionAttentionMatMul"]
    add_events = [event for event in phase_events if event.get("op") == "Add"]
    assert not generic_matmul_events
    assert attention_events
    assert add_events
    assert all(int(event.get("download_us", 0)) == 0 for event in attention_events)


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
def test_vulkan_projection_attention_matmul_can_absorb_value_output_transpose(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    case = CASES[1]
    inputs, weights = _deterministic_inputs(case)
    reference_model = tmp_path / "value-output-transpose-reference.onnx"
    fused_model = tmp_path / "value-output-transpose-fused.onnx"
    profile_path = tmp_path / "value-output-transpose-profile.json"
    _write_reference_attention_output_transpose_model(reference_model, case, weights)
    _write_fused_attention_output_transpose_model(fused_model, case, weights)

    reference_session = ort.InferenceSession(str(reference_model), providers=[CPU_EXECUTION_PROVIDER])
    options = ort.SessionOptions()
    options.enable_profiling = True
    try:
        fused_session = ort.InferenceSession(
            str(fused_model),
            sess_options=options,
            providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
        )
    except Exception as exc:  # pragma: no cover - depends on the locally installed ORT wheel
        if "VulkanProjectionAttentionMatMul" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanProjectionAttentionMatMul yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)
    profile_path.write_text(Path(fused_session.end_profiling()).read_text())

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    assert np.array_equal(actual[1], expected[1])

    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(
        profile_path, {"VulkanProjectionAttentionMatMul"}
    )
    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(profile_path, {"MatMul"})


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
def test_vulkan_attention_masked_softmax_matches_reference(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    case = CASES[0]
    inputs, weights = _deterministic_inputs(case)
    rng = np.random.default_rng(20260606)
    value_weights = rng.normal(loc=0.0, scale=0.2, size=(1, 8, 4, 128)).astype(np.float32)
    inputs = {
        **inputs,
        "mask": np.asarray([[[[False, True, False, True]]]], dtype=bool),
    }
    reference_model = tmp_path / "attention-masked-softmax-reference.onnx"
    fused_model = tmp_path / "attention-masked-softmax-fused.onnx"
    profile_path = tmp_path / "attention-masked-softmax-profile.json"
    _write_reference_attention_masked_softmax_model(reference_model, case, weights, value_weights)
    _write_fused_attention_masked_softmax_model(fused_model, case, weights, value_weights)

    reference_session = ort.InferenceSession(str(reference_model), providers=[CPU_EXECUTION_PROVIDER])
    options = ort.SessionOptions()
    options.enable_profiling = True
    try:
        fused_session = ort.InferenceSession(
            str(fused_model),
            sess_options=options,
            providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
        )
    except Exception as exc:  # pragma: no cover - depends on the locally installed ORT wheel
        if "VulkanAttentionMaskedSoftmax" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanAttentionMaskedSoftmax yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)
    profile_path.write_text(Path(fused_session.end_profiling()).read_text())

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-5, atol=1e-5)

    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(profile_path, {"VulkanAttentionMaskedSoftmax"})


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
def test_vulkan_attention_masked_softmax_can_hand_off_resident_output_to_next_attention_matmul(
    tmp_path: Path, monkeypatch
) -> None:
    ort = pytest.importorskip("onnxruntime")
    qk_case = CASES[0]
    qk_inputs, qk_weights = _deterministic_inputs(qk_case)
    rng = np.random.default_rng(20260607)
    value_projection_input = rng.normal(loc=0.0, scale=0.2, size=(1, 4, 1024)).astype(np.float32)
    value_weights = rng.normal(loc=0.0, scale=0.2, size=(1024, 1024)).astype(np.float32)
    inputs = {
        **qk_inputs,
        "value_projection_input": value_projection_input,
        "mask": np.asarray([[[[False, True, False, True]]]], dtype=bool),
    }
    reference_model = tmp_path / "attention-masked-softmax-handoff-reference.onnx"
    fused_model = tmp_path / "attention-masked-softmax-handoff-fused.onnx"
    profile_path = tmp_path / "attention-masked-softmax-handoff-profile.json"
    phase_log_path = tmp_path / "attention-masked-softmax-handoff-phase.jsonl"
    _write_reference_attention_masked_softmax_handoff_model(reference_model, qk_weights, value_weights)
    _write_fused_attention_masked_softmax_handoff_model(fused_model, qk_weights, value_weights)

    monkeypatch.setenv("PARAKEET_VULKAN_PHASE_TIMING", str(phase_log_path))

    reference_session = ort.InferenceSession(str(reference_model), providers=[CPU_EXECUTION_PROVIDER])
    options = ort.SessionOptions()
    options.enable_profiling = True
    try:
        fused_session = ort.InferenceSession(
            str(fused_model),
            sess_options=options,
            providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
        )
    except Exception as exc:  # pragma: no cover - depends on the locally installed ORT wheel
        if "VulkanAttentionMaskedSoftmax" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanAttentionMaskedSoftmax yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)
    profile_path.write_text(Path(fused_session.end_profiling()).read_text())

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)

    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(
        profile_path, {"VulkanAttentionMaskedSoftmax", "VulkanProjectionAttentionMatMul"}
    )

    phase_events = [json.loads(line) for line in phase_log_path.read_text().splitlines() if line.strip()]
    masked_softmax_events = [event for event in phase_events if event.get("op") == "VulkanAttentionMaskedSoftmax"]
    attention_events = [event for event in phase_events if event.get("op") == "VulkanProjectionAttentionMatMul"]
    assert len(masked_softmax_events) == 1
    assert len(attention_events) == 2
    assert int(masked_softmax_events[0].get("download_us", -1)) == 0
    assert int(attention_events[-1].get("lhs_upload_us", -1)) == 0
