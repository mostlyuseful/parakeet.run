"""Create CPU-loadable reference model dirs by expanding custom Vulkan rewrite ops back to standard ONNX."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.vulkan_attention_block_island import VULKAN_ENCODER_ATTENTION_BLOCK_INPUT_COUNT
from parakeet_run.vulkan_layer_island import VULKAN_ENCODER_LAYER_BLOCK_INPUT_COUNT

try:
    import onnx
except ImportError:  # pragma: no cover
    onnx = None  # type: ignore[assignment]


def _symlink_hardlink_or_copy(src: str, dst: str) -> None:
    resolved_src = str(Path(src).resolve())
    try:
        os.symlink(resolved_src, dst)
        return
    except OSError:
        pass
    try:
        os.link(resolved_src, dst)
    except OSError:
        shutil.copy2(resolved_src, dst)


def _resolve_encoder_model(path: Path) -> Path:
    return path / "encoder-model.onnx" if path.is_dir() else path


def _node_key(node: Any) -> str:
    return node.name or (node.output[0] if node.output else node.op_type)


def _custom_node_attr_or_default(node: Any, name: str, default: float | int) -> Any:
    if onnx is None:
        return default
    for attr in node.attribute:
        if attr.name == name:
            return onnx.helper.get_attribute_value(attr)
    return default


def _make_constant_node(name: str, output: str, value: np.ndarray) -> Any:
    if onnx is None:
        raise RuntimeError("onnx is required to create ONNX Constant nodes")
    return onnx.helper.make_node(
        "Constant",
        [],
        [output],
        name=name,
        value=onnx.numpy_helper.from_array(value),
    )


def _is_expandable_custom_node(node: Any) -> bool:
    return node.domain == "com.microsoft" and (
        node.op_type.startswith("VulkanProjection")
        or node.op_type
        in {
            "VulkanResidualAddLayerNorm",
            "VulkanAttentionMaskedSoftmax",
            "VulkanEncoderAttentionBlock",
            "VulkanEncoderLayerBlock",
        }
    )


def _expand_fused_ffn_block(
    *,
    node_name: str,
    input_name: str,
    norm_weight: str,
    norm_bias: str,
    linear1_weight: str,
    linear2_weight: str,
    residual_output: str,
) -> list[Any]:
    normed = f"{node_name}__norm"
    linear1_matmul = f"{node_name}__linear1_matmul"
    silu_output = f"{node_name}__silu"
    linear2_output = f"{node_name}__linear2"
    return [
        onnx.helper.make_node(
            "LayerNormalization",
            [input_name, norm_weight, norm_bias],
            [normed],
            name=f"{node_name}__LayerNormalization",
            axis=-1,
            epsilon=1e-5,
        ),
        onnx.helper.make_node(
            "VulkanProjectionFusedSiluKeepMatMul",
            [normed, linear1_weight],
            [linear1_matmul, silu_output],
            name=f"{node_name}__VulkanProjectionFusedSiluKeepMatMul",
            domain="com.microsoft",
        ),
        onnx.helper.make_node(
            "MatMul",
            [silu_output, linear2_weight],
            [linear2_output],
            name=f"{node_name}__Linear2MatMul",
        ),
        onnx.helper.make_node(
            "Add",
            [input_name, linear2_output],
            [residual_output],
            name=f"{node_name}__ResidualAdd",
        ),
    ]


def _required_conv_padding(depthwise_conv_weight: str, *, initializer_shapes: dict[str, tuple[int, ...]]) -> list[int]:
    weight_shape = initializer_shapes.get(depthwise_conv_weight)
    if weight_shape is None or len(weight_shape) < 3:
        raise RuntimeError(f"missing audited depthwise conv initializer for {depthwise_conv_weight}")
    kernel_size = int(weight_shape[-1])
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise RuntimeError(f"unsupported audited depthwise conv kernel size: {kernel_size}")
    pad = kernel_size // 2
    return [pad, pad]


def _expand_conv_module_block(
    *,
    node_name: str,
    input_name: str,
    residual_add_input_name: str,
    conv_mask: str,
    pointwise_conv1_weight: str,
    depthwise_conv_weight: str,
    depthwise_conv_bias: str,
    pointwise_conv2_weight: str,
    depthwise_conv_pads: list[int],
    residual_output: str,
) -> list[Any]:
    transpose_in = f"{node_name}__transpose_in"
    pointwise_conv1 = f"{node_name}__pointwise_conv1"
    split_a = f"{node_name}__split_a"
    split_b = f"{node_name}__split_b"
    sigmoid_a = f"{node_name}__sigmoid_a"
    glu_output = f"{node_name}__glu"
    conv_mask_axes = f"{node_name}__conv_mask_axes"
    conv_mask_unsqueezed = f"{node_name}__conv_mask_unsqueezed"
    conv_mask_zero = f"{node_name}__conv_mask_zero"
    masked_glu = f"{node_name}__masked_glu"
    depthwise_conv = f"{node_name}__depthwise_conv"
    sigmoid_b = f"{node_name}__sigmoid_b"
    activated = f"{node_name}__activated"
    pointwise_conv2 = f"{node_name}__pointwise_conv2"
    transpose_out = f"{node_name}__transpose_out"
    return [
        onnx.helper.make_node(
            "Transpose", [input_name], [transpose_in], name=f"{node_name}__TransposeIn", perm=[0, 2, 1]
        ),
        onnx.helper.make_node(
            "Conv",
            [transpose_in, pointwise_conv1_weight],
            [pointwise_conv1],
            name=f"{node_name}__PointwiseConv1",
        ),
        onnx.helper.make_node(
            "Split",
            [pointwise_conv1],
            [split_a, split_b],
            name=f"{node_name}__Split",
            axis=1,
        ),
        onnx.helper.make_node("Sigmoid", [split_b], [sigmoid_a], name=f"{node_name}__SigmoidA"),
        onnx.helper.make_node("Mul", [split_a, sigmoid_a], [glu_output], name=f"{node_name}__GluMul"),
        _make_constant_node(f"{node_name}__ConvMaskAxes", conv_mask_axes, np.asarray([1], dtype=np.int64)),
        _make_constant_node(f"{node_name}__ConvMaskZero", conv_mask_zero, np.asarray(0.0, dtype=np.float32)),
        onnx.helper.make_node(
            "Unsqueeze",
            [conv_mask, conv_mask_axes],
            [conv_mask_unsqueezed],
            name=f"{node_name}__ConvMaskUnsqueeze",
        ),
        onnx.helper.make_node(
            "Where",
            [conv_mask_unsqueezed, conv_mask_zero, glu_output],
            [masked_glu],
            name=f"{node_name}__ConvMaskWhere",
        ),
        onnx.helper.make_node(
            "Conv",
            [masked_glu, depthwise_conv_weight, depthwise_conv_bias],
            [depthwise_conv],
            name=f"{node_name}__DepthwiseConv",
            group=1024,
            pads=depthwise_conv_pads,
        ),
        onnx.helper.make_node("Sigmoid", [depthwise_conv], [sigmoid_b], name=f"{node_name}__SigmoidB"),
        onnx.helper.make_node("Mul", [depthwise_conv, sigmoid_b], [activated], name=f"{node_name}__ActivationMul"),
        onnx.helper.make_node(
            "Conv",
            [activated, pointwise_conv2_weight],
            [pointwise_conv2],
            name=f"{node_name}__PointwiseConv2",
        ),
        onnx.helper.make_node(
            "Transpose", [pointwise_conv2], [transpose_out], name=f"{node_name}__TransposeOut", perm=[0, 2, 1]
        ),
        onnx.helper.make_node(
            "Add",
            [residual_add_input_name, transpose_out],
            [residual_output],
            name=f"{node_name}__ResidualAdd",
        ),
    ]


def _expand_custom_node(node: Any, *, initializer_shapes: dict[str, tuple[int, ...]]) -> list[Any]:
    if onnx is None:
        raise RuntimeError("onnx is required to expand Vulkan rewrite custom ops")

    node_name = _node_key(node)
    if node.op_type == "VulkanProjectionFusedAdd":
        matmul_output = f"{node_name}__matmul"
        return [
            onnx.helper.make_node(
                "MatMul", [node.input[0], node.input[1]], [matmul_output], name=f"{node_name}__MatMul"
            ),
            onnx.helper.make_node("Add", [matmul_output, node.input[2]], list(node.output), name=f"{node_name}__Add"),
        ]
    if node.op_type == "VulkanProjectionFusedMul":
        matmul_output = f"{node_name}__matmul"
        return [
            onnx.helper.make_node(
                "MatMul", [node.input[0], node.input[1]], [matmul_output], name=f"{node_name}__MatMul"
            ),
            onnx.helper.make_node("Mul", [matmul_output, node.input[2]], list(node.output), name=f"{node_name}__Mul"),
        ]
    if node.op_type == "VulkanProjectionFusedSiluKeepMatMul":
        matmul_output = node.output[0]
        sigmoid_output = f"{node_name}__sigmoid"
        return [
            onnx.helper.make_node(
                "MatMul", [node.input[0], node.input[1]], [matmul_output], name=f"{node_name}__MatMul"
            ),
            onnx.helper.make_node("Sigmoid", [matmul_output], [sigmoid_output], name=f"{node_name}__Sigmoid"),
            onnx.helper.make_node("Mul", [matmul_output, sigmoid_output], [node.output[1]], name=f"{node_name}__Mul"),
        ]
    if node.op_type == "VulkanResidualAddLayerNorm":
        return [
            onnx.helper.make_node(
                "LayerNormalization",
                [node.input[0], node.input[1], node.input[2]],
                [node.output[0]],
                name=f"{node_name}__LayerNormalization",
                axis=_custom_node_attr_or_default(node, "axis", -1),
                epsilon=_custom_node_attr_or_default(node, "epsilon", 1e-5),
            )
        ]
    if node.op_type == "VulkanProjectionAttentionMatMul":
        perm = None
        output_transpose = int(_custom_node_attr_or_default(node, "output_transpose", 0))
        for attr in node.attribute:
            if attr.name == "perm":
                perm = list(attr.ints)
                break
        if perm is None:
            raise RuntimeError(f"{node_name} is missing perm attribute")
        reshape_output = f"{node_name}__reshape"
        transpose_output = f"{node_name}__transpose"
        matmul_output = f"{node_name}__matmul"
        expanded = [
            onnx.helper.make_node(
                "Reshape", [node.input[1], node.input[2]], [reshape_output], name=f"{node_name}__Reshape"
            ),
            onnx.helper.make_node(
                "Transpose",
                [reshape_output],
                [transpose_output],
                name=f"{node_name}__Transpose",
                perm=perm,
            ),
            onnx.helper.make_node(
                "MatMul", [node.input[0], transpose_output], [matmul_output], name=f"{node_name}__MatMul"
            ),
        ]
        if output_transpose:
            expanded.append(
                onnx.helper.make_node(
                    "Transpose",
                    [matmul_output],
                    [node.output[0]],
                    name=f"{node_name}__OutputTranspose",
                    perm=[0, 2, 1, 3],
                )
            )
        else:
            expanded.append(
                onnx.helper.make_node(
                    "Identity", [matmul_output], [node.output[0]], name=f"{node_name}__OutputIdentity"
                )
            )
        expanded.append(
            onnx.helper.make_node("Shape", [transpose_output], [node.output[1]], name=f"{node_name}__Shape")
        )
        return expanded
    if node.op_type == "VulkanAttentionMaskedSoftmax":
        masked_scores = f"{node_name}__masked"
        softmax_output = f"{node_name}__softmax"
        neg_inf_name = f"{node_name}__neg10000"
        zero_name = f"{node_name}__zero"
        return [
            _make_constant_node(
                name=f"{node_name}__ConstantNeg10000",
                output=neg_inf_name,
                value=np.asarray(-10000.0, dtype=np.float32),
            ),
            onnx.helper.make_node(
                "Where",
                [node.input[1], neg_inf_name, node.input[0]],
                [masked_scores],
                name=f"{node_name}__WhereNeg10000",
            ),
            onnx.helper.make_node(
                "Softmax",
                [masked_scores],
                [softmax_output],
                name=f"{node_name}__Softmax",
                axis=-1,
            ),
            _make_constant_node(
                name=f"{node_name}__ConstantZero",
                output=zero_name,
                value=np.asarray(0.0, dtype=np.float32),
            ),
            onnx.helper.make_node(
                "Where",
                [node.input[1], zero_name, softmax_output],
                list(node.output),
                name=f"{node_name}__WhereZero",
            ),
        ]
    if node.op_type == "VulkanEncoderAttentionBlock":
        if len(node.input) != VULKAN_ENCODER_ATTENTION_BLOCK_INPUT_COUNT:
            raise RuntimeError(
                f"{node_name} expected {VULKAN_ENCODER_ATTENTION_BLOCK_INPUT_COUNT} inputs, got {len(node.input)}"
            )

        (
            x,
            pos_enc,
            attn_mask,
            norm_self_att_weight,
            norm_self_att_bias,
            linear_q_weight,
            linear_k_weight,
            linear_v_weight,
            linear_pos_weight,
            pos_bias_u,
            pos_bias_v,
            out_proj_weight,
            norm_conv_weight,
            norm_conv_bias,
        ) = node.input

        hidden_size = int(_custom_node_attr_or_default(node, "hidden_size", 1024))
        num_heads = int(_custom_node_attr_or_default(node, "num_heads", 8))
        head_size = int(_custom_node_attr_or_default(node, "head_size", 128))
        score_scale = float(_custom_node_attr_or_default(node, "score_scale", 11.313708))

        normed = f"{node_name}__norm_self_att"
        x_shape = f"{node_name}__x_shape"
        x_dim0 = f"{node_name}__x_dim0"
        x_dim1 = f"{node_name}__x_dim1"
        pos_shape = f"{node_name}__pos_shape"
        pos_dim0 = f"{node_name}__pos_dim0"
        pos_dim1 = f"{node_name}__pos_dim1"
        qkv_shape = f"{node_name}__qkv_shape"
        pos_proj_shape = f"{node_name}__pos_proj_shape"
        merged_shape = f"{node_name}__merged_shape"
        q_mm = f"{node_name}__q_mm"
        k_mm = f"{node_name}__k_mm"
        v_mm = f"{node_name}__v_mm"
        pos_mm = f"{node_name}__pos_mm"
        q_reshape = f"{node_name}__q_reshape"
        q_with_u = f"{node_name}__q_with_u"
        q_with_v = f"{node_name}__q_with_v"
        q_u_transpose = f"{node_name}__q_u_transpose"
        q_v_transpose = f"{node_name}__q_v_transpose"
        qk_scores = f"{node_name}__qk_scores"
        pos_scores = f"{node_name}__pos_scores"
        pos_scores_shape = f"{node_name}__pos_scores_shape"
        pos_scores_dim0 = f"{node_name}__pos_scores_dim0"
        pos_scores_dim1 = f"{node_name}__pos_scores_dim1"
        pos_scores_dim2 = f"{node_name}__pos_scores_dim2"
        pos_scores_dim3 = f"{node_name}__pos_scores_dim3"
        pos_shift_pads_template = f"{node_name}__pos_shift_pads_template"
        pos_shift_pads_zeros = f"{node_name}__pos_shift_pads_zeros"
        pos_shift_pads_prefix = f"{node_name}__pos_shift_pads_prefix"
        pos_shift_pads_concat = f"{node_name}__pos_shift_pads_concat"
        pos_shift_pads_reshape = f"{node_name}__pos_shift_pads_reshape"
        pos_shift_pads_slice = f"{node_name}__pos_shift_pads_slice"
        pos_shift_pads_transpose = f"{node_name}__pos_shift_pads_transpose"
        pos_shift_pads = f"{node_name}__pos_shift_pads"
        pos_scores_padded = f"{node_name}__pos_scores_padded"
        pos_shift_reshape_shape = f"{node_name}__pos_shift_reshape_shape"
        pos_shift_reshaped = f"{node_name}__pos_shift_reshaped"
        pos_shift_sliced = f"{node_name}__pos_shift_sliced"
        pos_shift_restored_shape = f"{node_name}__pos_shift_restored_shape"
        pos_shift_restored = f"{node_name}__pos_shift_restored"
        qk_shape = f"{node_name}__qk_shape"
        qk_lastdim_sliced = f"{node_name}__qk_lastdim_sliced"
        qk_lastdim_squeezed = f"{node_name}__qk_lastdim_squeezed"
        scores = f"{node_name}__scores"
        score_scale_const = f"{node_name}__score_scale_const"
        scaled_scores = f"{node_name}__scaled_scores"
        attn_mask_axes = f"{node_name}__attn_mask_axes"
        attn_mask_unsqueezed = f"{node_name}__attn_mask_unsqueezed"
        masked_probs = f"{node_name}__masked_probs"
        attn_value = f"{node_name}__attn_value"
        attn_value_transpose = f"{node_name}__attn_value_transpose"
        merged = f"{node_name}__merged"
        out_proj = f"{node_name}__out_proj"
        residual = f"{node_name}__residual"

        zero_i64 = f"{node_name}__zero_i64"
        one_i64 = f"{node_name}__one_i64"
        two_i64 = f"{node_name}__two_i64"
        three_i64 = f"{node_name}__three_i64"
        neg_one_i64 = f"{node_name}__neg_one_i64"
        max_i64 = f"{node_name}__max_i64"
        min_i64 = f"{node_name}__min_i64"
        neg_one_step = f"{node_name}__neg_one_step"
        head_count_const = f"{node_name}__head_count_const"
        head_size_const = f"{node_name}__head_size_const"
        hidden_size_const = f"{node_name}__hidden_size_const"

        return [
            onnx.helper.make_node(
                "LayerNormalization",
                [x, norm_self_att_weight, norm_self_att_bias],
                [normed],
                name=f"{node_name}__NormSelfAtt",
                axis=-1,
                epsilon=1e-5,
            ),
            onnx.helper.make_node("Shape", [normed], [x_shape], name=f"{node_name}__XShape"),
            _make_constant_node(f"{node_name}__ConstZero", zero_i64, np.asarray([0], dtype=np.int64)),
            _make_constant_node(f"{node_name}__ConstOne", one_i64, np.asarray([1], dtype=np.int64)),
            _make_constant_node(f"{node_name}__ConstTwo", two_i64, np.asarray([2], dtype=np.int64)),
            _make_constant_node(f"{node_name}__ConstThree", three_i64, np.asarray([3], dtype=np.int64)),
            _make_constant_node(f"{node_name}__ConstNegOne", neg_one_i64, np.asarray([-1], dtype=np.int64)),
            _make_constant_node(
                f"{node_name}__ConstMaxI64", max_i64, np.asarray([np.iinfo(np.int64).max], dtype=np.int64)
            ),
            _make_constant_node(
                f"{node_name}__ConstMinI64PlusOne",
                min_i64,
                np.asarray([np.iinfo(np.int64).min + 1], dtype=np.int64),
            ),
            _make_constant_node(f"{node_name}__ConstNegOneStep", neg_one_step, np.asarray([-1], dtype=np.int64)),
            _make_constant_node(
                f"{node_name}__ConstHeadCount", head_count_const, np.asarray([num_heads], dtype=np.int64)
            ),
            _make_constant_node(
                f"{node_name}__ConstHeadSize", head_size_const, np.asarray([head_size], dtype=np.int64)
            ),
            _make_constant_node(
                f"{node_name}__ConstHiddenSize", hidden_size_const, np.asarray([hidden_size], dtype=np.int64)
            ),
            onnx.helper.make_node("Gather", [x_shape, zero_i64], [x_dim0], name=f"{node_name}__XDim0", axis=0),
            onnx.helper.make_node("Gather", [x_shape, one_i64], [x_dim1], name=f"{node_name}__XDim1", axis=0),
            onnx.helper.make_node("Shape", [pos_enc], [pos_shape], name=f"{node_name}__PosShape"),
            onnx.helper.make_node("Gather", [pos_shape, zero_i64], [pos_dim0], name=f"{node_name}__PosDim0", axis=0),
            onnx.helper.make_node("Gather", [pos_shape, one_i64], [pos_dim1], name=f"{node_name}__PosDim1", axis=0),
            onnx.helper.make_node(
                "Concat",
                [x_dim0, x_dim1, head_count_const, head_size_const],
                [qkv_shape],
                name=f"{node_name}__QkvShape",
                axis=0,
            ),
            onnx.helper.make_node(
                "Concat",
                [pos_dim0, pos_dim1, head_count_const, head_size_const],
                [pos_proj_shape],
                name=f"{node_name}__PosProjShape",
                axis=0,
            ),
            onnx.helper.make_node(
                "Concat", [x_dim0, x_dim1, hidden_size_const], [merged_shape], name=f"{node_name}__MergedShape", axis=0
            ),
            onnx.helper.make_node("MatMul", [normed, linear_q_weight], [q_mm], name=f"{node_name}__QMatMul"),
            onnx.helper.make_node("MatMul", [normed, linear_k_weight], [k_mm], name=f"{node_name}__KMatMul"),
            onnx.helper.make_node("MatMul", [normed, linear_v_weight], [v_mm], name=f"{node_name}__VMatMul"),
            onnx.helper.make_node("MatMul", [pos_enc, linear_pos_weight], [pos_mm], name=f"{node_name}__PosMatMul"),
            onnx.helper.make_node("Reshape", [q_mm, qkv_shape], [q_reshape], name=f"{node_name}__QReshape"),
            onnx.helper.make_node("Add", [q_reshape, pos_bias_u], [q_with_u], name=f"{node_name}__QBiasU"),
            onnx.helper.make_node("Add", [q_reshape, pos_bias_v], [q_with_v], name=f"{node_name}__QBiasV"),
            onnx.helper.make_node(
                "Transpose", [q_with_u], [q_u_transpose], name=f"{node_name}__QTransposeU", perm=[0, 2, 1, 3]
            ),
            onnx.helper.make_node(
                "Transpose", [q_with_v], [q_v_transpose], name=f"{node_name}__QTransposeV", perm=[0, 2, 1, 3]
            ),
            onnx.helper.make_node(
                "VulkanProjectionAttentionMatMul",
                [q_u_transpose, k_mm, qkv_shape],
                [qk_scores, f"{node_name}__qk_shape_side"],
                name=f"{node_name}__QKAttention",
                domain="com.microsoft",
                perm=[0, 2, 3, 1],
            ),
            onnx.helper.make_node(
                "VulkanProjectionAttentionMatMul",
                [q_v_transpose, pos_mm, pos_proj_shape],
                [pos_scores, f"{node_name}__pos_shape_side"],
                name=f"{node_name}__PosAttention",
                domain="com.microsoft",
                perm=[0, 2, 3, 1],
            ),
            onnx.helper.make_node("Shape", [pos_scores], [pos_scores_shape], name=f"{node_name}__PosScoresShape"),
            onnx.helper.make_node(
                "Gather", [pos_scores_shape, zero_i64], [pos_scores_dim0], name=f"{node_name}__PosScoresDim0", axis=0
            ),
            onnx.helper.make_node(
                "Gather", [pos_scores_shape, one_i64], [pos_scores_dim1], name=f"{node_name}__PosScoresDim1", axis=0
            ),
            onnx.helper.make_node(
                "Gather", [pos_scores_shape, two_i64], [pos_scores_dim2], name=f"{node_name}__PosScoresDim2", axis=0
            ),
            onnx.helper.make_node(
                "Gather", [pos_scores_shape, three_i64], [pos_scores_dim3], name=f"{node_name}__PosScoresDim3", axis=0
            ),
            _make_constant_node(
                f"{node_name}__PosShiftPadsTemplate", pos_shift_pads_template, np.asarray([6], dtype=np.int64)
            ),
            onnx.helper.make_node(
                "ConstantOfShape",
                [pos_shift_pads_template],
                [pos_shift_pads_zeros],
                name=f"{node_name}__PosShiftPadsZeros",
                value=onnx.numpy_helper.from_array(np.asarray([0], dtype=np.int64)),
            ),
            _make_constant_node(
                f"{node_name}__PosShiftPadsPrefix", pos_shift_pads_prefix, np.asarray([1, 0], dtype=np.int64)
            ),
            onnx.helper.make_node(
                "Concat",
                [pos_shift_pads_prefix, pos_shift_pads_zeros],
                [pos_shift_pads_concat],
                name=f"{node_name}__PosShiftPadsConcat",
                axis=0,
            ),
            _make_constant_node(
                f"{node_name}__PosShiftPadsReshapeShape", pos_shift_pads_reshape, np.asarray([-1, 2], dtype=np.int64)
            ),
            onnx.helper.make_node(
                "Reshape",
                [pos_shift_pads_concat, pos_shift_pads_reshape],
                [pos_shift_pads_reshape + "__out"],
                name=f"{node_name}__PosShiftPadsReshape",
            ),
            onnx.helper.make_node(
                "Slice",
                [pos_shift_pads_reshape + "__out", neg_one_i64, min_i64, zero_i64, neg_one_step],
                [pos_shift_pads_slice],
                name=f"{node_name}__PosShiftPadsReverseRows",
            ),
            onnx.helper.make_node(
                "Transpose",
                [pos_shift_pads_slice],
                [pos_shift_pads_transpose],
                name=f"{node_name}__PosShiftPadsTranspose",
                perm=[1, 0],
            ),
            onnx.helper.make_node(
                "Reshape",
                [pos_shift_pads_transpose, neg_one_i64],
                [pos_shift_pads],
                name=f"{node_name}__PosShiftPadsFlatten",
            ),
            onnx.helper.make_node(
                "Pad",
                [pos_scores, pos_shift_pads, ""],
                [pos_scores_padded],
                name=f"{node_name}__PosShiftPad",
            ),
            onnx.helper.make_node(
                "Concat",
                [pos_scores_dim0, pos_scores_dim1, neg_one_i64, pos_scores_dim2],
                [pos_shift_reshape_shape],
                name=f"{node_name}__PosShiftReshapeShape",
                axis=0,
            ),
            onnx.helper.make_node(
                "Reshape",
                [pos_scores_padded, pos_shift_reshape_shape],
                [pos_shift_reshaped],
                name=f"{node_name}__PosShiftReshape",
            ),
            onnx.helper.make_node(
                "Slice",
                [pos_shift_reshaped, one_i64, max_i64, two_i64, one_i64],
                [pos_shift_sliced],
                name=f"{node_name}__PosShiftSlice",
            ),
            onnx.helper.make_node(
                "Concat",
                [pos_scores_dim0, pos_scores_dim1, pos_scores_dim2, pos_scores_dim3],
                [pos_shift_restored_shape],
                name=f"{node_name}__PosShiftRestoreShape",
                axis=0,
            ),
            onnx.helper.make_node(
                "Reshape",
                [pos_shift_sliced, pos_shift_restored_shape],
                [pos_shift_restored],
                name=f"{node_name}__PosShiftRestore",
            ),
            onnx.helper.make_node("Shape", [qk_scores], [qk_shape], name=f"{node_name}__QKShape"),
            onnx.helper.make_node(
                "Gather", [qk_shape, neg_one_i64], [qk_lastdim_squeezed], name=f"{node_name}__QKLastDim", axis=0
            ),
            onnx.helper.make_node(
                "Slice",
                [pos_shift_restored, zero_i64, qk_lastdim_squeezed, three_i64],
                [qk_lastdim_sliced],
                name=f"{node_name}__PosShiftCrop",
            ),
            onnx.helper.make_node("Add", [qk_scores, qk_lastdim_sliced], [scores], name=f"{node_name}__ScoreAdd"),
            _make_constant_node(
                f"{node_name}__ScoreScale", score_scale_const, np.asarray(score_scale, dtype=np.float32)
            ),
            onnx.helper.make_node("Div", [scores, score_scale_const], [scaled_scores], name=f"{node_name}__ScoreDiv"),
            _make_constant_node(f"{node_name}__AttnMaskAxes", attn_mask_axes, np.asarray([1], dtype=np.int64)),
            onnx.helper.make_node(
                "Unsqueeze", [attn_mask, attn_mask_axes], [attn_mask_unsqueezed], name=f"{node_name}__MaskUnsqueeze"
            ),
            onnx.helper.make_node(
                "VulkanAttentionMaskedSoftmax",
                [scaled_scores, attn_mask_unsqueezed],
                [masked_probs],
                name=f"{node_name}__MaskedSoftmax",
                domain="com.microsoft",
            ),
            onnx.helper.make_node(
                "VulkanProjectionAttentionMatMul",
                [masked_probs, v_mm, qkv_shape],
                [attn_value, f"{node_name}__value_shape_side"],
                name=f"{node_name}__ValueAttention",
                domain="com.microsoft",
                perm=[0, 2, 1, 3],
            ),
            onnx.helper.make_node(
                "Transpose",
                [attn_value],
                [attn_value_transpose],
                name=f"{node_name}__ValueTranspose",
                perm=[0, 2, 1, 3],
            ),
            onnx.helper.make_node(
                "Reshape", [attn_value_transpose, merged_shape], [merged], name=f"{node_name}__ValueMerge"
            ),
            onnx.helper.make_node("MatMul", [merged, out_proj_weight], [out_proj], name=f"{node_name}__OutProj"),
            onnx.helper.make_node("Add", [out_proj, x], [residual], name=f"{node_name}__ResidualAdd"),
            onnx.helper.make_node(
                "LayerNormalization",
                [residual, norm_conv_weight, norm_conv_bias],
                list(node.output),
                name=f"{node_name}__NormConv",
                axis=-1,
                epsilon=1e-5,
            ),
        ]
    if node.op_type == "VulkanEncoderLayerBlock":
        if len(node.input) != VULKAN_ENCODER_LAYER_BLOCK_INPUT_COUNT:
            raise RuntimeError(
                f"{node_name} expected {VULKAN_ENCODER_LAYER_BLOCK_INPUT_COUNT} inputs, got {len(node.input)}"
            )
        (
            x,
            pos_enc,
            attn_mask,
            conv_mask,
            norm_ff1_weight,
            norm_ff1_bias,
            ff1_linear1_weight,
            ff1_linear2_weight,
            norm_self_att_weight,
            norm_self_att_bias,
            linear_q_weight,
            linear_k_weight,
            linear_v_weight,
            linear_pos_weight,
            pos_bias_u,
            pos_bias_v,
            out_proj_weight,
            norm_conv_weight,
            norm_conv_bias,
            conv_pw1_weight,
            conv_dw_weight,
            conv_dw_bias,
            conv_pw2_weight,
            norm_ff2_weight,
            norm_ff2_bias,
            ff2_linear1_weight,
            ff2_linear2_weight,
            norm_out_weight,
            norm_out_bias,
        ) = node.input

        ff1_residual = f"{node_name}__ff1_residual"
        norm_conv = f"{node_name}__norm_conv"
        conv_residual = f"{node_name}__conv_residual"
        ff2_residual = f"{node_name}__ff2_residual"
        attention_block_name = f"{node_name}__AttentionBlock"
        attention_residual = f"{attention_block_name}__residual"
        attention_block_node = onnx.helper.make_node(
            "VulkanEncoderAttentionBlock",
            [
                ff1_residual,
                pos_enc,
                attn_mask,
                norm_self_att_weight,
                norm_self_att_bias,
                linear_q_weight,
                linear_k_weight,
                linear_v_weight,
                linear_pos_weight,
                pos_bias_u,
                pos_bias_v,
                out_proj_weight,
                norm_conv_weight,
                norm_conv_bias,
            ],
            [norm_conv],
            name=attention_block_name,
            domain="com.microsoft",
        )
        return [
            *_expand_fused_ffn_block(
                node_name=f"{node_name}__Ffn1",
                input_name=x,
                norm_weight=norm_ff1_weight,
                norm_bias=norm_ff1_bias,
                linear1_weight=ff1_linear1_weight,
                linear2_weight=ff1_linear2_weight,
                residual_output=ff1_residual,
            ),
            *_expand_node_recursively(attention_block_node, initializer_shapes=initializer_shapes),
            *_expand_conv_module_block(
                node_name=f"{node_name}__Conv",
                input_name=norm_conv,
                residual_add_input_name=attention_residual,
                conv_mask=conv_mask,
                pointwise_conv1_weight=conv_pw1_weight,
                depthwise_conv_weight=conv_dw_weight,
                depthwise_conv_bias=conv_dw_bias,
                pointwise_conv2_weight=conv_pw2_weight,
                depthwise_conv_pads=_required_conv_padding(conv_dw_weight, initializer_shapes=initializer_shapes),
                residual_output=conv_residual,
            ),
            *_expand_fused_ffn_block(
                node_name=f"{node_name}__Ffn2",
                input_name=conv_residual,
                norm_weight=norm_ff2_weight,
                norm_bias=norm_ff2_bias,
                linear1_weight=ff2_linear1_weight,
                linear2_weight=ff2_linear2_weight,
                residual_output=ff2_residual,
            ),
            onnx.helper.make_node(
                "LayerNormalization",
                [ff2_residual, norm_out_weight, norm_out_bias],
                list(node.output),
                name=f"{node_name}__NormOut",
                axis=-1,
                epsilon=1e-5,
            ),
        ]
    return [node]


def _expand_node_recursively(node: Any, *, initializer_shapes: dict[str, tuple[int, ...]]) -> list[Any]:
    if not _is_expandable_custom_node(node):
        return [node]
    expanded: list[Any] = []
    for child in _expand_custom_node(node, initializer_shapes=initializer_shapes):
        expanded.extend(_expand_node_recursively(child, initializer_shapes=initializer_shapes))
    return expanded


def expand_vulkan_rewrite_custom_ops(input_model_path: Path, output_model_path: Path) -> None:
    if onnx is None:
        raise RuntimeError("onnx is required to expand Vulkan rewrite custom ops")

    resolved_input = _resolve_encoder_model(input_model_path)
    model = onnx.load(str(resolved_input), load_external_data=False)
    initializer_shapes = {
        initializer.name: tuple(int(dim) for dim in initializer.dims) for initializer in model.graph.initializer
    }
    expanded_nodes: list[Any] = []
    for node in model.graph.node:
        expanded_nodes.extend(_expand_node_recursively(node, initializer_shapes=initializer_shapes))

    del model.graph.node[:]
    model.graph.node.extend(expanded_nodes)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(output_model_path))


def prepare_cpu_reference_model_dir(model_dir: Path, output_dir: Path) -> Path:
    model_dir = model_dir.expanduser()
    output_dir = output_dir.expanduser()
    if not model_dir.is_dir():
        raise SystemExit(f"model_dir must be a directory: {model_dir}")
    if output_dir.exists():
        raise SystemExit(f"output_dir already exists: {output_dir}")
    if not (model_dir / "encoder-model.onnx").is_file():
        raise SystemExit(f"encoder-model.onnx not found under: {model_dir}")

    shutil.copytree(model_dir, output_dir, copy_function=_symlink_hardlink_or_copy)
    output_model_path = output_dir / "encoder-model.onnx"
    if output_model_path.is_symlink():
        target = output_model_path.resolve()
        output_model_path.unlink()
        shutil.copy2(target, output_model_path)
    output_data_path = output_dir / "encoder-model.onnx.data"
    if output_data_path.exists() and (output_data_path.is_symlink() or output_data_path.stat().st_nlink > 1):
        if output_data_path.is_symlink():
            target = output_data_path.resolve()
            output_data_path.unlink()
            shutil.copy2(target, output_data_path)
        else:
            replacement = output_data_path.with_name(f".{output_data_path.name}.private-copy")
            shutil.copy2(output_data_path, replacement)
            replacement.replace(output_data_path)
    expand_vulkan_rewrite_custom_ops(output_dir, output_model_path)
    return output_dir
