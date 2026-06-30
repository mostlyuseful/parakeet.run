from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parakeet_run.vulkan_layer_island_fusion import rewrite_layer_island_model
from parakeet_run.vulkan_rewrite_reference import prepare_cpu_reference_model_dir


def _write_synthetic_layer_candidate_model_dir(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    model_dir = tmp_path / "layer-island-candidate-model"
    model_dir.mkdir()
    model_path = model_dir / "encoder-model.onnx"

    def zeros(shape: tuple[int, ...], name: str):
        return numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name)

    qkv_shape = numpy_helper.from_array(np.asarray([1, 4, 8, 128], dtype=np.int64), name="qkv_shape")
    pos_proj_shape = numpy_helper.from_array(np.asarray([1, 7, 8, 128], dtype=np.int64), name="pos_proj_shape")
    merged_shape = numpy_helper.from_array(np.asarray([1, 4, 1024], dtype=np.int64), name="merged_shape")
    score_scale = numpy_helper.from_array(np.asarray([11.313708], dtype=np.float32), name="score_scale")
    mask_axes = numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="mask_axes")
    pos_shift_pads = numpy_helper.from_array(
        np.asarray([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.int64), name="pos_shift_pads"
    )
    pos_shift_reshape_shape = numpy_helper.from_array(
        np.asarray([1, 8, -1, 4], dtype=np.int64), name="pos_shift_reshape_shape"
    )
    pos_shift_slice_starts = numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="pos_shift_slice_starts")
    pos_shift_slice_ends = numpy_helper.from_array(
        np.asarray([np.iinfo(np.int64).max], dtype=np.int64), name="pos_shift_slice_ends"
    )
    pos_shift_slice_axes = numpy_helper.from_array(np.asarray([2], dtype=np.int64), name="pos_shift_slice_axes")
    pos_shift_slice_steps = numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="pos_shift_slice_steps")
    pos_shift_restore_shape = numpy_helper.from_array(
        np.asarray([1, 8, 4, 7], dtype=np.int64), name="pos_shift_restore_shape"
    )
    qk_crop_starts = numpy_helper.from_array(np.asarray([0], dtype=np.int64), name="qk_crop_starts")
    qk_crop_ends = numpy_helper.from_array(np.asarray([4], dtype=np.int64), name="qk_crop_ends")
    qk_crop_axes = numpy_helper.from_array(np.asarray([3], dtype=np.int64), name="qk_crop_axes")
    qk_crop_steps = numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="qk_crop_steps")
    conv_mask_axes = numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="conv_mask_axes")
    conv_mask_zero = numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name="conv_mask_zero")
    conv_pad_pads = numpy_helper.from_array(np.asarray([0, 0, 1, 0, 0, 1], dtype=np.int64), name="conv_pad_pads")

    nodes = [
        helper.make_node(
            "LayerNormalization",
            ["x", "norm_ff1_weight", "norm_ff1_bias"],
            ["ff1_norm"],
            name="/layers.0/norm_feed_forward1/LayerNormalization",
            axis=-1,
            epsilon=1e-5,
        ),
        helper.make_node(
            "VulkanProjectionFusedSiluKeepMatMul",
            ["ff1_norm", "ff1_linear1_weight"],
            ["ff1_mm", "ff1_silu"],
            name="/layers.0/feed_forward1/VulkanProjectionFusedSiluKeepMatMul",
            domain="com.microsoft",
        ),
        helper.make_node(
            "MatMul", ["ff1_silu", "ff1_linear2_weight"], ["ff1_out"], name="/layers.0/feed_forward1/MatMul"
        ),
        helper.make_node("Add", ["x", "ff1_out"], ["ff1_residual"], name="/layers.0/Add"),
        helper.make_node(
            "LayerNormalization",
            ["ff1_residual", "norm_self_att_weight", "norm_self_att_bias"],
            ["normed"],
            name="/layers.0/norm_self_att/LayerNormalization",
            axis=-1,
            epsilon=1e-5,
        ),
        helper.make_node("MatMul", ["normed", "linear_q_weight"], ["q_mm"], name="/layers.0/self_attn/linear_q/MatMul"),
        helper.make_node("MatMul", ["normed", "linear_k_weight"], ["k_mm"], name="/layers.0/self_attn/linear_k/MatMul"),
        helper.make_node("MatMul", ["normed", "linear_v_weight"], ["v_mm"], name="/layers.0/self_attn/linear_v/MatMul"),
        helper.make_node(
            "MatMul", ["pos_enc", "linear_pos_weight"], ["pos_mm"], name="/layers.0/self_attn/linear_pos/MatMul"
        ),
        helper.make_node("Reshape", ["q_mm", "qkv_shape"], ["q_reshape"], name="/layers.0/self_attn/Reshape"),
        helper.make_node("Add", ["q_reshape", "pos_bias_u"], ["q_with_u"], name="/layers.0/self_attn/Add"),
        helper.make_node("Add", ["q_reshape", "pos_bias_v"], ["q_with_v"], name="/layers.0/self_attn/Add_1"),
        helper.make_node(
            "Transpose", ["q_with_u"], ["q_u_transpose"], name="/layers.0/self_attn/Transpose_1", perm=[0, 2, 1, 3]
        ),
        helper.make_node(
            "Transpose", ["q_with_v"], ["q_v_transpose"], name="/layers.0/self_attn/Transpose_2", perm=[0, 2, 1, 3]
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["q_u_transpose", "k_mm", "qkv_shape"],
            ["qk_scores", "qk_shape_side"],
            name="/layers.0/self_attn/QKAttention",
            domain="com.microsoft",
            perm=[0, 2, 3, 1],
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["q_v_transpose", "pos_mm", "pos_proj_shape"],
            ["pos_scores", "pos_shape_side"],
            name="/layers.0/self_attn/PosAttention",
            domain="com.microsoft",
            perm=[0, 2, 3, 1],
        ),
        helper.make_node(
            "Pad",
            ["pos_scores", "pos_shift_pads", ""],
            ["pos_scores_padded"],
            name="/layers.0/self_attn/RelativeShiftPad",
        ),
        helper.make_node(
            "Reshape",
            ["pos_scores_padded", "pos_shift_reshape_shape"],
            ["pos_shift_reshaped"],
            name="/layers.0/self_attn/RelativeShiftReshape",
        ),
        helper.make_node(
            "Slice",
            [
                "pos_shift_reshaped",
                "pos_shift_slice_starts",
                "pos_shift_slice_ends",
                "pos_shift_slice_axes",
                "pos_shift_slice_steps",
            ],
            ["pos_shift_sliced"],
            name="/layers.0/self_attn/RelativeShiftSlice",
        ),
        helper.make_node(
            "Reshape",
            ["pos_shift_sliced", "pos_shift_restore_shape"],
            ["pos_shift_restored"],
            name="/layers.0/self_attn/RelativeShiftRestore",
        ),
        helper.make_node(
            "Slice",
            ["pos_shift_restored", "qk_crop_starts", "qk_crop_ends", "qk_crop_axes", "qk_crop_steps"],
            ["shifted_pos_scores"],
            name="/layers.0/self_attn/RelativeShiftCrop",
        ),
        helper.make_node("Add", ["qk_scores", "shifted_pos_scores"], ["scores"], name="/layers.0/self_attn/Add_2"),
        helper.make_node("Div", ["scores", "score_scale"], ["scaled_scores"], name="/layers.0/self_attn/Div"),
        helper.make_node(
            "Unsqueeze", ["attn_mask", "mask_axes"], ["attn_mask_unsqueezed"], name="/layers.0/self_attn/Unsqueeze_35"
        ),
        helper.make_node(
            "VulkanAttentionMaskedSoftmax",
            ["scaled_scores", "attn_mask_unsqueezed"],
            ["masked_probs"],
            name="/layers.0/self_attn/MaskedSoftmax",
            domain="com.microsoft",
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["masked_probs", "v_mm", "qkv_shape"],
            ["attn_value", "value_shape_side"],
            name="/layers.0/self_attn/ValueAttention",
            domain="com.microsoft",
            perm=[0, 2, 1, 3],
        ),
        helper.make_node(
            "Transpose",
            ["attn_value"],
            ["attn_value_transpose"],
            name="/layers.0/self_attn/Transpose_6",
            perm=[0, 2, 1, 3],
        ),
        helper.make_node(
            "Reshape", ["attn_value_transpose", "merged_shape"], ["merged"], name="/layers.0/self_attn/Reshape_8"
        ),
        helper.make_node(
            "MatMul", ["merged", "out_proj_weight"], ["out_proj"], name="/layers.0/self_attn/out_proj/MatMul"
        ),
        helper.make_node(
            "Add", ["out_proj", "ff1_residual"], ["attn_residual"], name="/layers.0/self_attn/out_proj/Add"
        ),
        helper.make_node(
            "LayerNormalization",
            ["attn_residual", "norm_conv_weight", "norm_conv_bias"],
            ["norm_conv_out"],
            name="/layers.0/norm_conv/LayerNormalization",
            axis=-1,
            epsilon=1e-5,
        ),
        helper.make_node(
            "Transpose", ["norm_conv_out"], ["conv_t_in"], name="/layers.0/conv/Transpose", perm=[0, 2, 1]
        ),
        helper.make_node(
            "Conv", ["conv_t_in", "conv_pw1_weight"], ["conv_pw1"], name="/layers.0/conv/pointwise_conv1/Conv"
        ),
        helper.make_node("Split", ["conv_pw1"], ["conv_split_a", "conv_split_b"], name="/layers.0/conv/Split", axis=1),
        helper.make_node("Sigmoid", ["conv_split_b"], ["conv_glu_sigmoid"], name="/layers.0/conv/Sigmoid"),
        helper.make_node("Mul", ["conv_split_a", "conv_glu_sigmoid"], ["conv_glu"], name="/layers.0/conv/Mul"),
        helper.make_node(
            "Unsqueeze", ["conv_mask", "conv_mask_axes"], ["conv_mask_unsqueezed"], name="/layers.0/conv/Unsqueeze"
        ),
        helper.make_node(
            "Where",
            ["conv_mask_unsqueezed", "conv_mask_zero", "conv_glu"],
            ["conv_masked_glu"],
            name="/layers.0/conv/Where",
        ),
        helper.make_node(
            "Pad",
            ["conv_masked_glu", "conv_pad_pads", ""],
            ["conv_padded_glu"],
            name="/layers.0/conv/depthwise_conv/Pad",
            mode="constant",
        ),
        helper.make_node(
            "Conv",
            ["conv_padded_glu", "conv_dw_weight", "conv_dw_bias"],
            ["conv_dw"],
            name="/layers.0/conv/depthwise_conv/Conv",
            group=1024,
        ),
        helper.make_node("Sigmoid", ["conv_dw"], ["conv_dw_sigmoid"], name="/layers.0/conv/activation/Sigmoid"),
        helper.make_node("Mul", ["conv_dw", "conv_dw_sigmoid"], ["conv_act"], name="/layers.0/conv/activation/Mul"),
        helper.make_node(
            "Conv", ["conv_act", "conv_pw2_weight"], ["conv_pw2"], name="/layers.0/conv/pointwise_conv2/Conv"
        ),
        helper.make_node("Transpose", ["conv_pw2"], ["conv_out"], name="/layers.0/conv/Transpose_1", perm=[0, 2, 1]),
        helper.make_node("Add", ["attn_residual", "conv_out"], ["conv_residual"], name="/layers.0/Add_2"),
        helper.make_node(
            "LayerNormalization",
            ["conv_residual", "norm_ff2_weight", "norm_ff2_bias"],
            ["ff2_norm"],
            name="/layers.0/norm_feed_forward2/LayerNormalization",
            axis=-1,
            epsilon=1e-5,
        ),
        helper.make_node(
            "VulkanProjectionFusedSiluKeepMatMul",
            ["ff2_norm", "ff2_linear1_weight"],
            ["ff2_mm", "ff2_silu"],
            name="/layers.0/feed_forward2/VulkanProjectionFusedSiluKeepMatMul",
            domain="com.microsoft",
        ),
        helper.make_node(
            "MatMul", ["ff2_silu", "ff2_linear2_weight"], ["ff2_out"], name="/layers.0/feed_forward2/MatMul"
        ),
        helper.make_node("Add", ["conv_residual", "ff2_out"], ["ff2_residual"], name="/layers.0/Add_3"),
        helper.make_node(
            "LayerNormalization",
            ["ff2_residual", "norm_out_weight", "norm_out_bias"],
            ["y"],
            name="/layers.0/norm_out/LayerNormalization",
            axis=-1,
            epsilon=1e-5,
        ),
    ]

    graph = helper.make_graph(
        nodes,
        "layer-island-rewrite-test",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("pos_enc", TensorProto.FLOAT, [1, 7, 1024]),
            helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, [1, 4, 4]),
            helper.make_tensor_value_info("conv_mask", TensorProto.BOOL, [1, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1024])],
        initializer=[
            zeros((1024,), "norm_ff1_weight"),
            zeros((1024,), "norm_ff1_bias"),
            zeros((1024, 4096), "ff1_linear1_weight"),
            zeros((4096, 1024), "ff1_linear2_weight"),
            zeros((1024,), "norm_self_att_weight"),
            zeros((1024,), "norm_self_att_bias"),
            zeros((1024, 1024), "linear_q_weight"),
            zeros((1024, 1024), "linear_k_weight"),
            zeros((1024, 1024), "linear_v_weight"),
            zeros((1024, 1024), "linear_pos_weight"),
            zeros((8, 128), "pos_bias_u"),
            zeros((8, 128), "pos_bias_v"),
            zeros((1024, 1024), "out_proj_weight"),
            zeros((1024,), "norm_conv_weight"),
            zeros((1024,), "norm_conv_bias"),
            zeros((2048, 1024, 1), "conv_pw1_weight"),
            zeros((1024, 1, 3), "conv_dw_weight"),
            zeros((1024,), "conv_dw_bias"),
            zeros((1024, 1024, 1), "conv_pw2_weight"),
            zeros((1024,), "norm_ff2_weight"),
            zeros((1024,), "norm_ff2_bias"),
            zeros((1024, 4096), "ff2_linear1_weight"),
            zeros((4096, 1024), "ff2_linear2_weight"),
            zeros((1024,), "norm_out_weight"),
            zeros((1024,), "norm_out_bias"),
            qkv_shape,
            pos_proj_shape,
            merged_shape,
            score_scale,
            mask_axes,
            pos_shift_pads,
            pos_shift_reshape_shape,
            pos_shift_slice_starts,
            pos_shift_slice_ends,
            pos_shift_slice_axes,
            pos_shift_slice_steps,
            pos_shift_restore_shape,
            qk_crop_starts,
            qk_crop_ends,
            qk_crop_axes,
            qk_crop_steps,
            conv_mask_axes,
            conv_mask_zero,
            conv_pad_pads,
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    onnx.save(model, model_path)
    return model_dir


def _write_synthetic_current_safe_layer_candidate_model_dir(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import helper, numpy_helper

    model_dir = _write_synthetic_layer_candidate_model_dir(tmp_path)
    model_path = model_dir / "encoder-model.onnx"
    model = onnx.load(model_path)

    attn_mask_neg_inf = numpy_helper.from_array(np.asarray(-10000.0, dtype=np.float32), name="attn_mask_neg_inf")
    attn_mask_zero = numpy_helper.from_array(np.asarray(0.0, dtype=np.float32), name="attn_mask_zero")

    rewritten_nodes = []
    for node in model.graph.node:
        if node.name == "/layers.0/self_attn/MaskedSoftmax":
            rewritten_nodes.extend(
                [
                    helper.make_node(
                        "Where",
                        ["attn_mask_unsqueezed", "attn_mask_neg_inf", "scaled_scores"],
                        ["masked_scores"],
                        name="/layers.0/self_attn/MaskWhere",
                    ),
                    helper.make_node(
                        "Softmax",
                        ["masked_scores"],
                        ["softmax_probs"],
                        name="/layers.0/self_attn/Softmax",
                        axis=-1,
                    ),
                    helper.make_node(
                        "Where",
                        ["attn_mask_unsqueezed", "attn_mask_zero", "softmax_probs"],
                        ["masked_probs"],
                        name="/layers.0/self_attn/ZeroWhere",
                    ),
                ]
            )
            continue
        if node.name == "/layers.0/self_attn/ValueAttention":
            rewritten_nodes.append(
                helper.make_node(
                    "VulkanProjectionAttentionMatMul",
                    list(node.input),
                    list(node.output),
                    name=node.name,
                    domain="com.microsoft",
                    perm=[0, 2, 1, 3],
                    output_transpose=1,
                )
            )
            continue
        if node.name == "/layers.0/self_attn/Transpose_6":
            continue
        if node.name == "/layers.0/self_attn/Reshape_8":
            rewritten_nodes.append(
                helper.make_node("Reshape", ["attn_value", "merged_shape"], ["merged"], name=node.name)
            )
            continue
        rewritten_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)
    model.graph.initializer.extend([attn_mask_neg_inf, attn_mask_zero])
    onnx.save(model, model_path)
    return model_dir


def _write_synthetic_layer_candidate_model_dir_with_scaled_ffn_projection(
    tmp_path: Path,
    *,
    use_fusedmul_ff2: bool = False,
    ff1_scale: float = 0.5,
    ff2_scale: float = 0.5,
) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import helper, numpy_helper

    model_dir = _write_synthetic_current_safe_layer_candidate_model_dir(tmp_path)
    model_path = model_dir / "encoder-model.onnx"
    model = onnx.load(model_path)

    ff1_scale_name = "ff1_linear2_scale"
    ff2_scale_name = "ff2_linear2_scale"
    model.graph.initializer.append(numpy_helper.from_array(np.array(ff1_scale, dtype=np.float32), name=ff1_scale_name))
    model.graph.initializer.append(numpy_helper.from_array(np.array(ff2_scale, dtype=np.float32), name=ff2_scale_name))

    rewritten_nodes = []
    for node in model.graph.node:
        if node.name == "/layers.0/feed_forward1/MatMul":
            wrapped_output = f"{node.output[0]}__raw"
            node.output[0] = wrapped_output
            rewritten_nodes.append(node)
            rewritten_nodes.append(
                helper.make_node(
                    "Mul",
                    [wrapped_output, ff1_scale_name],
                    ["ff1_out"],
                    name="/layers.0/feed_forward1/ScaledMatMul",
                )
            )
            continue
        if node.name == "/layers.0/feed_forward2/MatMul":
            if use_fusedmul_ff2:
                rewritten_nodes.append(
                    helper.make_node(
                        "VulkanProjectionFusedMul",
                        [node.input[0], node.input[1], ff2_scale_name],
                        [node.output[0]],
                        name="/layers.0/feed_forward2/ProjFusedMul",
                        domain="com.microsoft",
                    )
                )
            else:
                wrapped_output = f"{node.output[0]}__raw"
                node.output[0] = wrapped_output
                rewritten_nodes.append(node)
                rewritten_nodes.append(
                    helper.make_node(
                        "Mul",
                        [wrapped_output, ff2_scale_name],
                        ["ff2_out"],
                        name="/layers.0/feed_forward2/ScaledMatMul",
                    )
                )
            continue
        rewritten_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten_nodes)
    onnx.save(model, model_path)
    return model_dir


def test_rewrite_layer_island_model_emits_custom_op(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_synthetic_layer_candidate_model_dir(tmp_path)
    output_dir = tmp_path / "rewritten"
    output_dir.mkdir()
    output_model = output_dir / "encoder-model.onnx"

    result = rewrite_layer_island_model(model_dir, output_model)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"VulkanEncoderLayerBlock": 1}

    model = onnx.load(output_model)
    op_types = [node.op_type for node in model.graph.node]
    assert op_types.count("VulkanEncoderLayerBlock") == 1
    assert "LayerNormalization" not in op_types
    assert "Conv" not in op_types


def test_rewrite_layer_island_model_matches_current_safe_attention_path(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_synthetic_current_safe_layer_candidate_model_dir(tmp_path)
    output_dir = tmp_path / "rewritten-current-safe"
    output_dir.mkdir()
    output_model = output_dir / "encoder-model.onnx"

    result = rewrite_layer_island_model(model_dir, output_model)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"VulkanEncoderLayerBlock": 1}

    model = onnx.load(output_model)
    op_types = [node.op_type for node in model.graph.node]
    assert op_types.count("VulkanEncoderLayerBlock") == 1
    assert "Softmax" not in op_types
    assert "Transpose" not in op_types


def test_rewritten_layer_island_can_expand_to_cpu_reference(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    model_dir = _write_synthetic_layer_candidate_model_dir(tmp_path)
    stacked_dir = tmp_path / "rewritten-model-dir"
    stacked_dir.mkdir()
    output_model = stacked_dir / "encoder-model.onnx"
    rewrite_layer_island_model(model_dir, output_model)
    reference_dir = tmp_path / "reference-model-dir"

    prepare_cpu_reference_model_dir(stacked_dir, reference_dir)

    model = onnx.load(reference_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanEncoderLayerBlock" not in op_types
    assert "VulkanEncoderAttentionBlock" not in op_types
    assert "VulkanProjectionAttentionMatMul" not in op_types
    assert "VulkanAttentionMaskedSoftmax" not in op_types
    assert "VulkanProjectionFusedSiluKeepMatMul" not in op_types
    assert "LayerNormalization" in op_types
    assert "Conv" in op_types
    assert "Softmax" in op_types

    session = ort.InferenceSession(str(reference_dir / "encoder-model.onnx"), providers=["CPUExecutionProvider"])
    outputs = session.run(
        None,
        {
            "x": np.ones((1, 4, 1024), dtype=np.float32),
            "pos_enc": np.ones((1, 7, 1024), dtype=np.float32),
            "attn_mask": np.zeros((1, 4, 4), dtype=bool),
            "conv_mask": np.zeros((1, 4), dtype=bool),
        },
    )
    assert len(outputs) == 1
    assert outputs[0].shape == (1, 4, 1024)


def test_rewritten_layer_island_round_trips_to_reference_parity(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")

    model_dir = _write_synthetic_layer_candidate_model_dir(tmp_path)
    original_reference_dir = tmp_path / "original-reference-model-dir"
    prepare_cpu_reference_model_dir(model_dir, original_reference_dir)

    rewritten_dir = tmp_path / "rewritten-model-dir"
    rewritten_dir.mkdir()
    rewrite_layer_island_model(model_dir, rewritten_dir / "encoder-model.onnx")
    rewritten_reference_dir = tmp_path / "rewritten-reference-model-dir"
    prepare_cpu_reference_model_dir(rewritten_dir, rewritten_reference_dir)

    original_session = ort.InferenceSession(
        str(original_reference_dir / "encoder-model.onnx"), providers=["CPUExecutionProvider"]
    )
    rewritten_session = ort.InferenceSession(
        str(rewritten_reference_dir / "encoder-model.onnx"), providers=["CPUExecutionProvider"]
    )

    rng = np.random.default_rng(20260607)
    feeds = {
        "x": rng.normal(loc=0.0, scale=0.2, size=(1, 4, 1024)).astype(np.float32),
        "pos_enc": rng.normal(loc=0.0, scale=0.2, size=(1, 7, 1024)).astype(np.float32),
        "attn_mask": np.asarray(
            [
                [
                    [False, True, False, True],
                    [False, False, True, True],
                    [False, False, False, True],
                    [False, False, False, False],
                ]
            ],
            dtype=bool,
        ),
        "conv_mask": np.asarray([[False, True, False, True]], dtype=bool),
    }

    expected = original_session.run(None, feeds)
    actual = rewritten_session.run(None, feeds)

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-4, atol=1e-4)


def test_rewrite_layer_island_model_supports_matmul_output_scale_wrappers(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_synthetic_layer_candidate_model_dir_with_scaled_ffn_projection(tmp_path)
    output_dir = tmp_path / "rewritten-scaled"
    output_dir.mkdir()
    output_model = output_dir / "encoder-model.onnx"

    result = rewrite_layer_island_model(model_dir, output_model)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"VulkanEncoderLayerBlock": 1}

    model = onnx.load(output_model)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    assert "ff1_linear2_weight__scaled_by_0p5" in initializer_names
    assert "ff2_linear2_weight__scaled_by_0p5" in initializer_names
    op_types = [node.op_type for node in model.graph.node]
    assert op_types.count("VulkanEncoderLayerBlock") == 1


def test_rewrite_layer_island_model_supports_projection_fusedmul_scale(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_synthetic_layer_candidate_model_dir_with_scaled_ffn_projection(tmp_path, use_fusedmul_ff2=True)
    output_dir = tmp_path / "rewritten-fusedmul"
    output_dir.mkdir()
    output_model = output_dir / "encoder-model.onnx"

    result = rewrite_layer_island_model(model_dir, output_model)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"VulkanEncoderLayerBlock": 1}

    model = onnx.load(output_model)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    assert "ff1_linear2_weight__scaled_by_0p5" in initializer_names
    assert "ff2_linear2_weight__scaled_by_0p5" in initializer_names
    op_types = [node.op_type for node in model.graph.node]
    assert op_types.count("VulkanEncoderLayerBlock") == 1
