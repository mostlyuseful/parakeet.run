from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from parakeet_run import vulkan_verify
from parakeet_run.vulkan_rewrite_reference import prepare_cpu_reference_model_dir
from parakeet_run.vulkan_stacked_rewrite import parse_layer_selection, prepare_stacked_vulkan_model_dir


def _write_synthetic_stacked_model_dir(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    model_dir = tmp_path / "model-dir"
    model_dir.mkdir()
    model_path = model_dir / "encoder-model.onnx"

    add_weight = numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="add_weight")
    add_bias = numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="add_bias")
    silu_weight = numpy_helper.from_array(np.zeros((1024, 4096), dtype=np.float32), name="silu_weight")
    silu_bias = numpy_helper.from_array(np.zeros((4096,), dtype=np.float32), name="silu_bias")
    dyn_weight = numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="dyn_weight")
    attn_weight = numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="attn_weight")
    value_weight = numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="value_weight")
    attention_divisor = numpy_helper.from_array(np.asarray([11.313708], dtype=np.float32), name="attention_divisor")
    mask_neg_inf = numpy_helper.from_array(np.asarray([-10000.0], dtype=np.float32), name="mask_neg_inf")
    mask_zero = numpy_helper.from_array(np.asarray([0.0], dtype=np.float32), name="mask_zero")

    nodes = [
        helper.make_node(
            "MatMul",
            ["projection_add_input", "add_weight"],
            ["add_mm"],
            name="/layers.0/ProjectionAddMatMul",
        ),
        helper.make_node("Add", ["add_mm", "add_bias"], ["add_out"], name="/layers.0/ProjectionAdd"),
        helper.make_node(
            "MatMul",
            ["projection_silu_input", "silu_weight"],
            ["silu_mm"],
            name="/layers.0/ProjectionSiluMatMul",
        ),
        helper.make_node("Sigmoid", ["silu_mm"], ["silu_sigmoid"], name="/layers.0/ProjectionSigmoid"),
        helper.make_node("Mul", ["silu_mm", "silu_sigmoid"], ["silu_out"], name="/layers.0/ProjectionMul"),
        helper.make_node("Add", ["silu_mm", "silu_bias"], ["silu_residual"], name="/layers.0/OtherConsumer"),
        helper.make_node(
            "MatMul",
            ["projection_dynamic_mul_input", "dyn_weight"],
            ["dyn_mm"],
            name="/layers.1/ProjectionDynamicMulMatMul",
        ),
        helper.make_node("Mul", ["dyn_mm", "dynamic_scale"], ["dyn_out"], name="/layers.1/ProjectionDynamicMul"),
        helper.make_node(
            "MatMul",
            ["projection_attention_input", "attn_weight"],
            ["attn_projection"],
            name="/layers.0/ProjectionAttentionMatMul",
        ),
        helper.make_node("Reshape", ["attn_projection", "shape"], ["reshape_out"], name="/layers.0/ProjectionReshape"),
        helper.make_node(
            "Transpose",
            ["reshape_out"],
            ["transpose_out"],
            name="/layers.0/ProjectionTranspose",
            perm=[0, 2, 3, 1],
        ),
        helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_scores"], name="/layers.0/AttentionMatMul"),
        helper.make_node(
            "Div", ["attn_scores", "attention_divisor"], ["scaled_scores"], name="/layers.0/AttentionScaleDiv"
        ),
        helper.make_node(
            "Cast",
            ["attention_mask_source"],
            ["attention_mask_cast_1"],
            name="/layers.0/AttentionMaskCast1",
            to=TensorProto.BOOL,
        ),
        helper.make_node(
            "Cast",
            ["attention_mask_source"],
            ["attention_mask_cast_2"],
            name="/layers.0/AttentionMaskCast2",
            to=TensorProto.BOOL,
        ),
        helper.make_node(
            "Where",
            ["attention_mask_cast_1", "mask_neg_inf", "scaled_scores"],
            ["masked_scores"],
            name="/layers.0/AttentionMaskWhere",
        ),
        helper.make_node("Softmax", ["masked_scores"], ["softmax_out"], name="/layers.0/AttentionSoftmax", axis=-1),
        helper.make_node(
            "Where",
            ["attention_mask_cast_2", "mask_zero", "softmax_out"],
            ["masked_probs"],
            name="/layers.0/AttentionZeroWhere",
        ),
        helper.make_node(
            "MatMul",
            ["projection_value_input", "value_weight"],
            ["value_projection"],
            name="/layers.0/ProjectionValueMatMul",
        ),
        helper.make_node("Reshape", ["value_projection", "shape"], ["value_reshape"], name="/layers.0/ValueReshape"),
        helper.make_node(
            "Transpose",
            ["value_reshape"],
            ["value_transpose"],
            name="/layers.0/ValueTranspose",
            perm=[0, 2, 1, 3],
        ),
        helper.make_node("MatMul", ["masked_probs", "value_transpose"], ["attn_out"], name="/layers.0/ValueMatMul"),
    ]

    graph = helper.make_graph(
        nodes,
        "stacked-rewrite-test",
        [
            helper.make_tensor_value_info("projection_add_input", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("projection_silu_input", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("projection_attention_input", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("projection_value_input", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("projection_dynamic_mul_input", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("dynamic_scale", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("lhs", TensorProto.FLOAT, [1, 8, 4, 128]),
            helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            helper.make_tensor_value_info("attention_mask_source", TensorProto.INT64, [1, 1, 1, 4]),
        ],
        [
            helper.make_tensor_value_info("add_out", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("silu_out", TensorProto.FLOAT, [1, 4, 4096]),
            helper.make_tensor_value_info("silu_residual", TensorProto.FLOAT, [1, 4, 4096]),
            helper.make_tensor_value_info("dyn_out", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, [1, 8, 4, 128]),
        ],
        initializer=[
            add_weight,
            add_bias,
            silu_weight,
            silu_bias,
            dyn_weight,
            attn_weight,
            value_weight,
            attention_divisor,
            mask_neg_inf,
            mask_zero,
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    onnx.save(model, model_path)
    return model_dir


def test_parse_layer_selection_supports_lists_and_ranges() -> None:
    assert parse_layer_selection(None) is None
    assert parse_layer_selection("0,2,4-6") == frozenset({0, 2, 4, 5, 6})
    with pytest.raises(ValueError, match="descending"):
        parse_layer_selection("6-4")


def test_prepare_stacked_vulkan_model_dir_applies_all_rewrites(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    output_dir = tmp_path / "stacked-model"

    result = prepare_stacked_vulkan_model_dir(model_dir, output_dir, include_projection_add_fusion=True)

    assert result.elementwise_rewrite.rewritten_nodes == 1
    assert result.multi_output_rewrite.rewritten_nodes == 1
    assert result.attention_layout_rewrite.rewritten_nodes == 2

    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanProjectionFusedAdd" in op_types
    assert "VulkanProjectionFusedSiluKeepMatMul" in op_types
    assert op_types.count("VulkanProjectionAttentionMatMul") == 2
    assert "Sigmoid" not in op_types
    assert "Transpose" not in op_types
    assert "Reshape" not in op_types


def test_prepare_stacked_vulkan_model_dir_does_not_mutate_source_encoder(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    source_model_path = model_dir / "encoder-model.onnx"
    source_before = source_model_path.read_bytes()
    source_data_path = model_dir / "encoder-model.onnx.data"
    source_data_path.write_bytes(b"synthetic external data sidecar")
    output_dir = tmp_path / "stacked-model"

    prepare_stacked_vulkan_model_dir(model_dir, output_dir, include_projection_add_fusion=True)

    assert source_model_path.read_bytes() == source_before
    assert source_data_path.read_bytes() == b"synthetic external data sidecar"
    copied_data_path = output_dir / "encoder-model.onnx.data"
    assert copied_data_path.exists()
    assert not copied_data_path.is_symlink()
    assert copied_data_path.read_bytes() == b"synthetic external data sidecar"
    source_model = onnx.load(source_model_path)
    source_op_types = [node.op_type for node in source_model.graph.node]
    assert "VulkanProjectionFusedAdd" not in source_op_types
    assert "VulkanProjectionFusedSiluKeepMatMul" not in source_op_types
    assert "VulkanProjectionAttentionMatMul" not in source_op_types


def test_prepare_stacked_vulkan_model_dir_safe_preset_skips_plain_add_and_dynamic_mul(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    output_dir = tmp_path / "safe-model"

    result = prepare_stacked_vulkan_model_dir(model_dir, output_dir, rewrite_preset="safe")

    assert result.elementwise_rewrite.rewritten_nodes == 0
    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanProjectionFusedAdd" not in op_types
    assert "VulkanProjectionFusedMul" not in op_types
    assert "VulkanProjectionFusedSiluKeepMatMul" in op_types
    assert op_types.count("VulkanProjectionAttentionMatMul") == 2
    assert "Mul" in op_types


def test_prepare_stacked_vulkan_model_dir_profile_preset_includes_plain_add_not_dynamic_mul(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    output_dir = tmp_path / "profile-model"

    result = prepare_stacked_vulkan_model_dir(model_dir, output_dir, rewrite_preset="profile")

    assert result.elementwise_rewrite.rewritten_nodes == 1
    assert result.elementwise_rewrite.rewritten_op_counts == {"Add": 1}
    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanProjectionFusedAdd" in op_types
    assert "VulkanProjectionFusedMul" not in op_types


def test_prepare_stacked_vulkan_model_dir_can_restrict_rewrites_to_layers(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    output_dir = tmp_path / "layer-selected-model"

    result = prepare_stacked_vulkan_model_dir(
        model_dir, output_dir, rewrite_preset="full-experimental", include_layers=frozenset({0})
    )

    assert result.elementwise_rewrite.rewritten_op_counts == {"Add": 1}
    assert result.elementwise_rewrite.skipped_reasons["candidate excluded by layer/op selector"] == 1
    assert result.multi_output_rewrite.rewritten_nodes == 1
    assert result.attention_layout_rewrite.rewritten_nodes == 2
    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanProjectionFusedAdd" in op_types
    assert "VulkanProjectionFusedMul" not in op_types
    assert "VulkanProjectionFusedSiluKeepMatMul" in op_types
    assert op_types.count("VulkanProjectionAttentionMatMul") == 2


def test_prepare_stacked_vulkan_model_dir_full_experimental_preset_includes_dynamic_mul(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    output_dir = tmp_path / "full-model"

    result = prepare_stacked_vulkan_model_dir(model_dir, output_dir, rewrite_preset="full-experimental")

    assert result.elementwise_rewrite.rewritten_nodes == 2
    assert result.elementwise_rewrite.rewritten_op_counts == {"Add": 1, "Mul": 1}
    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanProjectionFusedAdd" in op_types
    assert "VulkanProjectionFusedMul" in op_types


def test_prepare_stacked_vulkan_model_dir_can_skip_selected_rewrites(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    output_dir = tmp_path / "stacked-model"

    result = prepare_stacked_vulkan_model_dir(
        model_dir,
        output_dir,
        include_elementwise_fusion=False,
        include_multi_output_silu_fusion=True,
        include_attention_layout_fusion=True,
    )

    assert result.elementwise_rewrite.rewritten_nodes == 0
    assert result.multi_output_rewrite.rewritten_nodes == 1
    assert result.attention_layout_rewrite.rewritten_nodes == 2

    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanProjectionFusedAdd" not in op_types
    assert "VulkanProjectionFusedSiluKeepMatMul" in op_types
    assert op_types.count("VulkanProjectionAttentionMatMul") == 2


def test_prepare_cpu_reference_model_dir_expands_custom_vulkan_ops(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    stacked_dir = tmp_path / "stacked-model"
    prepare_stacked_vulkan_model_dir(model_dir, stacked_dir, include_projection_add_fusion=True)
    reference_dir = tmp_path / "cpu-reference-model"

    prepare_cpu_reference_model_dir(stacked_dir, reference_dir)

    model = onnx.load(reference_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanProjectionFusedAdd" not in op_types
    assert "VulkanProjectionFusedSiluKeepMatMul" not in op_types
    assert "VulkanProjectionAttentionMatMul" not in op_types
    assert "VulkanAttentionMaskedSoftmax" not in op_types
    assert "Sigmoid" in op_types
    assert "Transpose" in op_types
    assert "Reshape" in op_types


def test_prepare_stacked_vulkan_model_dir_can_opt_into_attention_masked_softmax_fusion(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    output_dir = tmp_path / "masked-softmax-model"

    result = prepare_stacked_vulkan_model_dir(
        model_dir,
        output_dir,
        rewrite_preset="safe",
        include_attention_masked_softmax_fusion=True,
    )

    assert result.attention_layout_rewrite.rewritten_nodes == 2
    assert result.attention_masked_softmax_rewrite.rewritten_nodes == 1
    assert result.attention_masked_softmax_rewrite.rewritten_op_counts == {"VulkanAttentionMaskedSoftmax": 1}

    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanAttentionMaskedSoftmax" in op_types
    assert "Softmax" not in op_types


def test_prepare_cpu_reference_model_dir_expands_attention_masked_softmax_custom_op(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    stacked_dir = tmp_path / "masked-softmax-stacked-model"
    prepare_stacked_vulkan_model_dir(
        model_dir,
        stacked_dir,
        rewrite_preset="safe",
        include_attention_masked_softmax_fusion=True,
    )
    reference_dir = tmp_path / "masked-softmax-cpu-reference-model"

    prepare_cpu_reference_model_dir(stacked_dir, reference_dir)

    model = onnx.load(reference_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanAttentionMaskedSoftmax" not in op_types
    assert "Softmax" in op_types
    assert op_types.count("Where") >= 2


def _write_attention_block_candidate_model_dir(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    model_dir = tmp_path / "attention-block-candidate-model"
    model_dir.mkdir()
    model_path = model_dir / "encoder-model.onnx"

    def zeros(shape: tuple[int, ...], name: str):
        return numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name)

    qkv_shape = numpy_helper.from_array(np.asarray([1, 4, 8, 128], dtype=np.int64), name="qkv_shape")
    pos_proj_shape = numpy_helper.from_array(np.asarray([1, 7, 8, 128], dtype=np.int64), name="pos_proj_shape")
    merged_shape = numpy_helper.from_array(np.asarray([1, 4, 1024], dtype=np.int64), name="merged_shape")
    score_scale = numpy_helper.from_array(np.asarray([11.313708], dtype=np.float32), name="score_scale")
    mask_axes = numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="mask_axes")

    nodes = [
        helper.make_node(
            "LayerNormalization",
            ["x", "norm_self_att_weight", "norm_self_att_bias"],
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
        helper.make_node("Identity", ["pos_scores"], ["shifted_pos_scores"], name="/layers.0/self_attn/RelativeShift"),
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
        helper.make_node("Add", ["out_proj", "x"], ["residual"], name="/layers.0/self_attn/out_proj/Add"),
        helper.make_node(
            "LayerNormalization",
            ["residual", "norm_conv_weight", "norm_conv_bias"],
            ["y"],
            name="/layers.0/norm_conv/LayerNormalization",
            axis=-1,
            epsilon=1e-5,
        ),
    ]

    graph = helper.make_graph(
        nodes,
        "attention-block-stacked-rewrite-test",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("pos_enc", TensorProto.FLOAT, [1, 7, 1024]),
            helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, [1, 1, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1024])],
        initializer=[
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
            qkv_shape,
            pos_proj_shape,
            merged_shape,
            score_scale,
            mask_axes,
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    onnx.save(model, model_path)
    return model_dir


def test_prepare_stacked_vulkan_model_dir_can_opt_into_attention_block_island_fusion(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_attention_block_candidate_model_dir(tmp_path)
    output_dir = tmp_path / "attention-block-output"

    result = prepare_stacked_vulkan_model_dir(
        model_dir,
        output_dir,
        rewrite_preset="safe",
        include_attention_block_island_fusion=True,
        include_attention_masked_softmax_fusion=False,
        include_attention_layout_fusion=False,
        include_elementwise_fusion=False,
        include_multi_output_silu_fusion=False,
        include_residual_layernorm_fusion=False,
    )

    assert result.attention_block_island_rewrite.rewritten_nodes == 1
    assert result.attention_block_island_rewrite.rewritten_op_counts == {"VulkanEncoderAttentionBlock": 1}

    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert op_types == ["VulkanEncoderAttentionBlock"]


def test_prepare_cpu_reference_model_dir_expands_attention_block_island_custom_op(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_attention_block_candidate_model_dir(tmp_path)
    stacked_dir = tmp_path / "attention-block-stacked-model"
    prepare_stacked_vulkan_model_dir(
        model_dir,
        stacked_dir,
        rewrite_preset="safe",
        include_attention_block_island_fusion=True,
        include_attention_masked_softmax_fusion=False,
        include_attention_layout_fusion=False,
        include_elementwise_fusion=False,
        include_multi_output_silu_fusion=False,
        include_residual_layernorm_fusion=False,
    )
    reference_dir = tmp_path / "attention-block-reference-model"

    prepare_cpu_reference_model_dir(stacked_dir, reference_dir)

    model = onnx.load(reference_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanEncoderAttentionBlock" not in op_types
    assert "VulkanProjectionAttentionMatMul" not in op_types
    assert "VulkanAttentionMaskedSoftmax" not in op_types
    assert "Softmax" in op_types
    assert "LayerNormalization" in op_types


def _write_layer_island_candidate_model_dir(tmp_path: Path) -> Path:
    module_path = Path(__file__).with_name("test_vulkan_layer_island_fusion.py")
    spec = importlib.util.spec_from_file_location("_test_vulkan_layer_island_fusion", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._write_synthetic_layer_candidate_model_dir(tmp_path)


def test_prepare_stacked_vulkan_model_dir_can_opt_into_layer_island_fusion(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_layer_island_candidate_model_dir(tmp_path)
    output_dir = tmp_path / "layer-island-output"

    result = prepare_stacked_vulkan_model_dir(
        model_dir,
        output_dir,
        rewrite_preset="safe",
        include_layer_island_fusion=True,
        include_attention_block_island_fusion=False,
        include_attention_masked_softmax_fusion=False,
        include_attention_layout_fusion=False,
        include_elementwise_fusion=False,
        include_multi_output_silu_fusion=False,
        include_residual_layernorm_fusion=False,
    )

    assert result.layer_island_rewrite.rewritten_nodes == 1
    assert result.layer_island_rewrite.rewritten_op_counts == {"VulkanEncoderLayerBlock": 1}

    model = onnx.load(output_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert op_types.count("VulkanEncoderLayerBlock") == 1
    assert "LayerNormalization" not in op_types
    assert "Conv" not in op_types


def test_prepare_cpu_reference_model_dir_expands_layer_island_custom_op(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_layer_island_candidate_model_dir(tmp_path)
    stacked_dir = tmp_path / "layer-island-stacked-model"
    prepare_stacked_vulkan_model_dir(
        model_dir,
        stacked_dir,
        rewrite_preset="safe",
        include_layer_island_fusion=True,
        include_attention_block_island_fusion=False,
        include_attention_masked_softmax_fusion=False,
        include_attention_layout_fusion=False,
        include_elementwise_fusion=False,
        include_multi_output_silu_fusion=False,
        include_residual_layernorm_fusion=False,
    )
    reference_dir = tmp_path / "layer-island-reference-model"

    prepare_cpu_reference_model_dir(stacked_dir, reference_dir)

    model = onnx.load(reference_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanEncoderLayerBlock" not in op_types
    assert "VulkanEncoderAttentionBlock" not in op_types
    assert "VulkanProjectionAttentionMatMul" not in op_types
    assert "VulkanAttentionMaskedSoftmax" not in op_types
    assert "VulkanProjectionFusedSiluKeepMatMul" not in op_types
    assert "Conv" in op_types
    assert "Softmax" in op_types
    assert "LayerNormalization" in op_types


def test_custom_op_coverage_for_model_returns_empty_for_models_without_custom_ops(tmp_path: Path, monkeypatch) -> None:
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    model_path = model_dir / "encoder-model.onnx"

    def fail_if_called(*, custom_ops: tuple[str, ...], provider: str) -> tuple[str, ...]:
        raise AssertionError("custom op probe should not run when the model emits no com.microsoft ops")

    monkeypatch.setattr(vulkan_verify, "registered_custom_ops_for_provider", fail_if_called)
    coverage = vulkan_verify.custom_op_coverage_for_model(model_path=model_path, provider="VulkanExecutionProvider")

    assert coverage == {"emitted": (), "registered": (), "missing": ()}


def test_ensure_custom_op_coverage_fails_with_enumerated_missing_ops(tmp_path: Path, monkeypatch) -> None:
    model_dir = _write_synthetic_stacked_model_dir(tmp_path)
    stacked_dir = tmp_path / "stacked-model"
    prepare_stacked_vulkan_model_dir(model_dir, stacked_dir, include_projection_add_fusion=True)
    model_path = stacked_dir / "encoder-model.onnx"

    monkeypatch.setattr(
        vulkan_verify,
        "registered_custom_ops_for_provider",
        lambda *, custom_ops, provider: tuple(
            op_type for op_type in custom_ops if op_type != "VulkanProjectionAttentionMatMul"
        ),
    )

    with pytest.raises(SystemExit, match="missing=.*VulkanProjectionAttentionMatMul"):
        vulkan_verify.ensure_custom_op_coverage(model_path=model_path, provider="VulkanExecutionProvider")
