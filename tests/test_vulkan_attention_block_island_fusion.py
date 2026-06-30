from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parakeet_run.vulkan_attention_block_island_fusion import rewrite_attention_block_island_model
from parakeet_run.vulkan_rewrite_reference import prepare_cpu_reference_model_dir


def _write_synthetic_attention_block_candidate_model_dir(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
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
        "attention-block-island-rewrite-test",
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


def test_rewrite_attention_block_island_model_emits_custom_op(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")

    model_dir = _write_synthetic_attention_block_candidate_model_dir(tmp_path)
    output_dir = tmp_path / "rewritten"
    output_dir.mkdir()
    output_model = output_dir / "encoder-model.onnx"

    result = rewrite_attention_block_island_model(model_dir, output_model)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"VulkanEncoderAttentionBlock": 1}

    model = onnx.load(output_model)
    op_types = [node.op_type for node in model.graph.node]
    assert op_types == ["VulkanEncoderAttentionBlock"]


def test_rewrite_attention_block_island_model_skips_residual_fanout_candidates(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    model_dir = _write_synthetic_attention_block_candidate_model_dir(tmp_path)
    model_path = model_dir / "encoder-model.onnx"
    model = onnx.load(model_path)
    model.graph.initializer.append(
        numpy_helper.from_array(np.zeros((1, 4, 1024), dtype=np.float32), name="fanout_bias")
    )
    model.graph.output.extend([helper.make_tensor_value_info("fanout_out", TensorProto.FLOAT, [1, 4, 1024])])
    model.graph.node.append(
        helper.make_node("Add", ["residual", "fanout_bias"], ["fanout_out"], name="/layers.0/fanout/Add")
    )
    onnx.save(model, model_path)

    output_dir = tmp_path / "fanout-rewritten"
    output_dir.mkdir()
    output_model = output_dir / "encoder-model.onnx"

    result = rewrite_attention_block_island_model(model_dir, output_model)

    assert result.rewritten_nodes == 0
    assert result.skipped_reasons == {
        (
            "residual Add output fans out beyond norm_conv; "
            "the current single-output attention-block contract cannot preserve the conv bypass"
        ): 1
    }


def test_rewritten_attention_block_island_can_expand_to_cpu_reference(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    model_dir = _write_synthetic_attention_block_candidate_model_dir(tmp_path)
    stacked_dir = tmp_path / "rewritten-model-dir"
    stacked_dir.mkdir()
    output_model = stacked_dir / "encoder-model.onnx"
    rewrite_attention_block_island_model(model_dir, output_model)
    reference_dir = tmp_path / "reference-model-dir"

    prepare_cpu_reference_model_dir(stacked_dir, reference_dir)

    model = onnx.load(reference_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in model.graph.node]
    assert "VulkanEncoderAttentionBlock" not in op_types
    assert "VulkanProjectionAttentionMatMul" not in op_types
    assert "VulkanAttentionMaskedSoftmax" not in op_types
    assert "LayerNormalization" in op_types
    assert "Softmax" in op_types

    session = ort.InferenceSession(str(reference_dir / "encoder-model.onnx"), providers=["CPUExecutionProvider"])
    outputs = session.run(
        None,
        {
            "x": np.ones((1, 4, 1024), dtype=np.float32),
            "pos_enc": np.ones((1, 7, 1024), dtype=np.float32),
            "attn_mask": np.zeros((1, 1, 4), dtype=bool),
        },
    )
    assert len(outputs) == 1
    assert outputs[0].shape == (1, 4, 1024)
