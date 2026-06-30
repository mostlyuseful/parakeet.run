from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parakeet_run.vulkan_attention_block_island import build_vulkan_encoder_attention_block_node
from parakeet_run.vulkan_rewrite_reference import prepare_cpu_reference_model_dir


def _write_attention_block_custom_model_dir(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    model_dir = tmp_path / "attention-block-model"
    model_dir.mkdir()
    model_path = model_dir / "encoder-model.onnx"

    def zeros(shape: tuple[int, ...], name: str):
        return numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name=name)

    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024]),
        helper.make_tensor_value_info("pos_enc", TensorProto.FLOAT, [1, 7, 1024]),
        helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, [1, 1, 4]),
    ]
    initializers = [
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
    ]

    node = build_vulkan_encoder_attention_block_node(
        inputs=(
            "x",
            "pos_enc",
            "attn_mask",
            "norm_self_att_weight",
            "norm_self_att_bias",
            "linear_q_weight",
            "linear_k_weight",
            "linear_v_weight",
            "linear_pos_weight",
            "pos_bias_u",
            "pos_bias_v",
            "out_proj_weight",
            "norm_conv_weight",
            "norm_conv_bias",
        ),
        output="y",
        name="layer0__VulkanEncoderAttentionBlock",
    )

    graph = helper.make_graph(
        [node],
        "attention-block-reference-expansion-test",
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1024])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    onnx.save(model, model_path)
    return model_dir


def test_prepare_cpu_reference_model_dir_expands_attention_block_custom_op(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    model_dir = _write_attention_block_custom_model_dir(tmp_path)
    reference_dir = tmp_path / "attention-block-reference"

    prepare_cpu_reference_model_dir(model_dir, reference_dir)

    expanded_model = onnx.load(reference_dir / "encoder-model.onnx")
    op_types = [node.op_type for node in expanded_model.graph.node]
    assert "VulkanEncoderAttentionBlock" not in op_types
    assert "VulkanProjectionAttentionMatMul" not in op_types
    assert "VulkanAttentionMaskedSoftmax" not in op_types
    assert "LayerNormalization" in op_types
    assert "Softmax" in op_types
    assert "Pad" in op_types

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


def test_prepare_cpu_reference_model_dir_expands_attention_output_transpose_attr(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    model_dir = tmp_path / "attention-output-transpose-model"
    model_dir.mkdir()
    model_path = model_dir / "encoder-model.onnx"
    weight = numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="projection_weight")
    graph = helper.make_graph(
        [
            helper.make_node(
                "VulkanProjectionAttentionMatMul",
                ["lhs", "projection_output", "shape"],
                ["attn_value_transpose", "transpose_shape"],
                name="ValueAttention",
                domain="com.microsoft",
                perm=[0, 2, 1, 3],
                output_transpose=1,
            )
        ],
        "attention-output-transpose-reference-expansion-test",
        [
            helper.make_tensor_value_info("lhs", TensorProto.FLOAT, [1, 8, 4, 4]),
            helper.make_tensor_value_info("projection_output", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
        ],
        [
            helper.make_tensor_value_info("attn_value_transpose", TensorProto.FLOAT, [1, 4, 8, 128]),
            helper.make_tensor_value_info("transpose_shape", TensorProto.INT64, [4]),
        ],
        initializer=[weight],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)]
    )
    onnx.save(model, model_path)

    reference_dir = tmp_path / "attention-output-transpose-reference"
    prepare_cpu_reference_model_dir(model_dir, reference_dir)

    expanded_model = onnx.load(reference_dir / "encoder-model.onnx")
    node_types = [node.op_type for node in expanded_model.graph.node]
    assert "VulkanProjectionAttentionMatMul" not in node_types
    assert "Transpose" in node_types
    assert any(node.name == "ValueAttention__OutputTranspose" for node in expanded_model.graph.node)
