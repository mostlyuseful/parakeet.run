from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parakeet_run.vulkan_attention_block_island import build_vulkan_encoder_attention_block_node
from parakeet_run.vulkan_rewrite_reference import expand_vulkan_rewrite_custom_ops
from parakeet_run.vulkan_verify import extract_profile_kernel_providers

VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"
CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"


def _vulkan_execution_provider_available() -> bool:
    ort = pytest.importorskip("onnxruntime")
    return VULKAN_EXECUTION_PROVIDER in ort.get_available_providers()


def _write_fused_attention_block_model(path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(20260606)

    def weights(shape: tuple[int, ...], name: str):
        return numpy_helper.from_array(rng.normal(loc=0.0, scale=0.02, size=shape).astype(np.float32), name=name)

    node = build_vulkan_encoder_attention_block_node(
        inputs=[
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
        ],
        output="y",
        name="layer0__VulkanEncoderAttentionBlock",
    )
    graph = helper.make_graph(
        [node],
        "vulkan-encoder-attention-block-runtime-test",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("pos_enc", TensorProto.FLOAT, [1, 7, 1024]),
            helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, [1, 1, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1024])],
        initializer=[
            weights((1024,), "norm_self_att_weight"),
            weights((1024,), "norm_self_att_bias"),
            weights((1024, 1024), "linear_q_weight"),
            weights((1024, 1024), "linear_k_weight"),
            weights((1024, 1024), "linear_v_weight"),
            weights((1024, 1024), "linear_pos_weight"),
            weights((8, 128), "pos_bias_u"),
            weights((8, 128), "pos_bias_v"),
            weights((1024, 1024), "out_proj_weight"),
            weights((1024,), "norm_conv_weight"),
            weights((1024,), "norm_conv_bias"),
        ],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
def test_vulkan_encoder_attention_block_matches_expanded_reference(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")

    fused_model = tmp_path / "vulkan-encoder-attention-block.onnx"
    reference_model = tmp_path / "vulkan-encoder-attention-block-reference.onnx"
    profile_path = tmp_path / "vulkan-encoder-attention-block-profile.json"
    _write_fused_attention_block_model(fused_model)
    expand_vulkan_rewrite_custom_ops(fused_model, reference_model)

    rng = np.random.default_rng(20260607)
    inputs = {
        "x": rng.normal(loc=0.0, scale=0.2, size=(1, 4, 1024)).astype(np.float32),
        "pos_enc": rng.normal(loc=0.0, scale=0.2, size=(1, 7, 1024)).astype(np.float32),
        "attn_mask": np.asarray([[[False, True, False, True]]], dtype=bool),
    }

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
        if "VulkanEncoderAttentionBlock" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanEncoderAttentionBlock yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)
    profile_path.write_text(Path(fused_session.end_profiling()).read_text())

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-4, atol=1e-4)
    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(profile_path, {"VulkanEncoderAttentionBlock"})
