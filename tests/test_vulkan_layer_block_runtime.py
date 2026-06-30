from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from parakeet_run.vulkan_layer_island import build_vulkan_encoder_layer_block_node
from parakeet_run.vulkan_rewrite_reference import expand_vulkan_rewrite_custom_ops
from parakeet_run.vulkan_verify import extract_profile_kernel_providers

VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"
CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"


def _vulkan_execution_provider_available() -> bool:
    ort = pytest.importorskip("onnxruntime")
    return VULKAN_EXECUTION_PROVIDER in ort.get_available_providers()


def _write_fused_layer_block_model(path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(20260607)

    def weights(shape: tuple[int, ...], name: str):
        return numpy_helper.from_array(rng.normal(loc=0.0, scale=0.02, size=shape).astype(np.float32), name=name)

    node = build_vulkan_encoder_layer_block_node(
        inputs=[
            "x",
            "pos_enc",
            "attn_mask",
            "conv_mask",
            "norm_ff1_weight",
            "norm_ff1_bias",
            "ff1_linear1_weight",
            "ff1_linear2_weight",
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
            "conv_pw1_weight",
            "conv_dw_weight",
            "conv_dw_bias",
            "conv_pw2_weight",
            "norm_ff2_weight",
            "norm_ff2_bias",
            "ff2_linear1_weight",
            "ff2_linear2_weight",
            "norm_out_weight",
            "norm_out_bias",
        ],
        output="y",
        name="layer0__VulkanEncoderLayerBlock",
    )
    graph = helper.make_graph(
        [node],
        "vulkan-encoder-layer-block-runtime-test",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("pos_enc", TensorProto.FLOAT, [1, 7, 1024]),
            helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, [1, 4, 4]),
            helper.make_tensor_value_info("conv_mask", TensorProto.BOOL, [1, 4]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1024])],
        initializer=[
            weights((1024,), "norm_ff1_weight"),
            weights((1024,), "norm_ff1_bias"),
            weights((1024, 4096), "ff1_linear1_weight"),
            weights((4096, 1024), "ff1_linear2_weight"),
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
            weights((2048, 1024, 1), "conv_pw1_weight"),
            weights((1024, 1, 3), "conv_dw_weight"),
            weights((1024,), "conv_dw_bias"),
            weights((1024, 1024, 1), "conv_pw2_weight"),
            weights((1024,), "norm_ff2_weight"),
            weights((1024,), "norm_ff2_bias"),
            weights((1024, 4096), "ff2_linear1_weight"),
            weights((4096, 1024), "ff2_linear2_weight"),
            weights((1024,), "norm_out_weight"),
            weights((1024,), "norm_out_bias"),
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
def test_vulkan_encoder_layer_block_matches_expanded_reference(tmp_path: Path, monkeypatch) -> None:
    ort = pytest.importorskip("onnxruntime")

    fused_model = tmp_path / "vulkan-encoder-layer-block.onnx"
    reference_model = tmp_path / "vulkan-encoder-layer-block-reference.onnx"
    profile_path = tmp_path / "vulkan-encoder-layer-block-profile.json"
    phase_log_path = tmp_path / "vulkan-encoder-layer-block-phase.jsonl"
    _write_fused_layer_block_model(fused_model)
    expand_vulkan_rewrite_custom_ops(fused_model, reference_model)

    rng = np.random.default_rng(20260608)
    inputs = {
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
        if "VulkanEncoderLayerBlock" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanEncoderLayerBlock yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)
    profile_path.write_text(Path(fused_session.end_profiling()).read_text())

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-4, atol=1e-4)
    assert VULKAN_EXECUTION_PROVIDER in extract_profile_kernel_providers(profile_path, {"VulkanEncoderLayerBlock"})

    phase_events = [json.loads(line) for line in phase_log_path.read_text().splitlines() if line.strip()]
    phase_ops = {event.get("op") for event in phase_events}
    assert {
        "VulkanEncoderLayerBlock/Ffn1",
        "VulkanEncoderLayerBlock/Attention",
        "VulkanEncoderLayerBlock/AttentionNorm",
        "VulkanEncoderLayerBlock/AttentionProjQ",
        "VulkanEncoderLayerBlock/AttentionProjK",
        "VulkanEncoderLayerBlock/AttentionProjV",
        "VulkanEncoderLayerBlock/AttentionProjPos",
        "VulkanEncoderLayerBlock/AttentionBiasTranspose",
        "VulkanEncoderLayerBlock/AttentionScoreQK",
        "VulkanEncoderLayerBlock/AttentionScorePos",
        "VulkanEncoderLayerBlock/AttentionRelativeShift",
        "VulkanEncoderLayerBlock/AttentionScoreCombine",
        "VulkanEncoderLayerBlock/AttentionMaskedSoftmax",
        "VulkanEncoderLayerBlock/AttentionValue",
        "VulkanEncoderLayerBlock/AttentionValueTranspose",
        "VulkanEncoderLayerBlock/AttentionOutProj",
        "VulkanEncoderLayerBlock/AttentionResidualNorm",
        "VulkanEncoderLayerBlock/Conv",
        "VulkanEncoderLayerBlock/Ffn1Norm",
        "VulkanEncoderLayerBlock/Ffn1MatMul",
        "VulkanEncoderLayerBlock/Ffn1Silu",
        "VulkanEncoderLayerBlock/Ffn1Residual",
        "VulkanEncoderLayerBlock/Ffn2",
        "VulkanEncoderLayerBlock/Ffn2Norm",
        "VulkanEncoderLayerBlock/Ffn2MatMul",
        "VulkanEncoderLayerBlock/Ffn2Silu",
        "VulkanEncoderLayerBlock/Ffn2Residual",
        "VulkanEncoderLayerBlock/NormOut",
        "VulkanEncoderLayerBlock/ConvPw1",
        "VulkanEncoderLayerBlock/ConvGluMask",
        "VulkanEncoderLayerBlock/ConvDepthwise",
        "VulkanEncoderLayerBlock/ConvActivation",
        "VulkanEncoderLayerBlock/ConvPw2",
        "VulkanEncoderLayerBlock/ConvResidual",
    }.issubset(phase_ops)
