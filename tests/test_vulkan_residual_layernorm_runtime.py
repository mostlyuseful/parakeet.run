from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"
CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"


def _vulkan_execution_provider_available() -> bool:
    ort = pytest.importorskip("onnxruntime")
    return VULKAN_EXECUTION_PROVIDER in ort.get_available_providers()


def _make_model(path: Path, *, op_type: str, domain: str) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    node = helper.make_node(
        op_type,
        ["x", "scale", "bias"],
        ["y"],
        name=f"{op_type}Test",
        domain=domain,
        axis=-1,
        epsilon=1e-5,
    )
    graph = helper.make_graph(
        [node],
        f"{op_type}-runtime-parity",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 1024]),
            helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1024]),
            helper.make_tensor_value_info("bias", TensorProto.FLOAT, [1024]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 1024])],
    )
    opsets = [helper.make_operatorsetid("", 17)]
    if domain:
        opsets.append(helper.make_operatorsetid(domain, 1))
    model = helper.make_model(graph, opset_imports=opsets)
    # Keep the synthetic model loadable by the ORT 1.26 wheel used for the
    # Vulkan patch queue while still using ONNX opset 17 LayerNormalization.
    model.ir_version = 10
    onnx.save(model, path)


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
def test_vulkan_residual_add_layernorm_custom_op_matches_cpu_layernormalization(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")

    custom_model = tmp_path / "vulkan-residual-layernorm.onnx"
    reference_model = tmp_path / "reference-layernorm.onnx"
    _make_model(custom_model, op_type="VulkanResidualAddLayerNorm", domain="com.microsoft")
    _make_model(reference_model, op_type="LayerNormalization", domain="")

    rng = np.random.default_rng(20260604)
    inputs = {
        "x": rng.normal(loc=0.0, scale=0.2, size=(1, 2, 1024)).astype(np.float32),
        "scale": rng.normal(loc=1.0, scale=0.05, size=(1024,)).astype(np.float32),
        "bias": rng.normal(loc=0.0, scale=0.05, size=(1024,)).astype(np.float32),
    }

    reference_session = ort.InferenceSession(str(reference_model), providers=[CPU_EXECUTION_PROVIDER])
    try:
        custom_session = ort.InferenceSession(
            str(custom_model),
            providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
        )
    except Exception as exc:  # pragma: no cover - depends on the locally installed ORT wheel
        if "VulkanResidualAddLayerNorm" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanResidualAddLayerNorm yet")
        raise

    assert VULKAN_EXECUTION_PROVIDER in custom_session.get_providers()
    expected = reference_session.run(None, inputs)[0]
    actual = custom_session.run(None, inputs)[0]

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
