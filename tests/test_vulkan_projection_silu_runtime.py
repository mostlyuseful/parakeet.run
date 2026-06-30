from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"
CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"


def _vulkan_execution_provider_available() -> bool:
    ort = pytest.importorskip("onnxruntime")
    return VULKAN_EXECUTION_PROVIDER in ort.get_available_providers()


def _deterministic_inputs() -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(20260604)
    x = rng.normal(loc=0.0, scale=0.2, size=(1, 4, 1024)).astype(np.float32)
    weights = rng.normal(loc=0.0, scale=0.2, size=(1024, 4096)).astype(np.float32)
    return {"x": x}, weights


def _write_reference_model(path: Path, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("MatMul", ["x", "weights"], ["matmul_out"], name="ProjectionMatMul"),
                helper.make_node("Sigmoid", ["matmul_out"], ["sigmoid_out"], name="ProjectionSigmoid"),
                helper.make_node("Mul", ["matmul_out", "sigmoid_out"], ["silu_out"], name="ProjectionMul"),
            ],
            "projection-silu-reference",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024])],
            [
                helper.make_tensor_value_info("matmul_out", TensorProto.FLOAT, [1, 4, 4096]),
                helper.make_tensor_value_info("silu_out", TensorProto.FLOAT, [1, 4, 4096]),
            ],
            initializer=[numpy_helper.from_array(weights, name="weights")],
        ),
        opset_imports=[helper.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def _write_fused_model(path: Path, weights: np.ndarray) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "VulkanProjectionFusedSiluKeepMatMul",
                    ["x", "weights"],
                    ["matmul_out", "silu_out"],
                    name="VulkanProjectionFusedSiluKeepMatMul",
                    domain="com.microsoft",
                )
            ],
            "projection-silu-fused",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024])],
            [
                helper.make_tensor_value_info("matmul_out", TensorProto.FLOAT, [1, 4, 4096]),
                helper.make_tensor_value_info("silu_out", TensorProto.FLOAT, [1, 4, 4096]),
            ],
            initializer=[numpy_helper.from_array(weights, name="weights")],
        ),
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


@pytest.mark.skipif(
    not _vulkan_execution_provider_available(),
    reason="custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable",
)
def test_vulkan_projection_fused_silu_keep_matmul_matches_reference(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")

    inputs, weights = _deterministic_inputs()
    reference_model = tmp_path / "reference.onnx"
    fused_model = tmp_path / "fused.onnx"
    _write_reference_model(reference_model, weights)
    _write_fused_model(fused_model, weights)

    reference_session = ort.InferenceSession(str(reference_model), providers=[CPU_EXECUTION_PROVIDER])
    try:
        fused_session = ort.InferenceSession(
            str(fused_model),
            providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
        )
    except Exception as exc:  # pragma: no cover - depends on the locally installed ORT wheel
        if "VulkanProjectionFusedSiluKeepMatMul" in str(exc) and "not a registered" in str(exc):
            pytest.skip("installed Vulkan ORT wheel does not include VulkanProjectionFusedSiluKeepMatMul yet")
        raise

    expected = reference_session.run(None, inputs)
    actual = fused_session.run(None, inputs)

    np.testing.assert_allclose(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-5, atol=1e-5)
