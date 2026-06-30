from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest

from parakeet_run.vulkan_verify import extract_profile_kernel_providers

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(_TOOLS_DIR))
_TOOL_PATH = _TOOLS_DIR / "verify_vulkan_projection_fusion.py"
_SPEC = importlib.util.spec_from_file_location("verify_vulkan_projection_fusion", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
verify_vulkan_projection_fusion = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = verify_vulkan_projection_fusion
_SPEC.loader.exec_module(verify_vulkan_projection_fusion)

CPU_EXECUTION_PROVIDER = verify_vulkan_projection_fusion.CPU_EXECUTION_PROVIDER
create_projection_fusion_model = verify_vulkan_projection_fusion.create_projection_fusion_model
default_side_shape = verify_vulkan_projection_fusion.default_side_shape
deterministic_projection_fusion_data = verify_vulkan_projection_fusion.deterministic_projection_fusion_data
validate_projection_fusion_shapes = verify_vulkan_projection_fusion.validate_projection_fusion_shapes
verify_projection_fusion = verify_vulkan_projection_fusion.verify_projection_fusion


def test_create_projection_fusion_model_add_bias_uses_symbolic_left_dims(tmp_path: Path) -> None:
    model_path = tmp_path / "projection_fusion_add.onnx"
    inputs, weights, bias = deterministic_projection_fusion_data(
        pattern="add-bias", a_shape=(1, 2, 1024), b_shape=(1024, 1024), side_shape=(1024,)
    )

    create_projection_fusion_model(
        path=model_path,
        pattern="add-bias",
        a_shape=inputs["a"].shape,
        b_weights=weights,
        side_values=bias,
    )

    model = onnx.load(model_path)
    assert [node.op_type for node in model.graph.node] == ["MatMul", "Add"]
    input_shape = model.graph.input[0].type.tensor_type.shape.dim
    assert input_shape[0].dim_param == "batch"
    assert input_shape[1].dim_param == "frames"
    assert input_shape[2].dim_value == 1024
    assert [initializer.name for initializer in model.graph.initializer] == ["projection_weight", "projection_bias"]


def test_create_projection_fusion_model_custom_op_uses_ms_domain(tmp_path: Path) -> None:
    model_path = tmp_path / "projection_fusion_fused_add.onnx"
    inputs, weights, bias = deterministic_projection_fusion_data(
        pattern="add-bias", a_shape=(1, 2, 1024), b_shape=(1024, 1024), side_shape=(1024,)
    )

    create_projection_fusion_model(
        path=model_path,
        pattern="add-bias",
        a_shape=inputs["a"].shape,
        b_weights=weights,
        side_values=bias,
        fused_custom_op=True,
    )

    model = onnx.load(model_path)
    assert [node.op_type for node in model.graph.node] == ["VulkanProjectionFusedAdd"]
    assert model.graph.node[0].domain == "com.microsoft"
    assert {opset.domain: opset.version for opset in model.opset_import}["com.microsoft"] == 1


def test_projection_fusion_inputs_are_deterministic() -> None:
    first_inputs, first_weights, first_side = deterministic_projection_fusion_data(
        pattern="mul-same-shape", a_shape=(1, 2, 1024), b_shape=(1024, 4096), side_shape=(1, 2, 4096)
    )
    second_inputs, second_weights, second_side = deterministic_projection_fusion_data(
        pattern="mul-same-shape", a_shape=(1, 2, 1024), b_shape=(1024, 4096), side_shape=(1, 2, 4096)
    )

    np.testing.assert_array_equal(first_inputs["a"], second_inputs["a"])
    np.testing.assert_array_equal(first_inputs["side"], second_inputs["side"])
    np.testing.assert_array_equal(first_weights, second_weights)
    np.testing.assert_array_equal(first_side, second_side)


def test_validate_projection_fusion_shapes_rejects_bad_side_shape() -> None:
    with pytest.raises(SystemExit, match="add-bias side shape"):
        validate_projection_fusion_shapes(
            pattern="add-bias", a_shape=(1, 2, 1024), b_shape=(1024, 1024), side_shape=(1, 2, 1024)
        )


def test_default_side_shape_matches_pattern() -> None:
    assert default_side_shape("add-bias", (1, 2, 1024), (1024, 1024)) == (1024,)
    assert default_side_shape("mul-same-shape", (1, 2, 1024), (1024, 4096)) == (1, 2, 4096)


def test_extract_profile_kernel_providers_filters_requested_ops(tmp_path: Path) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        """
        [
          {"name": "ProjectionFusion_MatMul_kernel_time", "args": {"provider": "VulkanExecutionProvider"}},
          {"name": "ProjectionFusion_Add_kernel_time", "args": {"provider": "CPUExecutionProvider"}},
          {"name": "ProjectionFusion_Mul_fence_before", "args": {"provider": "CPUExecutionProvider"}},
          {"name": "VulkanProjectionFusedAdd_kernel_time", "args": {"provider": "VulkanExecutionProvider"}}
        ]
        """
    )

    assert extract_profile_kernel_providers(profile_path, {"MatMul"}) == ("VulkanExecutionProvider",)
    assert extract_profile_kernel_providers(profile_path, {"Add", "Mul"}) == ("CPUExecutionProvider",)
    assert extract_profile_kernel_providers(profile_path, {"VulkanProjectionFusedAdd"}) == ("VulkanExecutionProvider",)


def test_verify_projection_fusion_runs_add_bias_on_cpu(tmp_path: Path) -> None:
    model_path = tmp_path / "projection_fusion_add.onnx"

    result = verify_projection_fusion(
        provider=CPU_EXECUTION_PROVIDER,
        model_path=model_path,
        pattern="add-bias",
        a_shape=(1, 2, 1024),
        b_shape=(1024, 1024),
        side_shape=(1024,),
        rtol=1e-5,
        atol=1e-5,
        require_provider_matmul=False,
        require_provider_elementwise=False,
    )

    assert result.max_abs_error == pytest.approx(0.0)
    assert result.cpu_session_providers == (CPU_EXECUTION_PROVIDER,)
    assert CPU_EXECUTION_PROVIDER in result.matmul_kernel_providers
    assert CPU_EXECUTION_PROVIDER in result.elementwise_kernel_providers
