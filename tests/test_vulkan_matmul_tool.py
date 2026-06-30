from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "verify_vulkan_matmul.py"
_SPEC = importlib.util.spec_from_file_location("verify_vulkan_matmul", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
verify_vulkan_matmul = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = verify_vulkan_matmul
_SPEC.loader.exec_module(verify_vulkan_matmul)

CPU_EXECUTION_PROVIDER = verify_vulkan_matmul.CPU_EXECUTION_PROVIDER
create_matmul_model = verify_vulkan_matmul.create_matmul_model
deterministic_inputs = verify_vulkan_matmul.deterministic_inputs
extract_kernel_providers = verify_vulkan_matmul.extract_kernel_providers
verify_matmul = verify_vulkan_matmul.verify_matmul


def test_create_matmul_model_runs_on_cpu(tmp_path: Path) -> None:
    model_path = tmp_path / "matmul.onnx"
    a_shape = (2, 3)
    b_shape = (3, 4)

    create_matmul_model(model_path, a_shape, b_shape)
    result = verify_matmul(
        provider=CPU_EXECUTION_PROVIDER,
        model_path=model_path,
        shape_name="tiny",
        a_shape=a_shape,
        b_shape=b_shape,
        rtol=1e-5,
        atol=1e-5,
        require_provider_kernel=False,
    )

    assert result.max_abs_error == pytest.approx(0.0)
    assert result.cpu_session_providers == (CPU_EXECUTION_PROVIDER,)
    assert CPU_EXECUTION_PROVIDER in result.kernel_providers


def test_representative_inputs_are_deterministic() -> None:
    first = deterministic_inputs((1, 2, 3), (3, 4))
    second = deterministic_inputs((1, 2, 3), (3, 4))

    np.testing.assert_array_equal(first["a"], second["a"])
    np.testing.assert_array_equal(first["b"], second["b"])


def test_extract_kernel_providers_filters_matmul_kernel_events(tmp_path: Path) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            [
                {"name": "MatMul_fp32_kernel_time", "args": {"provider": "VulkanExecutionProvider"}},
                {"name": "Add_kernel_time", "args": {"provider": "CPUExecutionProvider"}},
                {"name": "MatMul_fp32_fence_before", "args": {"provider": "CPUExecutionProvider"}},
            ]
        )
    )

    assert extract_kernel_providers(profile_path) == ("VulkanExecutionProvider",)
