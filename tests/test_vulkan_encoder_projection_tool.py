from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(_TOOLS_DIR))
_TOOL_PATH = _TOOLS_DIR / "verify_vulkan_encoder_projection.py"
_SPEC = importlib.util.spec_from_file_location("verify_vulkan_encoder_projection", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
verify_vulkan_encoder_projection = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = verify_vulkan_encoder_projection
_SPEC.loader.exec_module(verify_vulkan_encoder_projection)

create_dynamic_projection_model = verify_vulkan_encoder_projection.create_dynamic_projection_model
deterministic_projection_inputs = verify_vulkan_encoder_projection.deterministic_projection_inputs
validate_projection_shapes = verify_vulkan_encoder_projection.validate_projection_shapes


def test_create_dynamic_projection_model_uses_symbolic_left_dims(tmp_path: Path) -> None:
    model_path = tmp_path / "projection.onnx"
    _inputs, weights = deterministic_projection_inputs((1, 2, 1024), (1024, 1024))

    create_dynamic_projection_model(model_path, (1, 2, 1024), weights)

    model = onnx.load(model_path)
    input_shape = model.graph.input[0].type.tensor_type.shape.dim
    assert input_shape[0].dim_param == "batch"
    assert input_shape[1].dim_param == "frames"
    assert input_shape[2].dim_value == 1024
    assert model.graph.initializer[0].name == "projection_weight"
    assert tuple(model.graph.initializer[0].dims) == (1024, 1024)


def test_projection_inputs_are_deterministic() -> None:
    first_inputs, first_weights = deterministic_projection_inputs((1, 2, 1024), (1024, 1024))
    second_inputs, second_weights = deterministic_projection_inputs((1, 2, 1024), (1024, 1024))

    np.testing.assert_array_equal(first_inputs["a"], second_inputs["a"])
    np.testing.assert_array_equal(first_weights, second_weights)


def test_validate_projection_shapes_rejects_mismatched_k() -> None:
    with pytest.raises(SystemExit, match="incompatible projection shapes"):
        validate_projection_shapes((1, 2, 1024), (4096, 1024))
