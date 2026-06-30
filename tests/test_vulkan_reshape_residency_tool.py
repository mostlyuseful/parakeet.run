from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "verify_vulkan_reshape_residency.py"
_SPEC = importlib.util.spec_from_file_location("verify_vulkan_reshape_residency", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
verify_vulkan_reshape_residency = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = verify_vulkan_reshape_residency
_SPEC.loader.exec_module(verify_vulkan_reshape_residency)

create_reshape_residency_model = verify_vulkan_reshape_residency.create_reshape_residency_model
deterministic_input = verify_vulkan_reshape_residency.deterministic_input
validate_report = verify_vulkan_reshape_residency._validate_reshape_residency_report


def test_create_reshape_residency_model(tmp_path: Path) -> None:
    import onnx

    model_path = tmp_path / "reshape_residency.onnx"
    create_reshape_residency_model(model_path)

    model = onnx.load(model_path)
    onnx.checker.check_model(model)
    assert [node.op_type for node in model.graph.node] == ["MatMul", "Reshape", "MatMul"]
    assert [initializer.name for initializer in model.graph.initializer] == ["b0", "b1", "reshape_shape"]


def test_deterministic_input_shape() -> None:
    inputs = deterministic_input()

    assert set(inputs) == {"a"}
    assert inputs["a"].shape == (1, 2, 1024)
    assert inputs["a"].dtype == "float32"


def test_validate_reshape_residency_report_accepts_graph_output_only_materialization() -> None:
    validated = validate_report(
        {
            "op_counts": {"MatMul": 2, "Reshape": 1},
            "host_copy_counts": {"MatMul": 1},
            "resident_propagation_counts": {"Reshape": 1},
            "resident_input_counts": {"Reshape": 1, "MatMul": 1},
            "deferred_wait_counts": {},
            "materialization_reason_counts": {"graph_output_or_cpu_boundary": 1},
            "cache_invalidation_reason_counts": {"graph_output_or_cpu_boundary": 1},
        }
    )

    assert validated["host_copy_counts"] == {"MatMul": 1}
    assert validated["resident_propagation_counts"] == {"Reshape": 1}
    assert validated["resident_input_counts"] == {"Reshape": 1, "MatMul": 1}
    assert validated["materialization_reason_counts"] == {"graph_output_or_cpu_boundary": 1}
    assert validated["cache_invalidation_reason_counts"] == {"graph_output_or_cpu_boundary": 1}
    assert validated["materialization_only_at_graph_output"] is True


def test_validate_reshape_residency_report_rejects_extra_cpu_boundary() -> None:
    try:
        validate_report(
            {
                "op_counts": {"MatMul": 2, "Reshape": 1},
                "host_copy_counts": {"MatMul": 1, "Reshape": 1},
                "resident_propagation_counts": {"Reshape": 1},
                "resident_input_counts": {"Reshape": 1},
                "deferred_wait_counts": {},
                "materialization_reason_counts": {
                    "graph_output_or_cpu_boundary": 1,
                    "reshape_cpu_boundary_copy": 1,
                },
                "cache_invalidation_reason_counts": {
                    "graph_output_or_cpu_boundary": 1,
                    "reshape_cpu_boundary_copy": 1,
                },
            }
        )
    except SystemExit as exc:
        assert "expected Reshape to avoid host copies" in str(exc)
    else:
        raise AssertionError("expected extra CPU boundary materialization to fail validation")
