from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "verify_vulkan_encoder_assignment.py"
_SPEC = importlib.util.spec_from_file_location("verify_vulkan_encoder_assignment", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
verify_vulkan_encoder_assignment = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = verify_vulkan_encoder_assignment
_SPEC.loader.exec_module(verify_vulkan_encoder_assignment)

CPU_EXECUTION_PROVIDER = verify_vulkan_encoder_assignment.CPU_EXECUTION_PROVIDER
VULKAN_EXECUTION_PROVIDER = verify_vulkan_encoder_assignment.VULKAN_EXECUTION_PROVIDER
KernelEvent = verify_vulkan_encoder_assignment.KernelEvent
create_encoder_inputs = verify_vulkan_encoder_assignment.create_encoder_inputs
parse_kernel_events = verify_vulkan_encoder_assignment.parse_kernel_events
summarize_assignment = verify_vulkan_encoder_assignment.summarize_assignment
validate_assignment_requirements = verify_vulkan_encoder_assignment.validate_assignment_requirements


def _write_assignment_fixture(path: Path) -> None:
    projection_weight = numpy_helper.from_array(np.ones((1024, 1024), dtype=np.float32), name="projection.weight")
    graph = helper.make_graph(
        nodes=[
            helper.make_node("MatMul", ["projection_in", "projection.weight"], ["projection_out"], name="Projection"),
            helper.make_node("Add", ["residual", "projection_out"], ["added"], name="ProjectionAdd"),
            helper.make_node("MatMul", ["attention_lhs", "attention_rhs"], ["attention_out"], name="Attention"),
        ],
        name="assignment_fixture",
        inputs=[
            helper.make_tensor_value_info("projection_in", TensorProto.FLOAT, [1, 2, 1024]),
            helper.make_tensor_value_info("residual", TensorProto.FLOAT, [1, 2, 1024]),
            helper.make_tensor_value_info("attention_lhs", TensorProto.FLOAT, [1, 2, 1024]),
            helper.make_tensor_value_info("attention_rhs", TensorProto.FLOAT, [1024, 1024]),
        ],
        outputs=[
            helper.make_tensor_value_info("added", TensorProto.FLOAT, [1, 2, 1024]),
            helper.make_tensor_value_info("attention_out", TensorProto.FLOAT, [1, 2, 1024]),
        ],
        initializer=[projection_weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def test_create_encoder_inputs_are_deterministic() -> None:
    first = create_encoder_inputs(batch=1, frames=8)
    second = create_encoder_inputs(batch=1, frames=8)

    assert first["audio_signal"].shape == (1, 128, 8)
    assert first["length"].tolist() == [8]
    np.testing.assert_array_equal(first["audio_signal"], second["audio_signal"])
    np.testing.assert_array_equal(first["length"], second["length"])


def test_create_encoder_inputs_rejects_invalid_dims() -> None:
    with pytest.raises(SystemExit, match="must be positive"):
        create_encoder_inputs(batch=0, frames=8)


def test_parse_kernel_events_extracts_provider_and_op(tmp_path: Path) -> None:
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            [
                {
                    "name": "/layers.0/feed_forward1/linear1/MatMul_kernel_time",
                    "dur": 17,
                    "args": {
                        "op_name": "MatMul",
                        "provider": VULKAN_EXECUTION_PROVIDER,
                        "node_index": "123",
                    },
                },
                {
                    "name": "/layers.0/feed_forward1/linear1/Add_kernel_time",
                    "args": {"op_name": "Add", "provider": CPU_EXECUTION_PROVIDER},
                },
                {
                    "name": "/layers.0/feed_forward1/linear1/MatMul_fence_before",
                    "args": {"op_name": "MatMul", "provider": CPU_EXECUTION_PROVIDER},
                },
            ]
        )
    )

    events = parse_kernel_events(profile_path)

    assert events == (
        KernelEvent(
            name="/layers.0/feed_forward1/linear1/MatMul_kernel_time",
            op_name="MatMul",
            provider=VULKAN_EXECUTION_PROVIDER,
            node_index="123",
            duration_us=17,
        ),
        KernelEvent(
            name="/layers.0/feed_forward1/linear1/Add_kernel_time",
            op_name="Add",
            provider=CPU_EXECUTION_PROVIDER,
            node_index=None,
            duration_us=None,
        ),
    )


def test_summarize_assignment_counts_matmul_providers(tmp_path: Path) -> None:
    model_path = tmp_path / "encoder-model.onnx"
    _write_assignment_fixture(model_path)
    events = (
        KernelEvent("Projection_kernel_time", "MatMul", VULKAN_EXECUTION_PROVIDER, "0", 10),
        KernelEvent("ProjectionAdd_kernel_time", "Add", CPU_EXECUTION_PROVIDER, "1", 3),
        KernelEvent("Attention_kernel_time", "MatMul", CPU_EXECUTION_PROVIDER, "2", 12),
    )

    report = summarize_assignment(
        provider=VULKAN_EXECUTION_PROVIDER,
        model_path=model_path,
        batch=1,
        frames=16,
        session_providers=(VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER),
        outputs=[np.zeros((1, 1024, 4), dtype=np.float32), np.array([4], dtype=np.int64)],
        kernel_events=events,
        profile_path=None,
    )

    assert report.total_kernel_events == 3
    assert report.matmul_kernel_events == 2
    assert report.matmul_provider_counts == {CPU_EXECUTION_PROVIDER: 1, VULKAN_EXECUTION_PROVIDER: 1}
    assert report.provider_matmul_events == 1
    assert report.cpu_matmul_events == 1
    assert report.provider_matmul_observed is True
    assert report.projection_matmul_nodes == 1
    assert report.projection_consumer_op_counts == {"Add": 1}
    assert report.projection_consumer_provider_counts == {f"Add:{CPU_EXECUTION_PROVIDER}": 1}
    assert report.output_shapes == ((1, 1024, 4), (1,))


def test_validate_assignment_requirements_requires_all_projection_matmuls(tmp_path: Path) -> None:
    model_path = tmp_path / "encoder-model.onnx"
    _write_assignment_fixture(model_path)
    report = summarize_assignment(
        provider=VULKAN_EXECUTION_PROVIDER,
        model_path=model_path,
        batch=1,
        frames=16,
        session_providers=(VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER),
        outputs=[np.zeros((1, 1024, 4), dtype=np.float32), np.array([4], dtype=np.int64)],
        kernel_events=(KernelEvent("Attention_kernel_time", "MatMul", CPU_EXECUTION_PROVIDER, "2", 12),),
        profile_path=None,
    )

    with pytest.raises(SystemExit, match="expected all 1 audited projection MatMuls"):
        validate_assignment_requirements(
            report,
            min_provider_matmuls=0,
            require_all_projection_matmuls=True,
            allow_no_provider_matmul=False,
        )


def test_validate_assignment_requirements_allows_cpu_provider(tmp_path: Path) -> None:
    model_path = tmp_path / "encoder-model.onnx"
    _write_assignment_fixture(model_path)
    report = summarize_assignment(
        provider=CPU_EXECUTION_PROVIDER,
        model_path=model_path,
        batch=1,
        frames=16,
        session_providers=(CPU_EXECUTION_PROVIDER,),
        outputs=[np.zeros((1, 1024, 4), dtype=np.float32)],
        kernel_events=(),
        profile_path=None,
    )

    validate_assignment_requirements(
        report,
        min_provider_matmuls=1,
        require_all_projection_matmuls=True,
        allow_no_provider_matmul=False,
    )
