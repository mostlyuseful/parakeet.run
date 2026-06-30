from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

_TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "audit_vulkan_encoder_partition.py"
_SPEC = importlib.util.spec_from_file_location("audit_vulkan_encoder_partition", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
audit_vulkan_encoder_partition = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit_vulkan_encoder_partition
_SPEC.loader.exec_module(audit_vulkan_encoder_partition)

audit_encoder_model = audit_vulkan_encoder_partition.audit_encoder_model


def _write_encoder_fixture(path: Path) -> None:
    projection_weight = numpy_helper.from_array(np.ones((1024, 1024), dtype=np.float32), name="projection.weight")
    attention_rhs = helper.make_tensor_value_info("attention_rhs", TensorProto.FLOAT, [1, 4, 8, 32])

    graph = helper.make_graph(
        nodes=[
            helper.make_node(
                "MatMul",
                ["projection_in", "projection.weight"],
                ["projection_out"],
                name="/layers.0/self_attn/linear_q/MatMul",
            ),
            helper.make_node("Add", ["projection_out", "bias"], ["biased"], name="/layers.0/self_attn/linear_q/Add"),
            helper.make_node(
                "MatMul", ["attention_lhs", "attention_rhs"], ["attention_out"], name="/layers.0/self_attn/MatMul"
            ),
        ],
        name="encoder_partition_fixture",
        inputs=[
            helper.make_tensor_value_info("projection_in", TensorProto.FLOAT, [1, 32, 1024]),
            helper.make_tensor_value_info("bias", TensorProto.FLOAT, [1, 32, 1024]),
            helper.make_tensor_value_info("attention_lhs", TensorProto.FLOAT, [1, 4, 32, 8]),
            attention_rhs,
        ],
        outputs=[
            helper.make_tensor_value_info("biased", TensorProto.FLOAT, [1, 32, 1024]),
            helper.make_tensor_value_info("attention_out", TensorProto.FLOAT, [1, 4, 32, 32]),
        ],
        initializer=[projection_weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def test_audit_encoder_model_identifies_static_projection_candidate(tmp_path: Path) -> None:
    model_path = tmp_path / "encoder-model.onnx"
    _write_encoder_fixture(model_path)

    audit = audit_encoder_model(model_path)

    assert audit.total_matmul_nodes == 2
    assert audit.initializer_backed_matmul_nodes == 1
    assert audit.current_static_claimable_matmul_nodes == 1
    assert audit.dynamic_projection_candidate_nodes == 0
    assert audit.vulkan_projection_capability_nodes == 1
    assert audit.rhs_shape_counts == {"[1024, 1024]": 1}
    assert audit.projection_kind_counts["self_attn/linear_q"] == 1
    assert audit.consumer_op_counts["Add"] == 1

    projection = next(candidate for candidate in audit.candidates if candidate.right_initializer)
    assert projection.current_static_claimable is True
    assert projection.consumer_ops == ("Add",)


def test_audit_encoder_model_flags_dynamic_projection_gap(tmp_path: Path) -> None:
    model_path = tmp_path / "encoder-model.onnx"
    _write_encoder_fixture(model_path)

    # Remove the left-hand static shape to mimic the real exported encoder where
    # MatMul intermediate value_info shapes are absent/dynamic.
    model = onnx.load(model_path)
    del model.graph.input[0].type.tensor_type.shape.dim[:]
    onnx.save(model, model_path)

    audit = audit_encoder_model(model_path)

    assert audit.current_static_claimable_matmul_nodes == 0
    assert audit.dynamic_projection_candidate_nodes == 1
    assert audit.vulkan_projection_capability_nodes == 1
    assert "dynamic-left provider increment" in audit.recommended_next_partition
