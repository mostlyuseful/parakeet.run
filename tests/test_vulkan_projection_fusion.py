from __future__ import annotations

from pathlib import Path

import pytest

from parakeet_run.vulkan_projection_fusion import (
    ProjectionElementwiseFusionPattern,
    audit_projection_elementwise_fusion,
    projection_elementwise_fusion_report_to_markdown,
    rewrite_projection_elementwise_fusion_model,
    rewrite_projection_multi_output_mul_fusion_model,
    summarize_projection_elementwise_fusion,
)


def test_summarize_projection_elementwise_fusion_selects_fused_custom_kernel_strategy() -> None:
    report = summarize_projection_elementwise_fusion(
        [
            ProjectionElementwiseFusionPattern(
                matmul_node="mm0",
                consumer_node="add0",
                consumer_op="Add",
                matmul_output="mm_out",
                fused_output="add_out",
                matmul_lhs_shape=("batch", "time", 1024),
                matmul_rhs_shape=(1024, 1024),
                matmul_output_shape=("batch", "time", 1024),
                consumer_other_input="bias",
                consumer_other_input_kind="initializer",
                consumer_other_shape=(1024,),
                consumer_other_dtype="FLOAT",
                matmul_output_consumer_count=1,
                broadcast="trailing-broadcast",
                safe_fusion_candidate=True,
                reason="candidate",
                consumer_other_constant_kind="output_channel_vector",
            ),
            ProjectionElementwiseFusionPattern(
                matmul_node="mm1",
                consumer_node="mul0",
                consumer_op="Mul",
                matmul_output="mm1_out",
                fused_output="mul_out",
                matmul_lhs_shape=("batch", "time", 1024),
                matmul_rhs_shape=(1024, 4096),
                matmul_output_shape=("batch", "time", 4096),
                consumer_other_input="gate",
                consumer_other_input_kind="intermediate",
                consumer_other_shape=("batch", "time", 4096),
                consumer_other_dtype="FLOAT",
                matmul_output_consumer_count=1,
                broadcast="same-shape",
                safe_fusion_candidate=True,
                reason="candidate",
                consumer_other_constant_kind="output_channel_vector",
            ),
        ]
    )

    assert report["total_patterns"] == 2
    assert report["safe_fusion_candidates"] == 2
    assert report["consumer_op_counts"] == {"Add": 1, "Mul": 1}
    assert report["safe_consumer_op_counts"] == {"Add": 1, "Mul": 1}
    assert report["constant_fold_candidate_counts"] == {
        "Add:constant-bias-remains-plain-Add-or-opt-in-fusion": 1,
        "Mul:output-channel-vector-fold-into-MatMul": 1,
    }
    assert report["decision"]["selected_strategy"] == "narrow fused custom kernel path guarded by an ORT graph rewrite"


def test_projection_elementwise_fusion_markdown_includes_shapes_and_decision() -> None:
    report = summarize_projection_elementwise_fusion(
        [
            ProjectionElementwiseFusionPattern(
                matmul_node="mm0",
                consumer_node="add0",
                consumer_op="Add",
                matmul_output="mm_out",
                fused_output="add_out",
                matmul_lhs_shape=("batch", "time", 1024),
                matmul_rhs_shape=(1024, 1024),
                matmul_output_shape=("batch", "time", 1024),
                consumer_other_input="bias",
                consumer_other_input_kind="initializer",
                consumer_other_shape=(1024,),
                consumer_other_dtype="FLOAT",
                matmul_output_consumer_count=1,
                broadcast="trailing-broadcast",
                safe_fusion_candidate=True,
                reason="candidate",
                consumer_other_constant_kind="output_channel_vector",
            )
        ]
    )

    markdown = projection_elementwise_fusion_report_to_markdown(report)

    assert "Vulkan projection elementwise fusion audit" in markdown
    assert "[1024, 1024]" in markdown
    assert "trailing-broadcast" in markdown
    assert "Constant fold policy" in markdown
    assert "Add:constant-bias-remains-plain-Add-or-opt-in-fusion" in markdown
    assert "Selected strategy" in markdown


def _write_synthetic_add_model(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    lhs = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", "time", 1024])
    matmul_out = helper.make_tensor_value_info("MM", TensorProto.FLOAT, ["batch", "time", 1024])
    add_out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", "time", 1024])
    rhs = TensorProto()
    rhs.name = "W"
    rhs.data_type = TensorProto.FLOAT
    rhs.dims.extend([1024, 1024])
    bias = TensorProto()
    bias.name = "B"
    bias.data_type = TensorProto.FLOAT
    bias.dims.extend([1024])
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "W"], ["MM"], name="ProjectionMatMul"),
            helper.make_node("Add", ["MM", "B"], ["Y"], name="ProjectionAdd"),
        ],
        "fusion-test",
        [lhs],
        [add_out],
        initializer=[rhs, bias],
        value_info=[matmul_out],
    )
    model_path = tmp_path / "encoder-model.onnx"
    onnx.save(helper.make_model(graph), model_path)
    return model_path


def test_audit_projection_elementwise_fusion_on_synthetic_model(tmp_path: Path) -> None:
    model_path = _write_synthetic_add_model(tmp_path)

    patterns = audit_projection_elementwise_fusion(model_path)

    assert len(patterns) == 1
    assert patterns[0].consumer_op == "Add"
    assert patterns[0].consumer_other_shape == (1024,)
    assert patterns[0].broadcast == "trailing-broadcast"
    assert patterns[0].consumer_other_constant_kind == "output_channel_vector"
    assert patterns[0].safe_fusion_candidate is True


def _write_synthetic_constant_mul_model(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    lhs = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", "time", 1024])
    matmul_out = helper.make_tensor_value_info("MM", TensorProto.FLOAT, ["batch", "time", 1024])
    mul_out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", "time", 1024])
    rhs = numpy_helper.from_array(np.ones((1024, 1024), dtype=np.float32), name="W")
    scalar = helper.make_node(
        "Constant",
        [],
        ["half"],
        name="HalfScale",
        value=numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="half_value"),
    )
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "W"], ["MM"], name="ProjectionMatMul"),
            scalar,
            helper.make_node("Mul", ["MM", "half"], ["Y"], name="ProjectionMul"),
        ],
        "constant-mul-fold-test",
        [lhs],
        [mul_out],
        initializer=[rhs],
        value_info=[matmul_out],
    )
    model_path = tmp_path / "encoder-model.onnx"
    onnx.save(helper.make_model(graph), model_path)
    return model_path


def _write_synthetic_constant_vector_mul_model(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    lhs = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", "time", 1024])
    matmul_out = helper.make_tensor_value_info("MM", TensorProto.FLOAT, ["batch", "time", 1024])
    mul_out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", "time", 1024])
    rhs = numpy_helper.from_array(np.ones((1024, 1024), dtype=np.float32), name="W")
    scale = numpy_helper.from_array(np.linspace(0.5, 1.5, 1024, dtype=np.float32), name="scale")
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "W"], ["MM"], name="ProjectionMatMul"),
            helper.make_node("Mul", ["MM", "scale"], ["Y"], name="ProjectionMul"),
        ],
        "constant-vector-mul-fold-test",
        [lhs],
        [mul_out],
        initializer=[rhs, scale],
        value_info=[matmul_out],
    )
    model_path = tmp_path / "encoder-model.onnx"
    onnx.save(helper.make_model(graph), model_path)
    return model_path


def _write_synthetic_dynamic_mul_model(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    lhs = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", "time", 1024])
    side = helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1024])
    matmul_out = helper.make_tensor_value_info("MM", TensorProto.FLOAT, ["batch", "time", 1024])
    mul_out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", "time", 1024])
    rhs = numpy_helper.from_array(np.ones((1024, 1024), dtype=np.float32), name="W")
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "W"], ["MM"], name="ProjectionMatMul"),
            helper.make_node("Mul", ["MM", "scale"], ["Y"], name="ProjectionMul"),
        ],
        "dynamic-mul-skip-test",
        [lhs, side],
        [mul_out],
        initializer=[rhs],
        value_info=[matmul_out],
    )
    model_path = tmp_path / "encoder-model.onnx"
    onnx.save(helper.make_model(graph), model_path)
    return model_path


def _write_synthetic_multi_consumer_mul_model(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    lhs = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", "time", 1024])
    matmul_out = helper.make_tensor_value_info("MM", TensorProto.FLOAT, ["batch", "time", 4096])
    side = helper.make_tensor_value_info("S", TensorProto.FLOAT, ["batch", "time", 4096])
    mul_out = helper.make_tensor_value_info("MUL", TensorProto.FLOAT, ["batch", "time", 4096])
    add_out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", "time", 4096])
    rhs = TensorProto()
    rhs.name = "W"
    rhs.data_type = TensorProto.FLOAT
    rhs.dims.extend([1024, 4096])
    bias = TensorProto()
    bias.name = "B"
    bias.data_type = TensorProto.FLOAT
    bias.dims.extend([4096])
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "W"], ["MM"], name="ProjectionMatMul"),
            helper.make_node("Sigmoid", ["MM"], ["SIGMOID"], name="ProjectionSigmoid"),
            helper.make_node("Mul", ["MM", "SIGMOID"], ["MUL"], name="ProjectionMul"),
            helper.make_node("Add", ["MM", "B"], ["Y"], name="OtherConsumer"),
        ],
        "multi-consumer-fusion-test",
        [lhs, side],
        [mul_out, add_out],
        initializer=[rhs, bias],
        value_info=[matmul_out],
    )
    model_path = tmp_path / "encoder-model.onnx"
    onnx.save(helper.make_model(graph), model_path)
    return model_path


def test_rewrite_projection_elementwise_fusion_model_replaces_safe_pattern(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    input_path = _write_synthetic_add_model(tmp_path)
    output_path = tmp_path / "rewritten.onnx"

    result = rewrite_projection_elementwise_fusion_model(input_path, output_path)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"Add": 1}
    model = onnx.load(output_path)
    assert [node.op_type for node in model.graph.node] == ["VulkanProjectionFusedAdd"]
    assert model.graph.node[0].domain == "com.microsoft"
    assert list(model.graph.node[0].input) == ["X", "W", "B"]
    assert list(model.graph.node[0].output) == ["Y"]
    assert "MM" not in {value_info.name for value_info in model.graph.value_info}
    assert {opset.domain: opset.version for opset in model.opset_import}["com.microsoft"] == 1


def test_rewrite_projection_elementwise_fusion_model_folds_constant_scalar_mul(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    input_path = _write_synthetic_constant_mul_model(tmp_path)
    output_path = tmp_path / "rewritten-constant-mul.onnx"

    result = rewrite_projection_elementwise_fusion_model(input_path, output_path)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"MulFoldedIntoMatMul": 1}
    model = onnx.load(output_path)
    op_types = [node.op_type for node in model.graph.node]
    assert op_types == ["Constant", "Mul", "MatMul"]
    assert all(node.op_type != "VulkanProjectionFusedMul" for node in model.graph.node)
    assert list(model.graph.node[-1].output) == ["Y"]
    assert "MM" not in {value_info.name for value_info in model.graph.value_info}


def test_rewrite_projection_elementwise_fusion_model_folds_constant_vector_mul(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    input_path = _write_synthetic_constant_vector_mul_model(tmp_path)
    output_path = tmp_path / "rewritten-constant-vector-mul.onnx"

    result = rewrite_projection_elementwise_fusion_model(input_path, output_path)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"MulVectorFoldedIntoMatMul": 1}
    model = onnx.load(output_path)
    op_types = [node.op_type for node in model.graph.node]
    assert op_types == ["Mul", "MatMul"]
    assert list(model.graph.node[0].input) == ["W", "scale"]
    assert list(model.graph.node[-1].output) == ["Y"]
    assert all(node.op_type != "VulkanProjectionFusedMul" for node in model.graph.node)
    assert "MM" not in {value_info.name for value_info in model.graph.value_info}


def test_rewrite_projection_elementwise_fusion_model_skips_dynamic_mul_when_disabled(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    input_path = _write_synthetic_dynamic_mul_model(tmp_path)
    output_path = tmp_path / "rewritten-dynamic-mul.onnx"

    result = rewrite_projection_elementwise_fusion_model(input_path, output_path, fuse_dynamic_mul=False)

    assert result.rewritten_nodes == 0
    assert result.skipped_reasons == {
        "safe Mul side input is not foldable constant; dynamic VulkanProjectionFusedMul disabled": 1
    }
    model = onnx.load(output_path)
    assert [node.op_type for node in model.graph.node] == ["MatMul", "Mul"]


def test_rewrite_projection_multi_output_mul_fusion_model_preserves_matmul_output(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    input_path = _write_synthetic_multi_consumer_mul_model(tmp_path)
    output_path = tmp_path / "rewritten-multi.onnx"

    result = rewrite_projection_multi_output_mul_fusion_model(input_path, output_path)

    assert result.rewritten_nodes == 1
    assert result.rewritten_op_counts == {"Mul": 1}
    model = onnx.load(output_path)
    assert [node.op_type for node in model.graph.node] == ["VulkanProjectionFusedSiluKeepMatMul", "Add"]
    fused_node = model.graph.node[0]
    assert fused_node.domain == "com.microsoft"
    assert list(fused_node.input) == ["X", "W"]
    assert list(fused_node.output) == ["MM", "MUL"]
    assert list(model.graph.node[1].input) == ["MM", "B"]
    assert {opset.domain: opset.version for opset in model.opset_import}["com.microsoft"] == 1
