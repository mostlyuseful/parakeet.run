from __future__ import annotations

from pathlib import Path

import pytest

from parakeet_run.vulkan_reshape_transpose_frontier import (
    ReshapeTransposeFrontierPattern,
    audit_reshape_transpose_frontier,
    reshape_transpose_frontier_report_to_markdown,
    rewrite_reshape_transpose_frontier_model,
    summarize_reshape_transpose_frontier,
)


def test_summarize_reshape_transpose_frontier_recommends_attention_layout_target() -> None:
    report = summarize_reshape_transpose_frontier(
        [
            ReshapeTransposeFrontierPattern(
                reshape_node="reshape0",
                transpose_node="transpose0",
                reshape_input="mm0",
                reshape_output="reshape_out",
                transpose_output="transpose_out",
                projection_matmul_node="mm_node",
                projection_rhs_shape=(1024, 1024),
                reshape_input_shape=("batch", "time", 1024),
                reshape_output_shape=("batch", "time", 8, 128),
                transpose_output_shape=("batch", 8, 128, "time"),
                reshape_shape_input="shape",
                reshape_shape_input_shape=(4,),
                transpose_perm=(0, 2, 3, 1),
                transpose_consumer_ops=("MatMul",),
                transpose_matmul_consumers=1,
                transpose_shape_consumers=0,
                layout_chain_candidate=True,
                reason="candidate",
            )
        ]
    )

    assert report["reshape_transpose_patterns"] == 1
    assert report["layout_chain_candidates"] == 1
    assert report["perm_counts"] == {"[0, 2, 3, 1]": 1}
    assert report["recommendation"]["target"] == "narrow Reshape->Transpose layout residency for attention inputs"


def test_reshape_transpose_frontier_markdown_includes_counts() -> None:
    report = summarize_reshape_transpose_frontier([])

    markdown = reshape_transpose_frontier_report_to_markdown(report)

    assert "Vulkan Reshape -> Transpose frontier audit" in markdown
    assert "reshape-transpose patterns" in markdown
    assert "Implementation scope" in markdown


def _write_synthetic_reshape_transpose_model(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    model_path = tmp_path / "encoder-model.onnx"
    weight = numpy_helper.from_array(__import__("numpy").zeros((1024, 1024), dtype="float32"), name="W")
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", "time", 1024])
    shape = helper.make_tensor_value_info("shape", TensorProto.INT64, [4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 8, 128, "time"])
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["X", "W"], ["MM"], name="ProjectionMatMul"),
            helper.make_node("Reshape", ["MM", "shape"], ["R"], name="ProjectionReshape"),
            helper.make_node("Transpose", ["R"], ["T"], name="ProjectionTranspose", perm=[0, 2, 3, 1]),
            helper.make_node("MatMul", ["T", "W"], ["Y"], name="AttentionMatMul"),
        ],
        "reshape-transpose-test",
        [x, shape],
        [y],
        initializer=[weight],
    )
    onnx.save(helper.make_model(graph), model_path)

    return model_path


def test_audit_reshape_transpose_frontier_on_synthetic_graph(tmp_path: Path) -> None:
    model_path = _write_synthetic_reshape_transpose_model(tmp_path)

    patterns = audit_reshape_transpose_frontier(model_path)

    assert len(patterns) == 1
    assert patterns[0].transpose_perm == (0, 2, 3, 1)
    assert patterns[0].transpose_matmul_consumers == 1
    assert patterns[0].layout_chain_candidate is True


def _write_synthetic_attention_layout_model(tmp_path: Path, *, with_shape_consumer: bool) -> Path:
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    projection_weight = numpy_helper.from_array(
        np.random.RandomState(2).randn(1024, 1024).astype(np.float32),
        name="projection_weight",
    )

    model_path = tmp_path / "encoder-model.onnx"
    projection = helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [1, 4, 1024])
    shape_input = helper.make_tensor_value_info("shape", TensorProto.INT64, [4])
    lhs_input = helper.make_tensor_value_info("lhs", TensorProto.FLOAT, [1, 8, 4, 128])
    attn_out = helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, [1, 8, 4, 4])
    outputs = [attn_out]
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node("Reshape", ["projection_output", "shape"], ["reshape_out"], name="ProjectionReshape"),
        helper.make_node(
            "Transpose",
            ["reshape_out"],
            ["transpose_out"],
            name="ProjectionTranspose",
            perm=[0, 2, 3, 1],
        ),
    ]
    if with_shape_consumer:
        shape_out = helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4])
        outputs.append(shape_out)
        nodes.extend(
            [
                helper.make_node("Shape", ["transpose_out"], ["transpose_shape"], name="TransposeShapeConsumer"),
                helper.make_node("Identity", ["transpose_shape"], ["shape_out"], name="ShapeSink"),
            ]
        )
    nodes.append(helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_out"], name="AttentionMatMul"))
    graph = helper.make_graph(nodes, "reshape-transpose-test", [projection, lhs_input, shape_input], outputs)
    graph.initializer.extend([projection_weight])
    onnx.save(helper.make_model(graph), model_path)
    return model_path


def test_rewrite_reshape_transpose_frontier_model_uses_attention_matmul_custom_op(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_path = _write_synthetic_attention_layout_model(tmp_path, with_shape_consumer=False)
    output_path = tmp_path / "rewritten.onnx"

    result = rewrite_reshape_transpose_frontier_model(model_path, output_path)

    assert result.rewritten_nodes == 1
    onnx.checker.check_model(output_path)
    model = onnx.load(output_path)
    fused = next(node for node in model.graph.node if node.op_type == "VulkanProjectionAttentionMatMul")
    assert fused.domain == "com.microsoft"
    assert list(fused.input) == ["lhs", "projection_output", "shape"]
    assert list(fused.output) == ["attn_out", "transpose_out_shape"]
    assert [(attr.name, list(attr.ints)) for attr in fused.attribute] == [("perm", [0, 2, 3, 1])]


def test_rewrite_reshape_transpose_frontier_model_preserves_shape_consumers(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_path = _write_synthetic_attention_layout_model(tmp_path, with_shape_consumer=True)

    output_path = tmp_path / "rewritten.onnx"
    result = rewrite_reshape_transpose_frontier_model(model_path, output_path)

    onnx.checker.check_model(output_path)
    model = onnx.load(output_path)
    node_types = [node.op_type for node in model.graph.node]
    assert "Shape" not in node_types
    fused = next(node for node in model.graph.node if node.op_type == "VulkanProjectionAttentionMatMul")
    assert list(fused.output)[1] == "transpose_out_shape"
    shape_sink = next(node for node in model.graph.node if node.name == "ShapeSink")
    assert list(shape_sink.input) == ["transpose_out_shape"]
    assert result.rewritten_nodes == 1


def _write_synthetic_attention_layout_output_transpose_model(tmp_path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    projection_weight = numpy_helper.from_array(
        np.random.RandomState(3).randn(1024, 1024).astype(np.float32),
        name="projection_weight",
    )
    model_path = tmp_path / "encoder-model.onnx"
    projection = helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [1, 4, 1024])
    shape_input = helper.make_tensor_value_info("shape", TensorProto.INT64, [4])
    lhs_input = helper.make_tensor_value_info("lhs", TensorProto.FLOAT, [1, 8, 4, 4])
    merged_out = helper.make_tensor_value_info("merged", TensorProto.FLOAT, [1, 4, 1024])
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node("Reshape", ["projection_output", "shape"], ["reshape_out"], name="ProjectionReshape"),
        helper.make_node(
            "Transpose",
            ["reshape_out"],
            ["transpose_out"],
            name="ProjectionTranspose",
            perm=[0, 2, 1, 3],
        ),
        helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_value"], name="AttentionValueMatMul"),
        helper.make_node(
            "Transpose", ["attn_value"], ["attn_value_transpose"], name="ValueTranspose", perm=[0, 2, 1, 3]
        ),
        helper.make_node(
            "Constant",
            [],
            ["minus_one"],
            name="MinusOne",
            value=numpy_helper.from_array(np.asarray([-1], dtype=np.int64)),
        ),
        helper.make_node(
            "Constant", [], ["hidden"], name="Hidden", value=numpy_helper.from_array(np.asarray([1024], dtype=np.int64))
        ),
        helper.make_node("Shape", ["transpose_out"], ["transpose_shape"], name="TransposeShapeConsumer"),
        helper.make_node(
            "Constant",
            [],
            ["batch_index"],
            name="BatchIndex",
            value=numpy_helper.from_array(np.asarray(0, dtype=np.int64)),
        ),
        helper.make_node("Gather", ["transpose_shape", "batch_index"], ["batch_dim"], name="BatchDimGather", axis=0),
        helper.make_node("Unsqueeze", ["batch_dim", "minus_one"], ["batch_dim_unsqueezed"], name="BatchDimUnsqueeze"),
        helper.make_node(
            "Concat", ["batch_dim_unsqueezed", "minus_one", "hidden"], ["merged_shape"], name="MergedShape", axis=0
        ),
        helper.make_node("Reshape", ["attn_value_transpose", "merged_shape"], ["merged"], name="ValueMerge"),
    ]
    graph = helper.make_graph(
        nodes, "reshape-transpose-output-test", [projection, lhs_input, shape_input], [merged_out]
    )
    graph.initializer.extend([projection_weight])
    onnx.save(helper.make_model(graph), model_path)
    return model_path


def test_rewrite_reshape_transpose_frontier_model_can_absorb_value_output_transpose(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    model_path = _write_synthetic_attention_layout_output_transpose_model(tmp_path)
    output_path = tmp_path / "rewritten-output.onnx"

    result = rewrite_reshape_transpose_frontier_model(model_path, output_path)

    onnx.checker.check_model(output_path)
    model = onnx.load(output_path)
    node_types = [node.op_type for node in model.graph.node]
    assert "Transpose" not in node_types
    fused = next(node for node in model.graph.node if node.op_type == "VulkanProjectionAttentionMatMul")
    attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in fused.attribute}
    assert attrs["perm"] == [0, 2, 1, 3]
    assert attrs["output_transpose"] == 1
    assert list(fused.output) == ["attn_value_transpose", "transpose_out_shape"]
    merge = next(node for node in model.graph.node if node.name == "ValueMerge")
    assert list(merge.input)[0] == "attn_value_transpose"
    assert result.rewritten_nodes == 1
