from __future__ import annotations

from pathlib import Path

import pytest

from parakeet_run.vulkan_residual_layernorm_fusion import (
    audit_residual_layernorm_fusion,
    summarize_residual_layernorm_fusion,
)


def _write_residual_layernorm_model(path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    import numpy as np
    from onnx import TensorProto, helper, numpy_helper

    scale = numpy_helper.from_array(np.ones((1024,), dtype=np.float32), name="ln_scale")
    bias = numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="ln_bias")
    bad_scale = numpy_helper.from_array(np.ones((512,), dtype=np.float32), name="bad_ln_scale")
    bad_bias = numpy_helper.from_array(np.zeros((512,), dtype=np.float32), name="bad_ln_bias")

    nodes = [
        helper.make_node("Add", ["terminal_a", "terminal_b"], ["terminal_add"], name="/layers.0/AddTerminal"),
        helper.make_node(
            "LayerNormalization",
            ["terminal_add", "ln_scale", "ln_bias"],
            ["terminal_ln"],
            name="/layers.0/TerminalLayerNorm",
            axis=-1,
            epsilon=1e-5,
        ),
        helper.make_node("Add", ["fanout_a", "fanout_b"], ["fanout_add"], name="/layers.1/AddFanout"),
        helper.make_node(
            "LayerNormalization",
            ["fanout_add", "ln_scale", "ln_bias"],
            ["fanout_ln"],
            name="/layers.1/FanoutLayerNorm",
            axis=-1,
            epsilon=1e-5,
        ),
        helper.make_node("Add", ["fanout_add", "terminal_ln"], ["fanout_next_add"], name="/layers.1/NextAdd"),
        helper.make_node("Add", ["bad_a", "bad_b"], ["bad_add"], name="/layers.2/AddBad"),
        helper.make_node(
            "LayerNormalization",
            ["bad_add", "bad_ln_scale", "bad_ln_bias"],
            ["bad_ln"],
            name="/layers.2/BadLayerNorm",
            axis=-1,
            epsilon=1e-5,
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "residual-layernorm-audit-test",
        [
            helper.make_tensor_value_info("terminal_a", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("terminal_b", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("fanout_a", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("fanout_b", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("bad_a", TensorProto.FLOAT, [1, 4, 512]),
            helper.make_tensor_value_info("bad_b", TensorProto.FLOAT, [1, 4, 512]),
        ],
        [
            helper.make_tensor_value_info("terminal_ln", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("fanout_ln", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("fanout_next_add", TensorProto.FLOAT, [1, 4, 1024]),
            helper.make_tensor_value_info("bad_ln", TensorProto.FLOAT, [1, 4, 512]),
        ],
        initializer=[scale, bias, bad_scale, bad_bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    onnx.save(model, path)


def test_audit_residual_layernorm_fusion_classifies_terminal_and_fanout(tmp_path: Path) -> None:
    model_path = tmp_path / "model.onnx"
    _write_residual_layernorm_model(model_path)

    patterns = audit_residual_layernorm_fusion(model_path)
    summary = summarize_residual_layernorm_fusion(patterns)

    assert summary["patterns"] == 3
    assert summary["safe_candidates"] == 2
    assert summary["skipped_candidates"] == 1
    assert summary["consumer_combo_counts"] == {"Add+LayerNormalization": 1, "LayerNormalization": 2}
    assert summary["safe_consumer_combo_counts"] == {"Add+LayerNormalization": 1, "LayerNormalization": 1}
    assert summary["skipped_reasons"] == {
        "LayerNormalization scale shape or Add hidden dimension is not the audited 1024-wide encoder form": 1
    }


def test_audit_residual_layernorm_fusion_accepts_model_dir(tmp_path: Path) -> None:
    model_dir = tmp_path / "model-dir"
    model_dir.mkdir()
    _write_residual_layernorm_model(model_dir / "encoder-model.onnx")

    patterns = audit_residual_layernorm_fusion(model_dir)

    assert len(patterns) == 3
    assert sum(pattern.safe_fusion_candidate for pattern in patterns) == 2
