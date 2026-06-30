from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "prototype_nemotron_shared_encoder.py"
SPEC = importlib.util.spec_from_file_location("prototype_nemotron_shared_encoder", TOOL_PATH)
prototype_nemotron_shared_encoder = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prototype_nemotron_shared_encoder
assert SPEC.loader is not None
SPEC.loader.exec_module(prototype_nemotron_shared_encoder)


def _write_tiny_encoder(path: Path, *, weight_name: str, bias_name: str, bias: float) -> None:
    input_value = helper.make_tensor_value_info("audio_signal", TensorProto.FLOAT, [1])
    length = helper.make_tensor_value_info("length", TensorProto.INT64, [1])
    cache_last_channel = helper.make_tensor_value_info("cache_last_channel", TensorProto.FLOAT, [1])
    cache_last_time = helper.make_tensor_value_info("cache_last_time", TensorProto.FLOAT, [1])
    cache_last_channel_len = helper.make_tensor_value_info("cache_last_channel_len", TensorProto.INT64, [1])
    outputs = [
        helper.make_tensor_value_info("outputs", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("encoded_lengths", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("cache_last_channel_next", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("cache_last_time_next", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("cache_last_channel_next_len", TensorProto.INT64, [1]),
    ]
    weight = numpy_helper.from_array(np.array([2.0], dtype=np.float32), weight_name)
    bias_tensor = numpy_helper.from_array(np.array([bias], dtype=np.float32), bias_name)
    nodes = [
        helper.make_node("Add", ["audio_signal", weight_name], ["weighted"]),
        helper.make_node("Add", ["weighted", bias_name], ["outputs"]),
        helper.make_node("Identity", ["length"], ["encoded_lengths"]),
        helper.make_node("Identity", ["cache_last_channel"], ["cache_last_channel_next"]),
        helper.make_node("Identity", ["cache_last_time"], ["cache_last_time_next"]),
        helper.make_node("Identity", ["cache_last_channel_len"], ["cache_last_channel_next_len"]),
    ]
    graph = helper.make_graph(
        nodes,
        f"tiny-{weight_name}",
        [input_value, length, cache_last_channel, cache_last_time, cache_last_channel_len],
        outputs,
        [weight, bias_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


def _tiny_feeds(*, first: bool) -> dict[str, np.ndarray]:
    return {
        "audio_signal": np.array([3.0], dtype=np.float32),
        "length": np.array([1], dtype=np.int64),
        "cache_last_channel": np.array([4.0], dtype=np.float32),
        "cache_last_time": np.array([5.0], dtype=np.float32),
        "cache_last_channel_len": np.array([6], dtype=np.int64),
        "is_first_chunk": np.array(first),
    }


def test_audit_initializers_detects_shared_by_value_across_names(tmp_path: Path) -> None:
    steady_path = tmp_path / "encoder-model.onnx"
    step0_path = tmp_path / "encoder-step0" / "encoder-model.onnx"
    _write_tiny_encoder(steady_path, weight_name="steady_weight", bias_name="shared_bias", bias=0.5)
    _write_tiny_encoder(step0_path, weight_name="step0_weight", bias_name="shared_bias", bias=0.5)

    audit = prototype_nemotron_shared_encoder.audit_initializers(steady_path=steady_path, step0_path=step0_path)

    assert audit.steady_initializer_count == 2
    assert audit.step0_initializer_count == 2
    assert audit.same_name_same_value_count == 1
    assert audit.steady_only_name_count == 1
    assert audit.step0_only_name_count == 1
    assert audit.shared_by_value_unique_fraction_of_steady == 1.0
    assert audit.potential_raw_initializer_savings_fraction == 0.5


def test_build_combined_encoder_shares_initializers_and_preserves_branches(tmp_path: Path) -> None:
    steady_path = tmp_path / "encoder-model.onnx"
    step0_path = tmp_path / "encoder-step0" / "encoder-model.onnx"
    combined_path = tmp_path / "combined.onnx"
    _write_tiny_encoder(steady_path, weight_name="steady_weight", bias_name="steady_bias", bias=0.25)
    _write_tiny_encoder(step0_path, weight_name="step0_weight", bias_name="step0_bias", bias=0.75)

    result = prototype_nemotron_shared_encoder.build_combined_encoder(
        steady_path=steady_path,
        step0_path=step0_path,
        output_path=combined_path,
        ort_smoke=True,
    )

    assert result.checker_passed is True
    assert result.ort_smoke_passed is True
    assert result.shared_initializer_count == 3
    model = onnx.load(combined_path)
    assert len(model.graph.initializer) == 3
    session = ort.InferenceSession(str(combined_path), providers=["CPUExecutionProvider"])

    step0_outputs = session.run(None, _tiny_feeds(first=True))
    steady_outputs = session.run(None, _tiny_feeds(first=False))

    assert step0_outputs[0] == np.array([5.75], dtype=np.float32)
    assert steady_outputs[0] == np.array([5.25], dtype=np.float32)
    np.testing.assert_array_equal(step0_outputs[1], np.array([1], dtype=np.int64))
    np.testing.assert_array_equal(steady_outputs[4], np.array([6], dtype=np.int64))
