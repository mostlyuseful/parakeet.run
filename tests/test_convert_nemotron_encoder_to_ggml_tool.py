from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper as onh

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "convert_nemotron_encoder_to_ggml.py"
SPEC = importlib.util.spec_from_file_location("convert_nemotron_encoder_to_ggml", TOOL_PATH)
convert_nemotron_encoder_to_ggml = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = convert_nemotron_encoder_to_ggml
assert SPEC.loader is not None
SPEC.loader.exec_module(convert_nemotron_encoder_to_ggml)


def _write_runtime(path: Path) -> None:
    (path / "encoder-step0").mkdir(parents=True)
    manifest = {
        "cache_support": True,
        "exported_files": ["encoder-model.onnx", "decoder_joint-model.onnx"],
        "streaming": {
            "chunk_size": [25, 32],
            "shift_size": [25, 32],
            "last_channel_cache_size": 56,
            "valid_out_len": 4,
            "pre_encode_cache_size": [0, 9],
            "drop_extra_pre_encoded": 2,
            "initial_cache_len_values": [29],
        },
    }
    (path / "nemotron-runtime-manifest.json").write_text(json.dumps(manifest))
    (path / "model_config.yaml").write_text("sample_rate: 16000\npreprocessor:\n  window_stride: 0.01\n")
    (path / "vocab.txt").write_text("a\n")
    (path / "tokenizer.model").write_text("x")
    (path / "config.json").write_text("{}")
    (path / "prompt_dictionary.json").write_text(json.dumps({"auto": 0}))
    (path / "decoder_joint-model.onnx").write_bytes(b"decoder")
    x = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 32])
    y = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 32])
    weight = onh.from_array((__import__("numpy").arange(1024, dtype="float32").reshape(32, 32)), name="w")
    graph = oh.make_graph([oh.make_node("MatMul", ["x", "w"], ["y"], name="proj")], "g", [x], [y], [weight])
    model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, path / "encoder-model.onnx")
    onnx.save(model, path / "encoder-step0" / "encoder-model.onnx")


def test_build_custom_model_writes_header_and_metadata(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    output = tmp_path / "model.nggb"

    report = convert_nemotron_encoder_to_ggml.build_custom_model(
        runtime_dir=runtime,
        output_path=output,
        precision_mode="fp32",
        model_part="encoder",
    )

    header = convert_nemotron_encoder_to_ggml.read_custom_model_header(output)
    metadata = convert_nemotron_encoder_to_ggml.read_custom_model_metadata(output)

    assert header.magic == b"NGGBENCH"
    assert header.version == 1
    assert metadata["schema_version"] == 1
    assert metadata["model_part"] == "encoder"
    assert metadata["tensor_count"] == 1
    assert report.tensor_count == 1
    assert report.graph_first_unsupported_op is None


def test_build_custom_model_from_source_onnx_path(tmp_path: Path) -> None:
    x = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 32])
    y = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 32])
    weight = onh.from_array(np.arange(1024, dtype=np.float32).reshape(32, 32), name="w")
    model = oh.make_model(
        oh.make_graph([oh.make_node("MatMul", ["x", "w"], ["y"], name="proj")], "g", [x], [y], [weight]),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    source_onnx = tmp_path / "source.onnx"
    output = tmp_path / "model.nggb"
    onnx.save(model, source_onnx)

    report = convert_nemotron_encoder_to_ggml.build_custom_model(
        runtime_dir=None,
        output_path=output,
        precision_mode="fp32",
        model_part="encoder",
        source_onnx_path=source_onnx,
    )
    metadata = convert_nemotron_encoder_to_ggml.read_custom_model_metadata(output)

    assert report.source_runtime_dir == ""
    assert report.source_model_path == str(source_onnx)
    assert metadata["source_model_path"] == str(source_onnx)
    assert metadata["tensor_count"] == 1


def test_q8_mixed_marks_quantized_tensor(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    output = tmp_path / "model-q8.nggb"

    report = convert_nemotron_encoder_to_ggml.build_custom_model(
        runtime_dir=runtime,
        output_path=output,
        precision_mode="q8_mixed",
        model_part="encoder",
    )
    metadata = convert_nemotron_encoder_to_ggml.read_custom_model_metadata(output)
    tensor = metadata["tensor_records"][0]

    assert report.quantized_tensor_count == 1
    assert tensor["storage_type"] == "Q8_0_PER_TENSOR"
    assert tensor["quantization"]["mode"] == "q8_0_per_tensor"


def test_lower_fixed_input_shapes_folds_shape_plumbing(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)

    x = oh.make_tensor_value_info("audio_signal", onnx.TensorProto.FLOAT, [1, 128, "time"])
    y = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [2])
    gather_index = onh.from_array(np.array([2], dtype=np.int64), name="gather_index")
    unsqueeze_axes = onh.from_array(np.array([0], dtype=np.int64), name="unsqueeze_axes")
    shape = oh.make_node("Shape", ["audio_signal"], ["shape_out"], name="shape")
    gather = oh.make_node("Gather", ["shape_out", "gather_index"], ["frame_count"], name="gather", axis=0)
    unsqueeze = oh.make_node("Unsqueeze", ["frame_count", "unsqueeze_axes"], ["frame_count_vec"], name="unsqueeze")
    concat = oh.make_node("Concat", ["frame_count_vec", "frame_count_vec"], ["y"], name="concat", axis=0)
    model = oh.make_model(
        oh.make_graph([shape, gather, unsqueeze, concat], "shape_graph", [x], [y], [gather_index, unsqueeze_axes]),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    source_onnx = tmp_path / "shape.onnx"
    output = tmp_path / "shape.nggb"
    onnx.save(model, source_onnx)

    convert_nemotron_encoder_to_ggml.build_custom_model(
        runtime_dir=runtime,
        output_path=output,
        precision_mode="fp32",
        model_part="encoder",
        source_onnx_path=source_onnx,
        lower_fixed_input_shapes=True,
    )
    metadata = convert_nemotron_encoder_to_ggml.read_custom_model_metadata(output)
    lowering = metadata["graph"]["lowering"]
    nodes = metadata["graph"]["nodes"]

    assert lowering["enabled"] is True
    assert lowering["profiled_input_shapes"]["audio_signal"] == [1, 128, 41]
    assert lowering["inferred_tensor_shape_count"] >= 1
    assert lowering["folded_node_count"] == 4
    assert lowering["dce_removed_node_count"] == 3
    assert [node["op_type"] for node in nodes] == ["Constant"]
    assert nodes[-1]["outputs"] == ["y"]


def test_lower_fixed_input_shapes_is_opt_in(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)

    x = oh.make_tensor_value_info("audio_signal", onnx.TensorProto.FLOAT, [1, 128, "time"])
    y = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [1])
    gather_index = onh.from_array(np.array([2], dtype=np.int64), name="gather_index")
    shape = oh.make_node("Shape", ["audio_signal"], ["shape_out"], name="shape")
    gather = oh.make_node("Gather", ["shape_out", "gather_index"], ["y"], name="gather", axis=0)
    model = oh.make_model(
        oh.make_graph([shape, gather], "shape_graph", [x], [y], [gather_index]),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    model.ir_version = 10
    source_onnx = tmp_path / "shape.onnx"
    output = tmp_path / "shape.nggb"
    onnx.save(model, source_onnx)

    convert_nemotron_encoder_to_ggml.build_custom_model(
        runtime_dir=runtime,
        output_path=output,
        precision_mode="fp32",
        model_part="encoder",
        source_onnx_path=source_onnx,
    )
    metadata = convert_nemotron_encoder_to_ggml.read_custom_model_metadata(output)
    lowering = metadata["graph"]["lowering"]
    nodes = metadata["graph"]["nodes"]

    assert lowering["enabled"] is False
    assert lowering["inferred_tensor_shape_count"] == 0
    assert lowering["folded_node_count"] == 0
    assert lowering["dce_removed_node_count"] == 0
    assert [node["op_type"] for node in nodes] == ["Shape", "Gather"]
