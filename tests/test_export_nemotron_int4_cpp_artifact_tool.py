from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "export_nemotron_int4_cpp_artifact.py"
SPEC = importlib.util.spec_from_file_location("export_nemotron_int4_cpp_artifact", TOOL_PATH)
export_nemotron_int4_cpp_artifact = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = export_nemotron_int4_cpp_artifact
assert SPEC.loader is not None
SPEC.loader.exec_module(export_nemotron_int4_cpp_artifact)


def _write_runtime_manifest(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "nemotron-runtime-manifest.json").write_text(
        json.dumps(
            {
                "cache_support": True,
                "streaming": {
                    "chunk_size": [41],
                    "shift_size": [32],
                    "last_channel_cache_size": 56,
                    "valid_out_len": 8,
                    "pre_encode_cache_size": [9],
                    "drop_extra_pre_encoded": 0,
                    "initial_cache_len_values": [0],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )


def _write_int4_model(path: Path, *, include_zero_points: bool, offset: int) -> dict[str, np.ndarray]:
    path.parent.mkdir(parents=True, exist_ok=True)
    input_value = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    output_value = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])
    packed = (np.arange(8, dtype=np.uint8).reshape(2, 1, 4) + offset).astype(np.uint8)
    scales = (np.arange(2, dtype=np.float32).reshape(2, 1) + 1.5 + offset).astype(np.float32)
    bias = np.array([offset, offset + 1], dtype=np.float32)
    initializers = [
        numpy_helper.from_array(packed, name="linear.weight_Q4"),
        numpy_helper.from_array(scales, name="linear.weight_scales"),
        numpy_helper.from_array(bias, name="linear.bias"),
    ]
    node_inputs = ["input", "linear.weight_Q4", "linear.weight_scales"]
    values = {"packed": packed, "scales": scales, "bias": bias}
    if include_zero_points:
        zero_points = np.array([[1], [2]], dtype=np.uint8)
        initializers.append(numpy_helper.from_array(zero_points, name="linear.weight_zero_points"))
        node_inputs.append("linear.weight_zero_points")
        values["zero_points"] = zero_points
    graph = helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["unused_constant"],
                name="linear/Constant",
                value=numpy_helper.from_array(np.array([offset], dtype=np.int64), name="unused_constant_value"),
            ),
            helper.make_node(
                "MatMulNBits",
                node_inputs,
                ["output"],
                name="linear/MatMul_Q4",
                bits=4,
                block_size=128,
                K=4,
                N=2,
                accuracy_level=4,
            ),
        ],
        "tiny_int4_encoder",
        [input_value],
        [output_value],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 21)])
    model.ir_version = 10
    onnx.save(model, path)
    return values


def _file_hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_export_artifact_is_deterministic_and_exports_int4_tensors(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime_manifest(runtime)
    steady_model = tmp_path / "steady" / "encoder-model.onnx"
    step0_model = tmp_path / "step0" / "encoder-model.onnx"
    steady_values = _write_int4_model(steady_model, include_zero_points=True, offset=0)
    _write_int4_model(step0_model, include_zero_points=False, offset=10)

    first = tmp_path / "artifact-a"
    second = tmp_path / "artifact-b"
    export_nemotron_int4_cpp_artifact.export_artifact(
        output_dir=first,
        steady_model=steady_model,
        step0_model=step0_model,
        runtime_dir=runtime,
    )
    export_nemotron_int4_cpp_artifact.export_artifact(
        output_dir=second,
        steady_model=steady_model,
        step0_model=step0_model,
        runtime_dir=runtime,
    )

    assert _file_hashes(first) == _file_hashes(second)
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "parakeet-nemotron-int4-cpp-artifact"
    assert manifest["streaming"]["chunk_size"] == [41]
    assert [graph["label"] for graph in manifest["graphs"]] == ["steady", "step0"]

    steady_graph = manifest["graphs"][0]
    assert steady_graph["execution_plan_version"] == 1
    assert [node["op_type"] for node in steady_graph["nodes"]] == ["Constant", "MatMulNBits"]
    values_by_name = {value["name"]: value for value in steady_graph["values"]}
    assert values_by_name["input"] == {
        "elem_type": 1,
        "elem_type_name": "FLOAT",
        "name": "input",
        "shape": [1, 4],
        "source": "input",
    }
    assert values_by_name["output"]["source"] == "output"
    assert values_by_name["output"]["shape"] == [1, 2]
    assert values_by_name["unused_constant"] == {
        "elem_type": 7,
        "elem_type_name": "INT64",
        "name": "unused_constant",
        "shape": [1],
        "source": "value_info",
    }
    assert steady_graph["nodes"][0] == {
        "attributes": {"value": {"kind": "tensor", "tensor": "linear/Constant::value"}},
        "domain": "",
        "index": 0,
        "inputs": [],
        "name": "linear/Constant",
        "op_type": "Constant",
        "outputs": ["unused_constant"],
    }
    assert steady_graph["nodes"][1]["attributes"]["bits"] == 4
    matmul = steady_graph["matmul_nbits"][0]
    assert matmul == {
        "accuracy_level": 4,
        "axis": None,
        "bits": 4,
        "block_size": 128,
        "input": "input",
        "k": 4,
        "n": 2,
        "node_name": "linear/MatMul_Q4",
        "output": "output",
        "scales": "linear.weight_scales",
        "weight": "linear.weight_Q4",
        "zero_points": "linear.weight_zero_points",
    }
    tensors_by_name = {tensor["name"]: tensor for tensor in steady_graph["tensors"]}
    constant_record = tensors_by_name["linear/Constant::value"]
    assert constant_record["role"] == "constant_node_attribute"
    assert first.joinpath(constant_record["file"]).read_bytes() == np.array([0], dtype=np.int64).tobytes(order="C")
    packed_record = tensors_by_name["linear.weight_Q4"]
    assert packed_record["role"] == "matmul_nbits_weight_packed_int4"
    assert packed_record["shape"] == [2, 1, 4]
    assert packed_record["numpy_dtype"] == "|u1"
    packed_payload = first.joinpath(packed_record["file"]).read_bytes()
    assert packed_payload == steady_values["packed"].tobytes(order="C")
    assert packed_record["sha256"] == hashlib.sha256(packed_payload).hexdigest()

    zero_point_record = tensors_by_name["linear.weight_zero_points"]
    assert zero_point_record["role"] == "matmul_nbits_zero_points"
    assert first.joinpath(zero_point_record["file"]).read_bytes() == steady_values["zero_points"].tobytes(order="C")

    step0_graph = manifest["graphs"][1]
    assert step0_graph["matmul_nbits"][0]["zero_points"] is None


def test_export_artifact_refuses_existing_output_without_overwrite(tmp_path: Path) -> None:
    steady_model = tmp_path / "steady.onnx"
    step0_model = tmp_path / "step0.onnx"
    _write_int4_model(steady_model, include_zero_points=False, offset=0)
    _write_int4_model(step0_model, include_zero_points=False, offset=1)
    output = tmp_path / "artifact"
    output.mkdir()

    try:
        export_nemotron_int4_cpp_artifact.export_artifact(
            output_dir=output,
            steady_model=steady_model,
            step0_model=step0_model,
        )
    except FileExistsError as exc:
        assert "output directory already exists" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("expected FileExistsError")


def test_tool_does_not_import_onnxruntime() -> None:
    source = TOOL_PATH.read_text(encoding="utf-8")
    assert "import onnxruntime" not in source
    assert "from onnxruntime" not in source
