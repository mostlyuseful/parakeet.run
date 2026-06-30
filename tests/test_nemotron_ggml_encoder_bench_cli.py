from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper as onh
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "tools" / "build_nemotron_ggml_encoder_bench.sh"
CONVERTER = REPO_ROOT / "tools" / "convert_nemotron_encoder_to_ggml.py"


def _write_runtime(path: Path, *, include_unsupported_where: bool = True) -> None:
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
    weight = onh.from_array(np.arange(1024, dtype=np.float32).reshape(32, 32), name="w")
    if include_unsupported_where:
        z = oh.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1, 32])
        graph = oh.make_graph(
            [
                oh.make_node("MatMul", ["x", "w"], ["y"], name="proj"),
                oh.make_node("Erf", ["y"], ["z"], name="unsupported_erf"),
            ],
            "g",
            [x],
            [z],
            [weight],
        )
    else:
        y = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 32])
        graph = oh.make_graph([oh.make_node("MatMul", ["x", "w"], ["y"], name="proj")], "g", [x], [y], [weight])
    model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, path / "encoder-model.onnx")
    onnx.save(model, path / "encoder-step0" / "encoder-model.onnx")


def _build_binary(tmp_path: Path) -> Path:
    if shutil.which("cmake") is None:
        raise AssertionError("cmake is required for ggml bench smoke test")
    build_dir = tmp_path / "build"
    proc = subprocess.run(
        [str(BUILD_SCRIPT), str(build_dir)],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    return Path(proc.stdout.strip().splitlines()[-1])


def test_cli_build_and_unsupported_failure(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    model = tmp_path / "model.nggb"
    json_out = tmp_path / "report.json"

    subprocess.run(
        ["uv", "run", "--no-sync", "python", str(CONVERTER), "--runtime-dir", str(runtime), "--output", str(model)],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [str(binary), "--model", str(model), "--backend", "cpu", "--precision", "fp32", "--json-out", str(json_out)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 2
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "unsupported"
    assert payload["row"]["unsupported_node"] == "unsupported_erf"
    assert payload["row"]["unsupported_op"] == "Erf"


def _write_fixture_manifest(
    path: Path,
    *,
    input_name: str,
    output_name: str,
    features: np.ndarray,
    outputs: np.ndarray,
) -> Path:
    return _write_multi_fixture_manifest(
        path,
        inputs={input_name: np.asarray(features, dtype=np.float32)},
        outputs={output_name: np.asarray(outputs, dtype=np.float32)},
    )


def _write_multi_fixture_manifest(
    path: Path,
    *,
    inputs: dict[str, np.ndarray],
    outputs: dict[str, np.ndarray],
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    tensors: list[dict[str, object]] = []
    for name, value in inputs.items():
        arr = np.asarray(value)
        if arr.dtype == np.bool_:
            dtype = "bool"
            write_arr = arr.astype(np.bool_, copy=False)
        elif np.issubdtype(arr.dtype, np.integer):
            dtype = "int64"
            write_arr = arr.astype(np.int64, copy=False)
        else:
            dtype = "float32"
            write_arr = arr.astype(np.float32, copy=False)
        file_name = f"input-{name.replace('/', '_')}.bin"
        (path / file_name).write_bytes(write_arr.tobytes(order="C"))
        tensors.append(
            {
                "name": name,
                "role": "input",
                "dtype": dtype,
                "shape": list(arr.shape),
                "path": file_name,
            }
        )
    for name, value in outputs.items():
        arr = np.asarray(value)
        if arr.dtype == np.bool_:
            dtype = "bool"
            write_arr = arr.astype(np.bool_, copy=False)
        elif np.issubdtype(arr.dtype, np.integer):
            dtype = "int64"
            write_arr = arr.astype(np.int64, copy=False)
        else:
            dtype = "float32"
            write_arr = arr.astype(np.float32, copy=False)
        file_name = f"output-{name.replace('/', '_')}.bin"
        (path / file_name).write_bytes(write_arr.tobytes(order="C"))
        tensors.append(
            {
                "name": name,
                "role": "output",
                "dtype": dtype,
                "shape": list(arr.shape),
                "path": file_name,
            }
        )
    manifest = {"encoder_model_path": "encoder-model.onnx", "tensors": tensors}
    manifest_path = path / "fixture-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path


def test_cli_fixture_driven_fp32_parity_passes(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime, include_unsupported_where=False)
    model = tmp_path / "model.nggb"
    json_out = tmp_path / "report.json"
    fixture_dir = tmp_path / "fixture"

    subprocess.run(
        ["uv", "run", "--no-sync", "python", str(CONVERTER), "--runtime-dir", str(runtime), "--output", str(model)],
        check=True,
        cwd=REPO_ROOT,
    )
    features = np.arange(32, dtype=np.float32).reshape(1, 32)
    weights = np.arange(1024, dtype=np.float32).reshape(32, 32)
    outputs = features @ weights
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=features,
        outputs=outputs,
    )

    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"
    assert payload["row"]["max_abs_error"] == 0


def test_cli_fixture_driven_rank4_batched_matmul_fp32_parity_passes(tmp_path: Path) -> None:
    lhs_input = oh.make_tensor_value_info("lhs", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    rhs_input = oh.make_tensor_value_info("rhs", onnx.TensorProto.FLOAT, [1, 2, 4, 5])
    output = oh.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 2, 3, 5])
    model_onnx = oh.make_model(
        oh.make_graph(
            [oh.make_node("MatMul", ["lhs", "rhs"], ["out"], name="matmul0")],
            "matmul_graph_rank4",
            [lhs_input, rhs_input],
            [output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    model_onnx.ir_version = 10
    source_onnx = tmp_path / "matmul-rank4.onnx"
    model = tmp_path / "matmul-rank4.nggb"
    fixture_dir = tmp_path / "matmul-rank4-fixture"
    json_out = tmp_path / "matmul-rank4-report.json"
    onnx.save(model_onnx, source_onnx)

    lhs = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    rhs = np.arange(40, dtype=np.float32).reshape(1, 2, 4, 5)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"lhs": lhs, "rhs": rhs})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"lhs": lhs, "rhs": rhs},
        outputs={"out": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_broadcasted_sub_int64_parity_passes(tmp_path: Path) -> None:
    lhs_input = oh.make_tensor_value_info("lhs", onnx.TensorProto.INT64, [62, 1])
    rhs_input = oh.make_tensor_value_info("rhs", onnx.TensorProto.INT64, [1, 62])
    output = oh.make_tensor_value_info("out", onnx.TensorProto.INT64, [62, 62])
    model_onnx = oh.make_model(
        oh.make_graph(
            [oh.make_node("Sub", ["lhs", "rhs"], ["out"], name="sub0")],
            "sub_graph_broadcast_i64",
            [lhs_input, rhs_input],
            [output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    model_onnx.ir_version = 10
    source_onnx = tmp_path / "sub-broadcast-i64.onnx"
    model = tmp_path / "sub-broadcast-i64.nggb"
    fixture_dir = tmp_path / "sub-broadcast-i64-fixture"
    json_out = tmp_path / "sub-broadcast-i64-report.json"
    onnx.save(model_onnx, source_onnx)

    lhs = np.arange(62, dtype=np.int64).reshape(62, 1)
    rhs = (np.arange(62, dtype=np.int64) * 2).reshape(1, 62)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"lhs": lhs, "rhs": rhs})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"lhs": lhs, "rhs": rhs},
        outputs={"out": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_int64_scalar_gather_unsqueeze_concat_shapes_match_onnx(tmp_path: Path) -> None:
    x_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 3, 4])
    gather_output = oh.make_tensor_value_info("gather_out", onnx.TensorProto.INT64, [])
    add_output = oh.make_tensor_value_info("add_out", onnx.TensorProto.INT64, [])
    unsq_output = oh.make_tensor_value_info("unsq_out", onnx.TensorProto.INT64, [1])
    concat_output = oh.make_tensor_value_info("concat_out", onnx.TensorProto.INT64, [4])
    model_onnx = oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "Constant", [], ["idx"], name="idx_const", value=onh.from_array(np.array(1, dtype=np.int64))
                ),
                oh.make_node(
                    "Constant",
                    [],
                    ["add_rhs"],
                    name="add_rhs_const",
                    value=onh.from_array(np.array(56, dtype=np.int64)),
                ),
                oh.make_node(
                    "Constant", [], ["axes0"], name="axes0_const", value=onh.from_array(np.array([0], dtype=np.int64))
                ),
                oh.make_node(
                    "Constant", [], ["c1"], name="c1_const", value=onh.from_array(np.array([-1], dtype=np.int64))
                ),
                oh.make_node(
                    "Constant", [], ["c2"], name="c2_const", value=onh.from_array(np.array([8], dtype=np.int64))
                ),
                oh.make_node(
                    "Constant", [], ["c3"], name="c3_const", value=onh.from_array(np.array([128], dtype=np.int64))
                ),
                oh.make_node("Shape", ["x"], ["shape_out"], name="shape0"),
                oh.make_node("Gather", ["shape_out", "idx"], ["gather_out"], name="gather0", axis=0),
                oh.make_node("Add", ["gather_out", "add_rhs"], ["add_out"], name="add0"),
                oh.make_node("Unsqueeze", ["add_out", "axes0"], ["unsq_out"], name="unsq0"),
                oh.make_node("Concat", ["unsq_out", "c1", "c2", "c3"], ["concat_out"], name="concat0", axis=0),
            ],
            "int64_scalar_shape_graph",
            [x_input],
            [gather_output, add_output, unsq_output, concat_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    model_onnx.ir_version = 10
    source_onnx = tmp_path / "int64-scalar-shape.onnx"
    model = tmp_path / "int64-scalar-shape.nggb"
    fixture_dir = tmp_path / "int64-scalar-shape-fixture"
    dump_dir = tmp_path / "int64-scalar-shape-dump"
    json_out = tmp_path / "int64-scalar-shape-report.json"
    onnx.save(model_onnx, source_onnx)

    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-graph-outputs-dir",
            str(dump_dir),
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"

    manifest = json.loads((dump_dir / "manifest.json").read_text())
    dumped = {item["name"]: item for item in manifest["outputs"]}
    assert dumped["gather_out"]["shape"] == []
    assert dumped["add_out"]["shape"] == []
    assert dumped["unsq_out"]["shape"] == [1]
    assert dumped["concat_out"]["shape"] == [4]

    session = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"])
    ref = session.run(["gather_out", "add_out", "unsq_out", "concat_out"], {"x": x})
    for name, ref_value in zip(["gather_out", "add_out", "unsq_out", "concat_out"], ref, strict=True):
        item = dumped[name]
        arr = np.fromfile(
            dump_dir / item["path"],
            dtype=np.int64,
        ).reshape(tuple(item["shape"]))
        np.testing.assert_array_equal(arr, np.asarray(ref_value))


def test_cli_fixture_driven_batched_matmul_fp32_parity_passes(tmp_path: Path) -> None:
    matmul_input = oh.make_tensor_value_info("features", onnx.TensorProto.FLOAT, [1, 2, 3])
    matmul_output = oh.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 2, 4])
    weights = onh.from_array(
        np.array(
            [
                [1.0, 0.0, 2.0, -1.0],
                [0.5, 1.5, -0.5, 0.25],
                [2.0, -1.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
        name="proj",
    )
    matmul_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("MatMul", ["features", "proj"], ["logits"], name="matmul0")],
            "matmul_graph_batched",
            [matmul_input],
            [matmul_output],
            [weights],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    matmul_model.ir_version = 10
    source_onnx = tmp_path / "matmul-batched.onnx"
    model = tmp_path / "matmul-batched.nggb"
    fixture_dir = tmp_path / "matmul-batched-fixture"
    json_out = tmp_path / "matmul-batched-report.json"
    onnx.save(matmul_model, source_onnx)

    features = np.array([[[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]]], dtype=np.float32)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"features": features})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="features",
        output_name="logits",
        features=features,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"
    assert payload["row"]["max_abs_error"] == 0


def test_cli_fixture_driven_add_rank4_suffix_broadcast_fp32_parity_passes(tmp_path: Path) -> None:
    add_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    add_bias = oh.make_tensor_value_info("b", onnx.TensorProto.FLOAT, [3, 4])
    add_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    add_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Add", ["x", "b"], ["y"], name="add0")],
            "add_graph_rank4",
            [add_input, add_bias],
            [add_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    add_model.ir_version = 10
    source_onnx = tmp_path / "add-rank4.onnx"
    model = tmp_path / "add-rank4.nggb"
    fixture_dir = tmp_path / "add-rank4-fixture"
    json_out = tmp_path / "add-rank4-report.json"
    onnx.save(add_model, source_onnx)

    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    b = np.arange(12, dtype=np.float32).reshape(3, 4)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x, "b": b})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x, "b": b},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_add_bias_fp32_parity_passes(tmp_path: Path) -> None:
    add_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 4])
    add_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 4])
    bias = onh.from_array(np.array([0.25, -0.5, 1.5, 2.0], dtype=np.float32), name="b")
    add_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Add", ["x", "b"], ["y"], name="add0")],
            "add_graph",
            [add_input],
            [add_output],
            [bias],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    add_model.ir_version = 10
    source_onnx = tmp_path / "add.onnx"
    model = tmp_path / "add.nggb"
    fixture_dir = tmp_path / "add-fixture"
    json_out = tmp_path / "add-report.json"
    onnx.save(add_model, source_onnx)

    x = np.array([[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 4.0, 8.0]]], dtype=np.float32)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=x,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"
    assert payload["row"]["max_abs_error"] == 0


def test_cli_fixture_driven_layernorm_fp32_parity_passes(tmp_path: Path) -> None:
    ln_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 4])
    ln_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 4])
    weight = onh.from_array(np.array([1.0, 0.5, 1.5, -0.25], dtype=np.float32), name="w")
    bias = onh.from_array(np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32), name="b")
    ln_model = oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "LayerNormalization",
                    ["x", "w", "b"],
                    ["y"],
                    name="ln0",
                    axis=-1,
                    epsilon=1e-5,
                )
            ],
            "ln_graph",
            [ln_input],
            [ln_output],
            [weight, bias],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    ln_model.ir_version = 10
    source_onnx = tmp_path / "layernorm.onnx"
    model = tmp_path / "layernorm.nggb"
    fixture_dir = tmp_path / "layernorm-fixture"
    json_out = tmp_path / "layernorm-report.json"
    onnx.save(ln_model, source_onnx)

    x = np.array([[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 4.0, 8.0]]], dtype=np.float32)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=x,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--parity-abs-tol",
            "5e-4",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_where_fp32_parity_passes(tmp_path: Path) -> None:
    mask_input = oh.make_tensor_value_info("mask", onnx.TensorProto.BOOL, [1, 1, 2, 4])
    scalar_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [])
    data_input = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 2, 4])
    out = oh.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 2, 2, 4])
    where_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Where", ["mask", "x", "y"], ["out"], name="where0")],
            "where_graph",
            [mask_input, scalar_input, data_input],
            [out],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    where_model.ir_version = 10
    source_onnx = tmp_path / "where.onnx"
    model = tmp_path / "where.nggb"
    fixture_dir = tmp_path / "where-fixture"
    json_out = tmp_path / "where-report.json"
    onnx.save(where_model, source_onnx)

    mask = np.array([[[[True, False, True, False], [False, True, False, True]]]], dtype=np.bool_)
    x = np.array(0.0, dtype=np.float32)
    y = np.arange(16, dtype=np.float32).reshape(1, 2, 2, 4)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"mask": mask, "x": x, "y": y})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"mask": mask, "x": x, "y": y},
        outputs={"out": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_div_scalar_fp32_parity_passes(tmp_path: Path) -> None:
    div_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    div_scalar = oh.make_tensor_value_info("s", onnx.TensorProto.FLOAT, [])
    div_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    div_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Div", ["x", "s"], ["y"], name="div0")],
            "div_graph",
            [div_input, div_scalar],
            [div_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    div_model.ir_version = 10
    source_onnx = tmp_path / "div.onnx"
    model = tmp_path / "div.nggb"
    fixture_dir = tmp_path / "div-fixture"
    json_out = tmp_path / "div-report.json"
    onnx.save(div_model, source_onnx)

    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    s = np.array(2.0, dtype=np.float32)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x, "s": s})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x, "s": s},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_gather_i64_parity_passes(tmp_path: Path) -> None:
    data_input = oh.make_tensor_value_info("x", onnx.TensorProto.INT64, [3])
    index_input = oh.make_tensor_value_info("idx", onnx.TensorProto.INT64, [])
    gather_output = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [])
    gather_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Gather", ["x", "idx"], ["y"], name="gather0", axis=0)],
            "gather_graph",
            [data_input, index_input],
            [gather_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    gather_model.ir_version = 10
    source_onnx = tmp_path / "gather.onnx"
    model = tmp_path / "gather.nggb"
    fixture_dir = tmp_path / "gather-fixture"
    json_out = tmp_path / "gather-report.json"
    onnx.save(gather_model, source_onnx)

    x = np.array([1, 6, 1024], dtype=np.int64)
    idx = np.array(1, dtype=np.int64)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x, "idx": idx})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x, "idx": idx},
        outputs={"y": expected},
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_shape_i64_parity_passes(tmp_path: Path) -> None:
    shape_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4, 3])
    shape_output = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [3])
    shape_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Shape", ["x"], ["y"], name="shape0")],
            "shape_graph",
            [shape_input],
            [shape_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    shape_model.ir_version = 10
    source_onnx = tmp_path / "shape.onnx"
    model = tmp_path / "shape.nggb"
    fixture_dir = tmp_path / "shape-fixture"
    json_out = tmp_path / "shape-report.json"
    onnx.save(shape_model, source_onnx)

    x = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={"y": expected},
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_neg_i64_parity_passes(tmp_path: Path) -> None:
    neg_input = oh.make_tensor_value_info("x", onnx.TensorProto.INT64, [1])
    neg_output = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [1])
    neg_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Neg", ["x"], ["y"], name="neg0")],
            "neg_graph",
            [neg_input],
            [neg_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    neg_model.ir_version = 10
    source_onnx = tmp_path / "neg.onnx"
    model = tmp_path / "neg.nggb"
    fixture_dir = tmp_path / "neg-fixture"
    json_out = tmp_path / "neg-report.json"
    onnx.save(neg_model, source_onnx)

    x = np.array([14], dtype=np.int64)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={"y": expected},
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_slice_rank3_fp32_parity_passes(tmp_path: Path) -> None:
    x_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 8, 4])
    starts = oh.make_tensor_value_info("starts", onnx.TensorProto.INT64, [1])
    ends = oh.make_tensor_value_info("ends", onnx.TensorProto.INT64, [1])
    axes = oh.make_tensor_value_info("axes", onnx.TensorProto.INT64, [1])
    steps = oh.make_tensor_value_info("steps", onnx.TensorProto.INT64, [1])
    y_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 4])
    slice_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Slice", ["x", "starts", "ends", "axes", "steps"], ["y"], name="slice0")],
            "slice_graph",
            [x_input, starts, ends, axes, steps],
            [y_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    slice_model.ir_version = 10
    source_onnx = tmp_path / "slice-r3.onnx"
    model = tmp_path / "slice-r3.nggb"
    fixture_dir = tmp_path / "slice-r3-fixture"
    json_out = tmp_path / "slice-r3-report.json"
    onnx.save(slice_model, source_onnx)

    x = np.arange(32, dtype=np.float32).reshape(1, 8, 4)
    in_starts = np.array([6], dtype=np.int64)
    in_ends = np.array([8], dtype=np.int64)
    in_axes = np.array([1], dtype=np.int64)
    in_steps = np.array([1], dtype=np.int64)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x, "starts": in_starts, "ends": in_ends, "axes": in_axes, "steps": in_steps})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x, "starts": in_starts, "ends": in_ends, "axes": in_axes, "steps": in_steps},
        outputs={"y": expected},
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_slice_squeeze_unsqueeze_i64_parity_passes(tmp_path: Path) -> None:
    source = np.array([14], dtype=np.int64)
    axes0 = np.array([0], dtype=np.int64)

    slice_input = oh.make_tensor_value_info("x", onnx.TensorProto.INT64, [1])
    starts = oh.make_tensor_value_info("starts", onnx.TensorProto.INT64, [1])
    ends = oh.make_tensor_value_info("ends", onnx.TensorProto.INT64, [1])
    axes = oh.make_tensor_value_info("axes", onnx.TensorProto.INT64, [1])
    slice_output = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [1])
    slice_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Slice", ["x", "starts", "ends", "axes"], ["y"], name="slice0")],
            "slice_graph",
            [slice_input, starts, ends, axes],
            [slice_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    slice_model.ir_version = 10
    slice_onnx = tmp_path / "slice.onnx"
    slice_model_path = tmp_path / "slice.nggb"
    slice_fixture = tmp_path / "slice-fixture"
    slice_json = tmp_path / "slice-report.json"
    onnx.save(slice_model, slice_onnx)
    slice_expected = ort.InferenceSession(
        str(slice_onnx),
        providers=["CPUExecutionProvider"],
    ).run(
        None,
        {
            "x": source,
            "starts": np.array([0], dtype=np.int64),
            "ends": np.array([1], dtype=np.int64),
            "axes": axes0,
        },
    )[0]
    slice_manifest = _write_multi_fixture_manifest(
        slice_fixture,
        inputs={
            "x": source,
            "starts": np.array([0], dtype=np.int64),
            "ends": np.array([1], dtype=np.int64),
            "axes": axes0,
        },
        outputs={"y": slice_expected},
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(slice_onnx),
            "--output",
            str(slice_model_path),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(slice_model_path),
            "--fixture-manifest",
            str(slice_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(slice_json),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(slice_json.read_text())["row"]["parity_status"] == "passed"

    squeeze_input = oh.make_tensor_value_info("x", onnx.TensorProto.INT64, [1])
    squeeze_axes = oh.make_tensor_value_info("axes", onnx.TensorProto.INT64, [1])
    squeeze_output = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [])
    squeeze_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Squeeze", ["x", "axes"], ["y"], name="squeeze0")],
            "squeeze_graph",
            [squeeze_input, squeeze_axes],
            [squeeze_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    squeeze_model.ir_version = 10
    squeeze_onnx = tmp_path / "squeeze.onnx"
    squeeze_model_path = tmp_path / "squeeze.nggb"
    squeeze_fixture = tmp_path / "squeeze-fixture"
    squeeze_json = tmp_path / "squeeze-report.json"
    onnx.save(squeeze_model, squeeze_onnx)
    squeeze_expected = ort.InferenceSession(
        str(squeeze_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": source, "axes": axes0})[0]
    squeeze_manifest = _write_multi_fixture_manifest(
        squeeze_fixture,
        inputs={"x": source, "axes": axes0},
        outputs={"y": squeeze_expected},
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(squeeze_onnx),
            "--output",
            str(squeeze_model_path),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(squeeze_model_path),
            "--fixture-manifest",
            str(squeeze_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(squeeze_json),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(squeeze_json.read_text())["row"]["parity_status"] == "passed"

    unsqueeze_input = oh.make_tensor_value_info("x", onnx.TensorProto.INT64, [])
    unsqueeze_axes = oh.make_tensor_value_info("axes", onnx.TensorProto.INT64, [1])
    unsqueeze_output = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [1])
    unsqueeze_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Unsqueeze", ["x", "axes"], ["y"], name="unsqueeze0")],
            "unsqueeze_graph",
            [unsqueeze_input, unsqueeze_axes],
            [unsqueeze_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    unsqueeze_model.ir_version = 10
    unsqueeze_onnx = tmp_path / "unsqueeze.onnx"
    unsqueeze_model_path = tmp_path / "unsqueeze.nggb"
    unsqueeze_fixture = tmp_path / "unsqueeze-fixture"
    unsqueeze_json = tmp_path / "unsqueeze-report.json"
    onnx.save(unsqueeze_model, unsqueeze_onnx)
    scalar = np.array(14, dtype=np.int64)
    unsqueeze_expected = ort.InferenceSession(
        str(unsqueeze_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": scalar, "axes": axes0})[0]
    unsqueeze_manifest = _write_multi_fixture_manifest(
        unsqueeze_fixture,
        inputs={"x": scalar, "axes": axes0},
        outputs={"y": unsqueeze_expected},
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(unsqueeze_onnx),
            "--output",
            str(unsqueeze_model_path),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(unsqueeze_model_path),
            "--fixture-manifest",
            str(unsqueeze_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(unsqueeze_json),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(unsqueeze_json.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_pad_noop_rank3_fp32_parity_passes(tmp_path: Path) -> None:
    pad_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4, 3])
    pad_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4, 3])
    pads = onh.from_array(np.array([0, 0, 0, 0, 0, 0], dtype=np.int64), name="pads")
    pad_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Pad", ["x", "pads"], ["y"], name="pad0", mode="constant")],
            "pad_graph",
            [pad_input],
            [pad_output],
            [pads],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    pad_model.ir_version = 10
    source_onnx = tmp_path / "pad-r3.onnx"
    model = tmp_path / "pad-r3.nggb"
    fixture_dir = tmp_path / "pad-r3-fixture"
    json_out = tmp_path / "pad-r3-report.json"
    onnx.save(pad_model, source_onnx)

    x = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x, "pads": np.array([0, 0, 0, 0, 0, 0], dtype=np.int64)},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_concat_i64_rank1_parity_passes(tmp_path: Path) -> None:
    x0_input = oh.make_tensor_value_info("x0", onnx.TensorProto.INT64, [1])
    x1_input = oh.make_tensor_value_info("x1", onnx.TensorProto.INT64, [1])
    x2_input = oh.make_tensor_value_info("x2", onnx.TensorProto.INT64, [1])
    x3_input = oh.make_tensor_value_info("x3", onnx.TensorProto.INT64, [1])
    y_output = oh.make_tensor_value_info("y", onnx.TensorProto.INT64, [4])
    concat_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Concat", ["x0", "x1", "x2", "x3"], ["y"], name="concat0", axis=0)],
            "concat_graph",
            [x0_input, x1_input, x2_input, x3_input],
            [y_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    concat_model.ir_version = 10
    source_onnx = tmp_path / "concat-i64.onnx"
    model = tmp_path / "concat-i64.nggb"
    fixture_dir = tmp_path / "concat-i64-fixture"
    json_out = tmp_path / "concat-i64-report.json"
    onnx.save(concat_model, source_onnx)

    x0 = np.array([6], dtype=np.int64)
    x1 = np.array([-1], dtype=np.int64)
    x2 = np.array([8], dtype=np.int64)
    x3 = np.array([128], dtype=np.int64)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x0": x0, "x1": x1, "x2": x2, "x3": x3})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x0": x0, "x1": x1, "x2": x2, "x3": x3},
        outputs={"y": expected},
    )
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_concat_rank3_fp32_parity_passes(tmp_path: Path) -> None:
    lhs_input = oh.make_tensor_value_info("x0", onnx.TensorProto.FLOAT, [1, 4, 3])
    rhs_input = oh.make_tensor_value_info("x1", onnx.TensorProto.FLOAT, [1, 4, 2])
    concat_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4, 5])
    concat_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Concat", ["x0", "x1"], ["y"], name="concat0", axis=2)],
            "concat_graph",
            [lhs_input, rhs_input],
            [concat_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    concat_model.ir_version = 10
    source_onnx = tmp_path / "concat-r3.onnx"
    model = tmp_path / "concat-r3.nggb"
    fixture_dir = tmp_path / "concat-r3-fixture"
    json_out = tmp_path / "concat-r3-report.json"
    onnx.save(concat_model, source_onnx)

    x0 = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
    x1 = np.arange(8, dtype=np.float32).reshape(1, 4, 2) + 100.0
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x0": x0, "x1": x1})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x0": x0, "x1": x1},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_depthwise_conv1d_fp32_parity_passes(tmp_path: Path) -> None:
    conv_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 5])
    conv_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3, 5])
    weight = onh.from_array(np.arange(9, dtype=np.float32).reshape(3, 1, 3), name="w")
    conv_model = oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "Conv",
                    ["x", "w"],
                    ["y"],
                    name="dwconv1d0",
                    strides=[1],
                    pads=[1, 1],
                    dilations=[1],
                    group=3,
                )
            ],
            "dwconv1d_graph",
            [conv_input],
            [conv_output],
            [weight],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    conv_model.ir_version = 10
    source_onnx = tmp_path / "dwconv1d.onnx"
    model = tmp_path / "dwconv1d.nggb"
    fixture_dir = tmp_path / "dwconv1d-fixture"
    json_out = tmp_path / "dwconv1d-report.json"
    onnx.save(conv_model, source_onnx)

    x = np.arange(15, dtype=np.float32).reshape(1, 3, 5)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_pointwise_conv1d_fp32_parity_passes(tmp_path: Path) -> None:
    conv_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 5])
    conv_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4, 5])
    weight = onh.from_array(np.arange(12, dtype=np.float32).reshape(4, 3, 1), name="w")
    conv_model = oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "Conv",
                    ["x", "w"],
                    ["y"],
                    name="pwconv1d0",
                    strides=[1],
                    pads=[0, 0],
                    dilations=[1],
                )
            ],
            "pwconv1d_graph",
            [conv_input],
            [conv_output],
            [weight],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    conv_model.ir_version = 10
    source_onnx = tmp_path / "pwconv1d.onnx"
    model = tmp_path / "pwconv1d.nggb"
    fixture_dir = tmp_path / "pwconv1d-fixture"
    json_out = tmp_path / "pwconv1d-report.json"
    onnx.save(conv_model, source_onnx)

    x = np.arange(15, dtype=np.float32).reshape(1, 3, 5)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_conv1d_fp32_parity_passes(tmp_path: Path) -> None:
    conv_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 5])
    conv_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4, 5])
    weight = onh.from_array(np.arange(12, dtype=np.float32).reshape(4, 3, 1), name="w")
    conv_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Conv", ["x", "w"], ["y"], name="conv1d0", strides=[1], pads=[0, 0], dilations=[1])],
            "conv1d_graph",
            [conv_input],
            [conv_output],
            [weight],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    conv_model.ir_version = 10
    source_onnx = tmp_path / "conv1d.onnx"
    model = tmp_path / "conv1d.nggb"
    fixture_dir = tmp_path / "conv1d-fixture"
    json_out = tmp_path / "conv1d-report.json"
    onnx.save(conv_model, source_onnx)

    x = np.arange(15, dtype=np.float32).reshape(1, 3, 5)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_split_fp32_parity_passes(tmp_path: Path) -> None:
    split_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4, 2, 3])
    split_y0 = oh.make_tensor_value_info("y0", onnx.TensorProto.FLOAT, [1, 2, 2, 3])
    split_y1 = oh.make_tensor_value_info("y1", onnx.TensorProto.FLOAT, [1, 2, 2, 3])
    split_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Split", ["x"], ["y0", "y1"], name="split0", axis=1)],
            "split_graph",
            [split_input],
            [split_y0, split_y1],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    split_model.ir_version = 10
    source_onnx = tmp_path / "split.onnx"
    model = tmp_path / "split.nggb"
    fixture_dir = tmp_path / "split-fixture"
    json_out = tmp_path / "split-report.json"
    onnx.save(split_model, source_onnx)

    x = np.arange(24, dtype=np.float32).reshape(1, 4, 2, 3)
    expected0, expected1 = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={"y0": expected0, "y1": expected1},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_softmax_fp32_parity_passes(tmp_path: Path) -> None:
    softmax_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    softmax_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    softmax_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Softmax", ["x"], ["y"], name="softmax0", axis=-1)],
            "softmax_graph",
            [softmax_input],
            [softmax_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    softmax_model.ir_version = 10
    source_onnx = tmp_path / "softmax.onnx"
    model = tmp_path / "softmax.nggb"
    fixture_dir = tmp_path / "softmax-fixture"
    json_out = tmp_path / "softmax-report.json"
    onnx.save(softmax_model, source_onnx)

    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=x,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_transpose_rank3_fp32_parity_passes(tmp_path: Path) -> None:
    transpose_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 4])
    transpose_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4, 2])
    transpose_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Transpose", ["x"], ["y"], name="transpose0", perm=[0, 2, 1])],
            "transpose_graph",
            [transpose_input],
            [transpose_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    transpose_model.ir_version = 10
    source_onnx = tmp_path / "transpose-r3.onnx"
    model = tmp_path / "transpose-r3.nggb"
    fixture_dir = tmp_path / "transpose-r3-fixture"
    json_out = tmp_path / "transpose-r3-report.json"
    onnx.save(transpose_model, source_onnx)

    x = np.arange(8, dtype=np.float32).reshape(1, 2, 4)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_transpose_fp32_parity_passes(tmp_path: Path) -> None:
    transpose_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    transpose_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3, 2, 4])
    transpose_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Transpose", ["x"], ["y"], name="transpose0", perm=[0, 2, 1, 3])],
            "transpose_graph",
            [transpose_input],
            [transpose_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    transpose_model.ir_version = 10
    source_onnx = tmp_path / "transpose.onnx"
    model = tmp_path / "transpose.nggb"
    fixture_dir = tmp_path / "transpose-fixture"
    json_out = tmp_path / "transpose-report.json"
    onnx.save(transpose_model, source_onnx)

    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=x,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_transpose_fp32_non_self_inverse_perm_parity_passes(tmp_path: Path) -> None:
    transpose_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 3, 4])
    transpose_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3, 4, 2])
    transpose_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Transpose", ["x"], ["y"], name="transpose0", perm=[0, 2, 3, 1])],
            "transpose_graph_non_self_inverse",
            [transpose_input],
            [transpose_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    transpose_model.ir_version = 10
    source_onnx = tmp_path / "transpose-non-self-inverse.onnx"
    model = tmp_path / "transpose-non-self-inverse.nggb"
    fixture_dir = tmp_path / "transpose-non-self-inverse-fixture"
    json_out = tmp_path / "transpose-non-self-inverse-report.json"
    onnx.save(transpose_model, source_onnx)

    x = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=x,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_reshape_fp32_parity_passes(tmp_path: Path) -> None:
    reshape_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 6])
    reshape_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3, 4])
    shape = onh.from_array(np.array([1, 3, 4], dtype=np.int64), name="shape")
    reshape_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Reshape", ["x", "shape"], ["y"], name="reshape0")],
            "reshape_graph",
            [reshape_input],
            [reshape_output],
            [shape],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    reshape_model.ir_version = 10
    source_onnx = tmp_path / "reshape.onnx"
    model = tmp_path / "reshape.nggb"
    fixture_dir = tmp_path / "reshape-fixture"
    json_out = tmp_path / "reshape-report.json"
    onnx.save(reshape_model, source_onnx)

    x = np.arange(12, dtype=np.float32).reshape(1, 2, 6)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=x,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_sigmoid_fp32_parity_passes(tmp_path: Path) -> None:
    sig_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 4])
    sig_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 4])
    sig_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Sigmoid", ["x"], ["y"], name="sig0")],
            "sig_graph",
            [sig_input],
            [sig_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    sig_model.ir_version = 10
    source_onnx = tmp_path / "sigmoid.onnx"
    model = tmp_path / "sigmoid.nggb"
    fixture_dir = tmp_path / "sigmoid-fixture"
    json_out = tmp_path / "sigmoid-report.json"
    onnx.save(sig_model, source_onnx)

    x = np.array([[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 4.0, 8.0]]], dtype=np.float32)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=x,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_mul_rank3_fp32_parity_passes(tmp_path: Path) -> None:
    mul_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 4])
    mul_input2 = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 4])
    mul_output = oh.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1, 2, 4])
    mul_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Mul", ["x", "y"], ["z"], name="mul0")],
            "mul_graph_rank3",
            [mul_input, mul_input2],
            [mul_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    mul_model.ir_version = 10
    source_onnx = tmp_path / "mul-rank3.onnx"
    model = tmp_path / "mul-rank3.nggb"
    fixture_dir = tmp_path / "mul-rank3-fixture"
    json_out = tmp_path / "mul-rank3-report.json"
    onnx.save(mul_model, source_onnx)

    x = np.array([[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 4.0, 8.0]]], dtype=np.float32)
    y = np.array([[[2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0]]], dtype=np.float32)
    z = x * y
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x, "y": y},
        outputs={"z": z},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_mul_scalar_fp32_parity_passes(tmp_path: Path) -> None:
    mul_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 4])
    scalar_input = oh.make_tensor_value_info("s", onnx.TensorProto.FLOAT, [])
    mul_output = oh.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1, 2, 4])
    mul_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Mul", ["x", "s"], ["z"], name="mul0")],
            "mul_graph_scalar",
            [mul_input, scalar_input],
            [mul_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    mul_model.ir_version = 10
    source_onnx = tmp_path / "mul-scalar.onnx"
    model = tmp_path / "mul-scalar.nggb"
    fixture_dir = tmp_path / "mul-scalar-fixture"
    json_out = tmp_path / "mul-scalar-report.json"
    onnx.save(mul_model, source_onnx)

    x = np.array([[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 4.0, 8.0]]], dtype=np.float32)
    scalar = np.array(0.5, dtype=np.float32)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x, "s": scalar})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x, "s": scalar},
        outputs={"z": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_mul_model_scalar_fp32_parity_passes(tmp_path: Path) -> None:
    mul_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 4])
    mul_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 4])
    scale = onh.from_array(np.array(0.5, dtype=np.float32), name="scale")
    mul_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Mul", ["x", "scale"], ["y"], name="mul0")],
            "mul_graph",
            [mul_input],
            [mul_output],
            [scale],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    mul_model.ir_version = 10
    source_onnx = tmp_path / "mul-model-scalar.onnx"
    model = tmp_path / "mul-model-scalar.nggb"
    fixture_dir = tmp_path / "mul-model-scalar-fixture"
    json_out = tmp_path / "mul-model-scalar-report.json"
    onnx.save(mul_model, source_onnx)

    x = np.arange(8, dtype=np.float32).reshape(1, 2, 4)
    expected = ort.InferenceSession(
        str(source_onnx),
        providers=["CPUExecutionProvider"],
    ).run(None, {"x": x})[0]
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x},
        outputs={"y": expected},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(json_out.read_text())["row"]["parity_status"] == "passed"


def test_cli_fixture_driven_mul_fp32_parity_passes(tmp_path: Path) -> None:
    mul_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 2, 2])
    mul_input2 = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 2, 2])
    mul_output = oh.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1, 2, 2, 2])
    mul_model = oh.make_model(
        oh.make_graph(
            [oh.make_node("Mul", ["x", "y"], ["z"], name="mul0")],
            "mul_graph",
            [mul_input, mul_input2],
            [mul_output],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    mul_model.ir_version = 10
    source_onnx = tmp_path / "mul.onnx"
    model = tmp_path / "mul.nggb"
    fixture_dir = tmp_path / "mul-fixture"
    json_out = tmp_path / "mul-report.json"
    onnx.save(mul_model, source_onnx)

    x = np.array([[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]], dtype=np.float32)
    y = np.array([[[[2.0, 3.0], [4.0, 5.0]], [[6.0, 7.0], [8.0, 9.0]]]], dtype=np.float32)
    z = x * y
    fixture_manifest = _write_multi_fixture_manifest(
        fixture_dir,
        inputs={"x": x, "y": y},
        outputs={"z": z},
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"
    assert payload["row"]["max_abs_error"] == 0


def test_cli_fixture_driven_relu_fp32_parity_passes(tmp_path: Path) -> None:
    relu_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 2, 2])
    relu_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 2, 2])
    relu_model = oh.make_model(
        oh.make_graph([oh.make_node("Relu", ["x"], ["y"], name="relu0")], "relu_graph", [relu_input], [relu_output]),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    relu_model.ir_version = 10
    source_onnx = tmp_path / "relu.onnx"
    model = tmp_path / "relu.nggb"
    fixture_dir = tmp_path / "relu-fixture"
    json_out = tmp_path / "relu-report.json"
    onnx.save(relu_model, source_onnx)

    features = np.array([[[[-1.0, 2.0], [3.0, -4.0]], [[5.0, -6.0], [-7.0, 8.0]]]], dtype=np.float32)
    outputs = np.maximum(features, 0.0)
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=features,
        outputs=outputs,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"
    assert payload["row"]["max_abs_error"] == 0


def test_cli_fixture_driven_depthwise_conv_fp32_parity_passes(tmp_path: Path) -> None:
    conv_input = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 4, 4])
    conv_output = oh.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 1, 1])
    weight = onh.from_array(np.arange(18, dtype=np.float32).reshape(2, 1, 3, 3), name="w")
    bias = onh.from_array(np.array([0.25, -0.5], dtype=np.float32), name="b")
    conv_model = oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "Conv",
                    ["x", "w", "b"],
                    ["y"],
                    name="dw",
                    strides=[2, 2],
                    pads=[0, 0, 0, 0],
                    dilations=[1, 1],
                    group=2,
                )
            ],
            "dw_graph",
            [conv_input],
            [conv_output],
            [weight, bias],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    conv_model.ir_version = 10
    source_onnx = tmp_path / "dw.onnx"
    model = tmp_path / "dw.nggb"
    fixture_dir = tmp_path / "dw-fixture"
    json_out = tmp_path / "dw-report.json"
    onnx.save(conv_model, source_onnx)

    x = np.arange(32, dtype=np.float32).reshape(1, 2, 4, 4)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="x",
        output_name="y",
        features=x,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"
    assert payload["row"]["max_abs_error"] == 0


def test_cli_fixture_driven_conv_fp32_parity_passes(tmp_path: Path) -> None:
    conv_input = oh.make_tensor_value_info("pad", onnx.TensorProto.FLOAT, [1, 1, 4, 4])
    conv_output = oh.make_tensor_value_info("conv", onnx.TensorProto.FLOAT, [1, 2, 2, 2])
    weight = onh.from_array(np.arange(18, dtype=np.float32).reshape(2, 1, 3, 3), name="w")
    bias = onh.from_array(np.array([0.25, -0.5], dtype=np.float32), name="b")
    conv_model = oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "Conv",
                    ["pad", "w", "b"],
                    ["conv"],
                    name="conv0",
                    strides=[2, 2],
                    pads=[0, 0, 0, 0],
                    dilations=[1, 1],
                )
            ],
            "conv_graph",
            [conv_input],
            [conv_output],
            [weight, bias],
        ),
        opset_imports=[oh.make_operatorsetid("", 17)],
    )
    conv_model.ir_version = 10
    source_onnx = tmp_path / "conv.onnx"
    model = tmp_path / "conv.nggb"
    fixture_dir = tmp_path / "conv-fixture"
    json_out = tmp_path / "conv-report.json"
    onnx.save(conv_model, source_onnx)

    pad = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
    expected = ort.InferenceSession(str(source_onnx), providers=["CPUExecutionProvider"]).run(None, {"pad": pad})[0]
    fixture_manifest = _write_fixture_manifest(
        fixture_dir,
        input_name="pad",
        output_name="conv",
        features=pad,
        outputs=expected,
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(source_onnx),
            "--output",
            str(model),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    binary = _build_binary(tmp_path)
    run = subprocess.run(
        [
            str(binary),
            "--model",
            str(model),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--parity-abs-tol",
            "2e-5",
            "--json-out",
            str(json_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    payload = json.loads(json_out.read_text())
    assert payload["row"]["parity_status"] == "passed"
    assert payload["row"]["max_abs_error"] <= 2e-5


def test_cli_requires_model_argument(tmp_path: Path) -> None:
    binary = _build_binary(tmp_path)
    run = subprocess.run([str(binary), "--backend", "cpu"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert run.returncode == 1
    assert "--model is required" in run.stderr
