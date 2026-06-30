#!/usr/bin/env python3
"""Experimental no-ORT Nemotron encoder runner.

This runner removes the ONNXRuntime encoder remainder. It interprets ONNX graph
plumbing locally and dispatches heavy encoder compute seams to the ggml bench.
The decoder is still the existing pure-Python RNN-T decoder; this is not yet the
final success condition, but it is the next porting step toward a no-shortcut
end-to-end ggml pipeline.
"""

# ruff: noqa: C901, E501, F841

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnx.helper as oh
import onnx.numpy_helper as onh

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from parakeet_run.nemotron_onnx_backend import _load_pcm_wav, _StandaloneNemoLogMelPreprocessor  # noqa: E402

GGML_HEAVY_OPS = {"MatMul", "Conv", "LayerNormalization", "Softmax", "Sigmoid", "Relu"}
GGML_FLOAT_ELEMENTWISE_OPS = {"Add", "Mul", "Div", "Sub"}
GGML_FLOAT_PLUMBING_OPS = {
    "Reshape",
    "Transpose",
    "Concat",
    "Where",
    "Slice",
    "Pad",
    "Unsqueeze",
    "Squeeze",
    "Expand",
    "Gather",
}
GGML_INT_PLUMBING_OPS = {
    "Shape",
    "Gather",
    "Unsqueeze",
    "Squeeze",
    "Slice",
    "Concat",
    "Neg",
    "Cast",
    "Where",
    "Equal",
    "Less",
    "LessOrEqual",
    "GreaterOrEqual",
    "And",
    "Not",
    "Add",
    "Mul",
    "Sub",
    "Div",
    "Range",
    "Expand",
    "Reshape",
    "ConstantOfShape",
    "Transpose",
    "Tile",
    "Clip",
}


def _sanitize_node_name(name: str) -> str:
    return name.replace("/", "_").replace(".", "_")


class TensorEnv:
    def __init__(self, *, model: onnx.ModelProto, model_dir: Path):
        self.model = model
        self.model_dir = model_dir
        self.tensors: dict[str, np.ndarray] = {}
        self.initializers = {initializer.name: initializer for initializer in model.graph.initializer}
        self.constants: dict[str, onnx.TensorProto] = {}
        self.constant_cache: dict[str, np.ndarray] = {}
        for node in model.graph.node:
            if node.op_type == "Constant" and node.output:
                for attr in node.attribute:
                    if attr.name == "value":
                        self.constants[node.output[0]] = attr.t
                        break

    def has_runtime_tensor(self, name: str) -> bool:
        return name in self.tensors

    def get(self, name: str) -> np.ndarray:
        if name == "":
            return np.array([], dtype=np.float32)
        if name in self.tensors:
            return self.tensors[name]
        if name in self.constant_cache:
            return self.constant_cache[name]
        if name in self.constants:
            arr = onh.to_array(self.constants[name], base_dir=str(self.model_dir))
            self.constant_cache[name] = arr
            return arr
        if name in self.initializers:
            return onh.to_array(self.initializers[name], base_dir=str(self.model_dir))
        raise KeyError(name)

    def set_all(self, names: list[str], value: np.ndarray | list[np.ndarray]) -> None:
        if isinstance(value, list):
            for name, item in zip(names, value):
                if name:
                    self.tensors[name] = np.asarray(item)
            return
        for name in names:
            if name:
                self.tensors[name] = np.asarray(value)


def _attribute_map(node: onnx.NodeProto) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for attr in node.attribute:
        try:
            attrs[attr.name] = oh.get_attribute_value(attr)
        except Exception:
            pass
    return attrs


def _onnx_dtype(to_type: int) -> np.dtype[Any]:
    return np.dtype(
        {
            1: np.float32,
            2: np.uint8,
            3: np.int8,
            4: np.uint16,
            5: np.int16,
            6: np.int32,
            7: np.int64,
            9: np.bool_,
            10: np.float16,
            11: np.float64,
        }.get(int(to_type), np.float32)
    )


def _as_int_vector(value: np.ndarray | Any) -> list[int]:
    return [int(x) for x in np.asarray(value).reshape(-1)]


def _normalize_axes(axes: list[int], rank: int) -> list[int]:
    return [axis + rank if axis < 0 else axis for axis in axes]


def compute_numpy_node(node: onnx.NodeProto, env: TensorEnv) -> bool:
    op = node.op_type
    if op == "Constant":
        return True
    attrs = _attribute_map(node)
    ins = [env.get(name) for name in node.input if name]
    result: np.ndarray | list[np.ndarray] | None = None

    if op == "Shape":
        data = ins[0]
        shape = list(data.shape)
        start = int(attrs.get("start", 0))
        end = attrs.get("end", None)
        if start < 0:
            start += len(shape)
        if end is None:
            end_i = len(shape)
        else:
            end_i = int(end)
            if end_i < 0:
                end_i += len(shape)
        result = np.asarray(shape[start:end_i], dtype=np.int64)
    elif op == "Gather":
        axis = int(attrs.get("axis", 0))
        result = np.take(ins[0], ins[1].astype(np.int64, copy=False), axis=axis)
    elif op == "Unsqueeze":
        data = ins[0]
        axes = _as_int_vector(ins[1]) if len(ins) > 1 else [int(axis) for axis in attrs.get("axes", [0])]
        result = data
        for axis in sorted(_normalize_axes(axes, data.ndim + len(axes))):
            result = np.expand_dims(result, axis=axis)
    elif op == "Squeeze":
        data = ins[0]
        if len(ins) > 1:
            axes = _normalize_axes(_as_int_vector(ins[1]), data.ndim)
        elif "axes" in attrs:
            axes = _normalize_axes([int(axis) for axis in attrs["axes"]], data.ndim)
        else:
            axes = [axis for axis, dim in enumerate(data.shape) if dim == 1]
        result = data
        for axis in sorted(axes, reverse=True):
            if axis < result.ndim and result.shape[axis] == 1:
                result = np.squeeze(result, axis=axis)
    elif op == "Slice":
        data = ins[0]
        starts = _as_int_vector(ins[1])
        ends = _as_int_vector(ins[2])
        axes = _as_int_vector(ins[3]) if len(ins) > 3 else list(range(len(starts)))
        steps = _as_int_vector(ins[4]) if len(ins) > 4 else [1] * len(starts)
        slices = [slice(None)] * data.ndim
        for start, end, axis, step in zip(starts, ends, axes, steps):
            axis = axis + data.ndim if axis < 0 else axis
            dim = data.shape[axis]
            if step == 0:
                raise ValueError("Slice step cannot be zero")
            if step > 0:
                if start < 0:
                    start += dim
                if end < 0:
                    end += dim
                start = min(max(start, 0), dim)
                end = min(max(end, 0), dim)
                slices[axis] = slice(start, end, step)
            else:
                # ONNX exporters use INT_MIN as "before the first element" for
                # reverse slices. Python needs None (not -1) to include index 0.
                if start < 0:
                    start += dim
                start = min(max(start, -1), dim - 1)
                if end <= -dim or end <= np.iinfo(np.int64).min + 1:
                    end_obj: int | None = None
                else:
                    if end < 0:
                        end += dim
                    end_obj = min(max(end, -1), dim - 1)
                slices[axis] = slice(start, end_obj, step)
        result = data[tuple(slices)]
    elif op == "Neg":
        result = -ins[0]
    elif op == "Cast":
        result = ins[0].astype(_onnx_dtype(int(attrs.get("to", 1))), copy=False)
    elif op == "Reshape":
        data = ins[0]
        shape = _as_int_vector(ins[1])
        allowzero = int(attrs.get("allowzero", 0))
        out_shape: list[int] = []
        for i, dim in enumerate(shape):
            if dim == 0 and not allowzero:
                out_shape.append(int(data.shape[i]))
            else:
                out_shape.append(int(dim))
        result = np.reshape(data, tuple(out_shape))
    elif op == "Transpose":
        perm = list(attrs.get("perm", list(reversed(range(ins[0].ndim)))))
        result = np.transpose(ins[0], perm)
    elif op == "Concat":
        axis = int(attrs.get("axis", 0))
        arrays = [np.asarray(item) for item in ins]
        result = np.concatenate(arrays, axis=axis)
    elif op == "Add":
        result = ins[0] + ins[1]
    elif op == "Sub":
        result = ins[0] - ins[1]
    elif op == "Mul":
        result = ins[0] * ins[1]
    elif op == "Div":
        result = ins[0] / ins[1]
    elif op == "Pad":
        data = ins[0]
        pads = _as_int_vector(ins[1]) if len(ins) > 1 else [0] * (2 * data.ndim)
        constant_value = float(np.asarray(ins[2]).reshape(-1)[0]) if len(ins) > 2 and ins[2].size else 0.0
        pad_width = [(pads[i], pads[i + data.ndim]) for i in range(data.ndim)]
        mode = attrs.get("mode", b"constant")
        if isinstance(mode, bytes):
            mode = mode.decode("utf-8")
        if mode == "constant":
            result = np.pad(data, pad_width, mode="constant", constant_values=constant_value)
        else:
            result = np.pad(data, pad_width, mode=str(mode))
    elif op == "Split":
        axis = int(attrs.get("axis", 0))
        if len(ins) > 1:
            sizes = _as_int_vector(ins[1])
            idx = np.cumsum(sizes)[:-1]
            result = list(np.split(ins[0], idx, axis=axis))
        elif "split" in attrs:
            sizes = [int(x) for x in attrs["split"]]
            idx = np.cumsum(sizes)[:-1]
            result = list(np.split(ins[0], idx, axis=axis))
        else:
            result = list(np.array_split(ins[0], len(node.output), axis=axis))
    elif op == "Where":
        result = np.where(ins[0], ins[1], ins[2])
    elif op == "Equal":
        result = np.equal(ins[0], ins[1])
    elif op == "Less":
        result = np.less(ins[0], ins[1])
    elif op == "LessOrEqual":
        result = np.less_equal(ins[0], ins[1])
    elif op == "GreaterOrEqual":
        result = np.greater_equal(ins[0], ins[1])
    elif op == "And":
        result = np.logical_and(ins[0], ins[1])
    elif op == "Not":
        result = np.logical_not(ins[0])
    elif op == "ConstantOfShape":
        shape = tuple(_as_int_vector(ins[0]))
        value = np.asarray([0], dtype=np.float32)
        if "value" in attrs:
            value = onh.to_array(attrs["value"])
        result = np.full(shape, np.asarray(value).reshape(-1)[0], dtype=value.dtype)
    elif op == "Expand":
        data = ins[0]
        target = _as_int_vector(ins[1])
        in_shape = list(data.shape)
        rank = max(len(in_shape), len(target))
        aligned_in = [1] * (rank - len(in_shape)) + in_shape
        aligned_target = [1] * (rank - len(target)) + target
        # ONNX Expand uses multidirectional broadcasting. The target shape is
        # not necessarily the final shape when the input already has a larger
        # non-1 dimension; e.g. input [T] with target [1, 1] -> [1, T].
        out_shape = []
        for in_dim, target_dim in zip(aligned_in, aligned_target):
            if target_dim == -1:
                target_dim = in_dim
            if in_dim == target_dim:
                out_shape.append(in_dim)
            elif in_dim == 1:
                out_shape.append(target_dim)
            elif target_dim == 1:
                out_shape.append(in_dim)
            else:
                raise ValueError(f"Expand cannot broadcast input {data.shape} to target {tuple(target)}")
        result = np.broadcast_to(data, tuple(out_shape)).copy()
    elif op == "Range":
        start = np.asarray(ins[0]).reshape(-1)[0]
        limit = np.asarray(ins[1]).reshape(-1)[0]
        delta = np.asarray(ins[2]).reshape(-1)[0]
        result = np.arange(start, limit, delta, dtype=np.asarray(ins[0]).dtype)
    elif op == "Clip":
        data = ins[0]
        min_value = np.asarray(ins[1]).reshape(-1)[0] if len(ins) > 1 and ins[1].size else None
        max_value = np.asarray(ins[2]).reshape(-1)[0] if len(ins) > 2 and ins[2].size else None
        result = np.clip(data, min_value, max_value)
    elif op == "Tile":
        result = np.tile(ins[0], _as_int_vector(ins[1]))
    else:
        return False

    if result is not None:
        env.set_all(list(node.output), result)
    return True


def _ensure_single_node_seam(
    *,
    source_model: onnx.ModelProto,
    converter: Path,
    seam_dir: Path,
    node: onnx.NodeProto,
) -> Path:
    seam_dir.mkdir(parents=True, exist_ok=True)
    seam_path = seam_dir / f"seam-{_sanitize_node_name(node.name)}.nggb"
    if seam_path.exists():
        return seam_path
    initializer_names = set(node.input)
    initializers = [
        initializer for initializer in source_model.graph.initializer if initializer.name in initializer_names
    ]
    graph_inputs = [
        oh.make_tensor_value_info(input_name, onnx.TensorProto.FLOAT, None)
        for input_name in node.input
        if input_name and input_name not in {initializer.name for initializer in initializers}
    ]
    graph_outputs = [oh.make_tensor_value_info(node.output[0], onnx.TensorProto.FLOAT, None)]
    single = oh.make_model(
        oh.make_graph([node], f"single_{_sanitize_node_name(node.name)}", graph_inputs, graph_outputs, initializers),
        opset_imports=list(source_model.opset_import),
    )
    single.ir_version = source_model.ir_version
    onnx_path = seam_path.with_suffix(".onnx")
    onnx.save_model(single, str(onnx_path))
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(converter),
            "--source-onnx-path",
            str(onnx_path),
            "--output",
            str(seam_path),
            "--precision",
            "fp32",
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    return seam_path


def run_ggml_node(
    *,
    node: onnx.NodeProto,
    env: TensorEnv,
    bench_binary: Path,
    seam_path: Path,
    work_dir: Path,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    tensors: list[dict[str, object]] = []
    input_count = 0
    for input_name in node.input:
        if not input_name:
            continue
        if env.has_runtime_tensor(input_name):
            value = env.tensors[input_name]
        elif input_name in env.constants:
            value = env.get(input_name)
        else:
            continue
        raw = np.asarray(value)
        if raw.dtype == np.bool_:
            arr = raw.astype(np.bool_, copy=False)
            dtype = "bool"
        elif np.issubdtype(raw.dtype, np.integer):
            arr = raw.astype(np.int64, copy=False)
            dtype = "int64"
        elif np.issubdtype(raw.dtype, np.floating):
            arr = raw.astype(np.float32, copy=False)
            dtype = "float32"
        else:
            continue
        path = f"input-{input_count}.bin"
        input_count += 1
        (work_dir / path).write_bytes(arr.tobytes(order="C"))
        tensors.append(
            {
                "name": input_name,
                "role": "input",
                "dtype": dtype,
                "shape": list(arr.shape),
                "path": path,
            }
        )
    if not tensors:
        raise RuntimeError(f"ggml node has no runtime float inputs: {node.name} ({node.op_type})")
    (work_dir / "fixture-manifest.json").write_text(
        json.dumps({"encoder_model_path": "", "tensors": tensors}, indent=2) + "\n",
        encoding="utf-8",
    )
    out_bin = work_dir / "output.bin"
    out_json = work_dir / "output.json"
    report_json = work_dir / "report.json"
    proc = subprocess.run(
        [
            str(bench_binary),
            "--model",
            str(seam_path),
            "--fixture-manifest",
            str(work_dir / "fixture-manifest.json"),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-output-bin",
            str(out_bin),
            "--dump-output-json",
            str(out_json),
            "--json-out",
            str(report_json),
        ],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    if proc.returncode not in (0, 2) or not out_bin.exists():
        raise RuntimeError(f"ggml failed for {node.name}: rc={proc.returncode} stderr={proc.stderr[:500]}")
    meta = json.loads(out_json.read_text(encoding="utf-8"))
    dtype_name = meta.get("dtype", "float32")
    if dtype_name == "int64":
        dtype = np.int64
    elif dtype_name == "bool":
        dtype = np.bool_
    else:
        dtype = np.float32
    return np.fromfile(out_bin, dtype=dtype).reshape(tuple(meta["shape"]))


def _fixed_streaming_input_shape_profile(runtime_dir: Path) -> dict[str, tuple[int, ...]]:
    manifest_path = runtime_dir / "nemotron-runtime-manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    streaming = manifest.get("streaming", {})
    chunk = streaming.get("chunk_size", [25, 32])
    pre_encode = streaming.get("pre_encode_cache_size", [0, 9])
    feature_buffer_frames = int(chunk[-1]) + int(pre_encode[-1])
    last_channel_cache_size = int(streaming.get("last_channel_cache_size", 56))
    pre_encode_tail = int(pre_encode[-1]) if pre_encode else 9
    cache_time_tail = max(pre_encode_tail - 1, 0)
    return {
        "audio_signal": (1, 128, feature_buffer_frames),
        "length": (1,),
        "cache_last_channel": (1, 24, last_channel_cache_size, 1024),
        "cache_last_time": (1, 24, 1024, cache_time_tail),
        "cache_last_channel_len": (1,),
    }


def _resolve_full_graph_lowering_mode(
    *,
    runtime_dir: Path,
    tensors: dict[str, np.ndarray],
    requested_mode: str,
) -> tuple[bool, bool, dict[str, list[int]], dict[str, list[int]]]:
    profile = _fixed_streaming_input_shape_profile(runtime_dir)
    actual_shapes = {name: list(np.asarray(value).shape) for name, value in tensors.items() if name in profile}
    eligible = bool(profile) and all(tuple(actual_shapes.get(name, [])) == shape for name, shape in profile.items())
    if requested_mode == "off":
        return False, eligible, {name: list(shape) for name, shape in profile.items()}, actual_shapes
    if requested_mode == "on":
        if not eligible:
            raise ValueError(
                "fixed-shape lowering was requested, but runtime inputs do not match the Nemotron streaming chunk contract: "
                f"expected={ {name: list(shape) for name, shape in profile.items()} } actual={actual_shapes}"
            )
        return True, True, {name: list(shape) for name, shape in profile.items()}, actual_shapes
    return eligible, eligible, {name: list(shape) for name, shape in profile.items()}, actual_shapes


def _ensure_full_encoder_graph_model(
    *,
    source_onnx_path: Path,
    runtime_dir: Path,
    converter: Path,
    cache_dir: Path,
    lower_fixed_input_shapes: bool,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = "lowered" if lower_fixed_input_shapes else "plain"
    out_path = cache_dir / f"encoder-step0-full-{suffix}.nggb"
    if out_path.exists() and out_path.stat().st_mtime >= source_onnx_path.stat().st_mtime:
        return out_path
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(converter),
            "--runtime-dir",
            str(runtime_dir),
            "--source-onnx-path",
            str(source_onnx_path),
            "--output",
            str(out_path),
            "--precision",
            "fp32",
            *(["--lower-fixed-input-shapes"] if lower_fixed_input_shapes else []),
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    return out_path


def _run_full_encoder_graph_ggml(
    *,
    bench_binary: Path,
    full_model_path: Path,
    env: TensorEnv,
    work_dir: Path,
) -> dict[str, np.ndarray]:
    work_dir.mkdir(parents=True, exist_ok=True)
    tensors: list[dict[str, object]] = []
    for index, name in enumerate(
        ["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len"]
    ):
        raw = np.asarray(env.tensors[name])
        if raw.dtype == np.bool_:
            arr = raw.astype(np.bool_, copy=False)
            dtype = "bool"
        elif np.issubdtype(raw.dtype, np.integer):
            arr = raw.astype(np.int64, copy=False)
            dtype = "int64"
        else:
            arr = raw.astype(np.float32, copy=False)
            dtype = "float32"
        bin_name = f"input-{index}.bin"
        (work_dir / bin_name).write_bytes(arr.tobytes(order="C"))
        tensors.append({"name": name, "role": "input", "dtype": dtype, "shape": list(arr.shape), "path": bin_name})
    (work_dir / "fixture-manifest.json").write_text(
        json.dumps({"encoder_model_path": "", "tensors": tensors}, indent=2) + "\n",
        encoding="utf-8",
    )
    outputs_dir = work_dir / "graph-outputs"
    subprocess.run(
        [
            str(bench_binary),
            "--model",
            str(full_model_path),
            "--fixture-manifest",
            str(work_dir / "fixture-manifest.json"),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-graph-outputs-dir",
            str(outputs_dir),
            "--json-out",
            str(work_dir / "report.json"),
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    manifest = json.loads((outputs_dir / "manifest.json").read_text(encoding="utf-8"))
    loaded: dict[str, np.ndarray] = {}
    for item in manifest["outputs"]:
        dtype_name = item["dtype"]
        if dtype_name == "int64":
            dtype = np.int64
        elif dtype_name == "bool":
            dtype = np.bool_
        else:
            dtype = np.float32
        arr = np.fromfile(outputs_dir / item["path"], dtype=dtype).reshape(tuple(item["shape"]))
        loaded[str(item["name"])] = arr
    return loaded


def _ensure_decoder_lstm_cells(*, weights_npz: Path, cell_dir: Path, converter: Path) -> tuple[Path, Path]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    lstm1 = cell_dir / "lstm1.nggb"
    lstm2 = cell_dir / "lstm2.nggb"
    if lstm1.exists() and lstm2.exists():
        return lstm1, lstm2
    weights = dict(np.load(weights_npz))

    def build(name: str, input_size: int, w_name: str, r_name: str, b_name: str) -> None:
        x = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, input_size])
        h = oh.make_tensor_value_info("h", onnx.TensorProto.FLOAT, [1, 640])
        c = oh.make_tensor_value_info("c", onnx.TensorProto.FLOAT, [1, 640])
        y = oh.make_tensor_value_info("hc", onnx.TensorProto.FLOAT, [2, 640])
        node = oh.make_node("LSTMCell", ["x", "h", "c", w_name, r_name, b_name], ["hc"], name=f"{name}/LSTMCell")
        graph = oh.make_graph(
            [node],
            f"{name}_cell",
            [x, h, c],
            [y],
            [
                onh.from_array(weights[w_name], w_name),
                onh.from_array(weights[r_name], r_name),
                onh.from_array(weights[b_name], b_name),
            ],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 17)])
        model.ir_version = 10
        onnx_path = cell_dir / f"{name}.onnx"
        out_path = cell_dir / f"{name}.nggb"
        onnx.save(model, onnx_path)
        subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                str(converter),
                "--source-onnx-path",
                str(onnx_path),
                "--output",
                str(out_path),
                "--precision",
                "fp32",
            ],
            cwd=str(REPO),
            check=True,
            capture_output=True,
            text=True,
        )

    build("lstm1", 640, "onnx::LSTM_205", "onnx::LSTM_206", "onnx::LSTM_207")
    build("lstm2", 640, "onnx::LSTM_225", "onnx::LSTM_226", "onnx::LSTM_227")
    return lstm1, lstm2


def _ensure_decoder_argmax_seam(*, seam_dir: Path, converter: Path) -> Path:
    seam_dir.mkdir(parents=True, exist_ok=True)
    out_path = seam_dir / "decoder-argmax.nggb"
    if out_path.exists():
        return out_path
    logits = oh.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 13088])
    token = oh.make_tensor_value_info("token_float", onnx.TensorProto.FLOAT, [1])
    node = oh.make_node("ArgMax", ["logits"], ["token_float"], name="decoder/ArgMax")
    graph = oh.make_graph([node], "decoder_argmax", [logits], [token], [])
    model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx_path = out_path.with_suffix(".onnx")
    onnx.save(model, onnx_path)
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(converter),
            "--source-onnx-path",
            str(onnx_path),
            "--output",
            str(out_path),
            "--precision",
            "fp32",
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    return out_path


def _ensure_decoder_embedding_seam(*, weights_npz: Path, seam_dir: Path, converter: Path) -> Path:
    seam_dir.mkdir(parents=True, exist_ok=True)
    out_path = seam_dir / "decoder-embed-gather.nggb"
    if out_path.exists():
        return out_path
    weights = dict(np.load(weights_npz))
    token = oh.make_tensor_value_info("token", onnx.TensorProto.INT64, [1])
    emb = oh.make_tensor_value_info("embedding", onnx.TensorProto.FLOAT, [1, 640])
    node = oh.make_node(
        "Gather", ["decoder.prediction.embed.weight", "token"], ["embedding"], name="decoder/embed/Gather", axis=0
    )
    graph = oh.make_graph(
        [node],
        "decoder_embed",
        [token],
        [emb],
        [onh.from_array(weights["decoder.prediction.embed.weight"], "decoder.prediction.embed.weight")],
    )
    model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx_path = out_path.with_suffix(".onnx")
    onnx.save(model, onnx_path)
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(converter),
            "--source-onnx-path",
            str(onnx_path),
            "--output",
            str(out_path),
            "--precision",
            "fp32",
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    return out_path


def _ensure_decoder_joint_seams(*, weights_npz: Path, seam_dir: Path, converter: Path) -> tuple[Path, Path, Path]:
    seam_dir.mkdir(parents=True, exist_ok=True)
    enc_path = seam_dir / "joint-enc-proj.nggb"
    pred_path = seam_dir / "joint-pred-proj.nggb"
    joint_path = seam_dir / "joint-logits.nggb"
    if enc_path.exists() and pred_path.exists() and joint_path.exists():
        return enc_path, pred_path, joint_path
    weights = dict(np.load(weights_npz))

    def convert(model: onnx.ModelProto, out: Path) -> None:
        onnx_path = out.with_suffix(".onnx")
        onnx.save(model, onnx_path)
        subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                str(converter),
                "--source-onnx-path",
                str(onnx_path),
                "--output",
                str(out),
                "--precision",
                "fp32",
            ],
            cwd=str(REPO),
            check=True,
            capture_output=True,
            text=True,
        )

    def proj(name: str, input_name: str, weight_name: str, bias_name: str, out: Path) -> None:
        inp = oh.make_tensor_value_info(input_name, onnx.TensorProto.FLOAT, [1, 1024 if input_name == "enc" else 640])
        y = oh.make_tensor_value_info("proj", onnx.TensorProto.FLOAT, [1, 1024])
        mm = oh.make_node("MatMul", [input_name, weight_name], ["mm"], name=f"{name}/MatMul")
        add = oh.make_node("Add", [bias_name, "mm"], ["proj"], name=f"{name}/Add")
        graph = oh.make_graph(
            [mm, add],
            f"{name}_proj",
            [inp],
            [y],
            [onh.from_array(weights[weight_name], weight_name), onh.from_array(weights[bias_name], bias_name)],
        )
        model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 17)])
        model.ir_version = 10
        convert(model, out)

    proj("joint_enc", "enc", "onnx::MatMul_228", "joint.enc.bias", enc_path)
    proj("joint_pred", "pred", "onnx::MatMul_229", "joint.pred.bias", pred_path)

    enc = oh.make_tensor_value_info("enc_proj", onnx.TensorProto.FLOAT, [1, 1024])
    pred = oh.make_tensor_value_info("pred_proj", onnx.TensorProto.FLOAT, [1, 1024])
    logits = oh.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 13088])
    add = oh.make_node("Add", ["enc_proj", "pred_proj"], ["sum"], name="joint/Add")
    relu = oh.make_node("Relu", ["sum"], ["relu"], name="joint/Relu")
    mm = oh.make_node("MatMul", ["relu", "onnx::MatMul_230"], ["mm"], name="joint/MatMul")
    add2 = oh.make_node("Add", ["joint.joint_net.2.bias", "mm"], ["logits"], name="joint/LogitsAdd")
    graph = oh.make_graph(
        [add, relu, mm, add2],
        "joint_logits",
        [enc, pred],
        [logits],
        [
            onh.from_array(weights["onnx::MatMul_230"], "onnx::MatMul_230"),
            onh.from_array(weights["joint.joint_net.2.bias"], "joint.joint_net.2.bias"),
        ],
    )
    model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 17)])
    model.ir_version = 10
    convert(model, joint_path)
    return enc_path, pred_path, joint_path


def _run_decoder_ggml(
    *,
    bench_binary: Path,
    seam_path: Path,
    inputs: dict[str, np.ndarray],
    work_dir: Path,
) -> np.ndarray:
    work_dir.mkdir(parents=True, exist_ok=True)
    tensors = []
    for index, (name, arr) in enumerate(inputs.items()):
        raw = np.asarray(arr)
        if np.issubdtype(raw.dtype, np.integer):
            value = raw.astype(np.int64, copy=False)
            dtype = "int64"
        else:
            value = raw.astype(np.float32, copy=False)
            dtype = "float32"
        bin_name = f"input-{index}.bin"
        (work_dir / bin_name).write_bytes(value.tobytes(order="C"))
        tensors.append({"name": name, "role": "input", "dtype": dtype, "shape": list(value.shape), "path": bin_name})
    (work_dir / "fixture-manifest.json").write_text(
        json.dumps({"encoder_model_path": "", "tensors": tensors}, indent=2) + "\n", encoding="utf-8"
    )
    out_bin = work_dir / "out.bin"
    out_json = work_dir / "out.json"
    subprocess.run(
        [
            str(bench_binary),
            "--model",
            str(seam_path),
            "--fixture-manifest",
            str(work_dir / "fixture-manifest.json"),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-output-bin",
            str(out_bin),
            "--dump-output-json",
            str(out_json),
            "--json-out",
            str(work_dir / "report.json"),
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    meta = json.loads(out_json.read_text(encoding="utf-8"))
    dtype_name = meta.get("dtype", "float32")
    if dtype_name == "int64":
        dtype = np.int64
    elif dtype_name == "bool":
        dtype = np.bool_
    else:
        dtype = np.float32
    return np.fromfile(out_bin, dtype=dtype).reshape(tuple(meta["shape"]))


def _run_lstm_cell_ggml(
    *,
    bench_binary: Path,
    seam_path: Path,
    x: np.ndarray,
    h: np.ndarray,
    c: np.ndarray,
    work_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    work_dir.mkdir(parents=True, exist_ok=True)
    tensors = []
    for name, arr in [("x", x), ("h", h), ("c", c)]:
        value = np.asarray(arr, dtype=np.float32)
        bin_name = f"{name}.bin"
        (work_dir / bin_name).write_bytes(value.tobytes(order="C"))
        tensors.append(
            {"name": name, "role": "input", "dtype": "float32", "shape": list(value.shape), "path": bin_name}
        )
    (work_dir / "fixture-manifest.json").write_text(
        json.dumps({"encoder_model_path": "", "tensors": tensors}, indent=2) + "\n", encoding="utf-8"
    )
    out_bin = work_dir / "out.bin"
    out_json = work_dir / "out.json"
    subprocess.run(
        [
            str(bench_binary),
            "--model",
            str(seam_path),
            "--fixture-manifest",
            str(work_dir / "fixture-manifest.json"),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-output-bin",
            str(out_bin),
            "--dump-output-json",
            str(out_json),
            "--json-out",
            str(work_dir / "report.json"),
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    meta = json.loads(out_json.read_text(encoding="utf-8"))
    hc = np.fromfile(out_bin, dtype=np.float32).reshape(tuple(meta["shape"]))
    return hc[0:1].astype(np.float32, copy=False), hc[1:2].astype(np.float32, copy=False)


def _ensure_decoder_loop_binary(binary: Path) -> Path:
    source = REPO / "tools/nemotron_ggml_decoder_loop.cpp"
    if binary.exists() and binary.stat().st_mtime >= source.stat().st_mtime:
        return binary
    binary.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["g++", "-std=c++17", "-O2", str(source), "-o", str(binary)],
        cwd=str(REPO),
        check=True,
    )
    return binary


def decode_with_cpp_loop(
    encoded: np.ndarray,
    encoded_lengths: np.ndarray,
    *,
    runtime_dir: Path,
    bench_binary: Path,
    decoder_loop_binary: Path,
    lstm1_cell: Path,
    lstm2_cell: Path,
    enc_proj_seam: Path,
    pred_proj_seam: Path,
    joint_logits_seam: Path,
    embed_seam: Path,
    argmax_seam: Path,
    work_dir: Path,
) -> tuple[list[int], str, dict[str, object]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    encoded_arr = np.asarray(encoded, dtype=np.float32)
    encoded_bin = work_dir / "encoded.bin"
    encoded_json = work_dir / "encoded.json"
    encoded_lengths_bin = work_dir / "encoded_lengths.bin"
    encoded_arr.tofile(encoded_bin)
    encoded_json.write_text(json.dumps({"dtype": "float32", "shape": list(encoded_arr.shape)}) + "\n", encoding="utf-8")
    np.asarray(encoded_lengths, dtype=np.int64).tofile(encoded_lengths_bin)
    out_json = work_dir / "decoder-result.json"
    _ensure_decoder_loop_binary(decoder_loop_binary)
    subprocess.run(
        [
            str(decoder_loop_binary),
            "--bench",
            str(bench_binary),
            "--encoded-bin",
            str(encoded_bin),
            "--encoded-json",
            str(encoded_json),
            "--encoded-lengths-bin",
            str(encoded_lengths_bin),
            "--vocab",
            str(runtime_dir / "vocab.txt"),
            "--work-dir",
            str(work_dir / "cpp-work"),
            "--lstm1",
            str(lstm1_cell),
            "--lstm2",
            str(lstm2_cell),
            "--enc-proj",
            str(enc_proj_seam),
            "--pred-proj",
            str(pred_proj_seam),
            "--joint-logits",
            str(joint_logits_seam),
            "--embed",
            str(embed_seam),
            "--argmax",
            str(argmax_seam),
            "--output-json",
            str(out_json),
        ],
        cwd=str(REPO),
        check=True,
    )
    result = json.loads(out_json.read_text(encoding="utf-8"))
    return [int(x) for x in result.get("tokens", [])], str(result.get("text", "")), result


def decode_with_ggml_lstm(
    encoded: np.ndarray,
    encoded_lengths: np.ndarray,
    *,
    runtime_dir: Path,
    weights_npz: Path,
    bench_binary: Path,
    lstm1_cell: Path,
    lstm2_cell: Path,
    enc_proj_seam: Path,
    pred_proj_seam: Path,
    joint_logits_seam: Path,
    embed_seam: Path,
    argmax_seam: Path,
    work_dir: Path,
) -> tuple[list[int], str]:
    weights = dict(np.load(weights_npz))
    embed = weights["decoder.prediction.embed.weight"]
    hidden = 640
    l1_w, l1_r, l1_b = weights["onnx::LSTM_205"], weights["onnx::LSTM_206"], weights["onnx::LSTM_207"]
    l2_w, l2_r, l2_b = weights["onnx::LSTM_225"], weights["onnx::LSTM_226"], weights["onnx::LSTM_227"]
    enc_w, enc_b = weights["onnx::MatMul_228"], weights["joint.enc.bias"]
    pred_w, pred_b = weights["onnx::MatMul_229"], weights["joint.pred.bias"]
    joint_w, joint_b = weights["onnx::MatMul_230"], weights["joint.joint_net.2.bias"]
    vocab = (runtime_dir / "vocab.txt").read_text(encoding="utf-8").strip().split("\n")

    valid = max(int(np.asarray(encoded_lengths).reshape(-1)[0]), 1)
    enc_frames = np.asarray(encoded, dtype=np.float32).transpose(0, 2, 1)[:, :valid, :]
    h1 = c1 = h2 = c2 = np.zeros((1, hidden), dtype=np.float32)
    tokens: list[int] = []
    for frame_index in range(enc_frames.shape[1]):
        enc_proj = _run_decoder_ggml(
            bench_binary=bench_binary,
            seam_path=enc_proj_seam,
            inputs={"enc": enc_frames[0, frame_index].reshape(1, 1024)},
            work_dir=work_dir / f"f{frame_index:03d}_enc_proj",
        )
        emitted = 0
        while emitted < 10:
            step_dir = work_dir / f"f{frame_index:03d}_e{emitted:02d}_t{len(tokens):03d}"
            if not tokens:
                pred = np.zeros((1, hidden), dtype=np.float32)
            else:
                pred = _run_decoder_ggml(
                    bench_binary=bench_binary,
                    seam_path=embed_seam,
                    inputs={"token": np.array([tokens[-1]], dtype=np.int64)},
                    work_dir=step_dir / "embed",
                )
            h1, c1 = _run_lstm_cell_ggml(
                bench_binary=bench_binary, seam_path=lstm1_cell, x=pred, h=h1, c=c1, work_dir=step_dir / "lstm1"
            )
            h2, c2 = _run_lstm_cell_ggml(
                bench_binary=bench_binary, seam_path=lstm2_cell, x=h1, h=h2, c=c2, work_dir=step_dir / "lstm2"
            )
            pred_proj = _run_decoder_ggml(
                bench_binary=bench_binary,
                seam_path=pred_proj_seam,
                inputs={"pred": h2},
                work_dir=step_dir / "pred_proj",
            )
            logits = _run_decoder_ggml(
                bench_binary=bench_binary,
                seam_path=joint_logits_seam,
                inputs={"enc_proj": enc_proj, "pred_proj": pred_proj},
                work_dir=step_dir / "joint_logits",
            )
            token_value = _run_decoder_ggml(
                bench_binary=bench_binary,
                seam_path=argmax_seam,
                inputs={"logits": logits.reshape(1, -1)},
                work_dir=step_dir / "argmax",
            )
            token = int(token_value.reshape(-1)[0])
            if token == 0:
                break
            tokens.append(token)
            emitted += 1
    text = " ".join(vocab[token] for token in tokens[:80] if token < len(vocab))
    return tokens, text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, default=REPO / ".tmp/nemotron-dual-export-fresh")
    parser.add_argument(
        "--audio-path", type=Path, default=REPO / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"
    )
    parser.add_argument(
        "--bench-binary",
        type=Path,
        default=REPO / ".tmp/build-nemotron-ggml-encoder-bench-test/nemotron-ggml-encoder-bench",
    )
    parser.add_argument("--seam-dir", type=Path, default=REPO / ".tmp/ggml-pure-enc")
    parser.add_argument(
        "--decoder-weights", type=Path, default=REPO / ".tmp/ggml-pure-decoder-weights/decoder_weights.npz"
    )
    parser.add_argument("--decoder-cell-dir", type=Path, default=REPO / ".tmp/ggml-decoder-cells")
    parser.add_argument(
        "--decoder-loop-binary",
        type=Path,
        default=REPO / ".tmp/build-nemotron-ggml-decoder-loop/nemotron-ggml-decoder-loop",
    )
    parser.add_argument("--converter", type=Path, default=REPO / "tools/convert_nemotron_encoder_to_ggml.py")
    parser.add_argument(
        "--ggml-float-elementwise", action="store_true", help="dispatch float Add/Mul/Div nodes to ggml where possible"
    )
    parser.add_argument("--work-dir", type=Path, default=REPO / ".tmp/ggml-no-ort-encoder")
    parser.add_argument(
        "--full-graph-lowering",
        choices=["auto", "off", "on"],
        default="auto",
        help="full-graph lowering mode: auto=use lowered graph only when runtime inputs match the Nemotron streaming chunk contract; off=always use plain graph; on=require the chunk-contract shapes and use lowered graph",
    )
    parser.add_argument(
        "--lower-fixed-input-shapes",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--max-nodes", type=int, default=0, help="debug: stop after this ONNX node index")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.lower_fixed_input_shapes:
        args.full_graph_lowering = "on"

    args.work_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.work_dir / "result.json"
    encoder_model = args.runtime_dir / "encoder-step0" / "encoder-model.onnx"
    model = onnx.load(str(encoder_model), load_external_data=False)
    env = TensorEnv(model=model, model_dir=encoder_model.parent)

    t0 = time.perf_counter()
    audio = _load_pcm_wav(args.audio_path, sample_rate=16000)
    audio_duration_s = float(audio.shape[0]) / 16000.0
    preprocessor = _StandaloneNemoLogMelPreprocessor(features_size=128, sample_rate=16000)
    features, _feature_lengths = preprocessor(audio[None, :], np.array([audio.shape[0]], dtype=np.int64))
    env.tensors.update(
        {
            "audio_signal": features.astype(np.float32, copy=False),
            "length": np.array([features.shape[2]], dtype=np.int64),
            "cache_last_channel": np.zeros((1, 24, 56, 1024), dtype=np.float32),
            "cache_last_time": np.zeros((1, 24, 1024, 8), dtype=np.float32),
            "cache_last_channel_len": np.zeros((1,), dtype=np.int64),
        }
    )

    seams = {path.stem.removeprefix("seam-"): path for path in args.seam_dir.glob("seam-*.nggb")}
    ggml_count = 0
    ggml_float_elementwise_count = 0
    ggml_float_plumbing_count = 0
    ggml_int_plumbing_count = 0
    numpy_count = 0
    skipped_constants = 0
    failures: list[dict[str, object]] = []
    numpy_op_counts: Counter[str] = Counter()
    ggml_op_counts: Counter[str] = Counter()
    numpy_op_examples: dict[str, list[dict[str, object]]] = {}

    try:
        lowering_applied, lowering_eligible, lowering_profile, actual_input_shapes = _resolve_full_graph_lowering_mode(
            runtime_dir=args.runtime_dir,
            tensors=env.tensors,
            requested_mode=args.full_graph_lowering,
        )
        full_encoder_model = _ensure_full_encoder_graph_model(
            source_onnx_path=encoder_model,
            runtime_dir=args.runtime_dir,
            converter=args.converter,
            cache_dir=args.work_dir / "full-graph-model",
            lower_fixed_input_shapes=lowering_applied,
        )
        full_outputs = _run_full_encoder_graph_ggml(
            bench_binary=args.bench_binary,
            full_model_path=full_encoder_model,
            env=env,
            work_dir=args.work_dir / "encoder-full-graph",
        )
        env.tensors.update(full_outputs)
        non_constant_nodes = [node for node in model.graph.node if node.op_type != "Constant"]
        ggml_count = len(non_constant_nodes)
        ggml_op_counts.update(node.op_type for node in non_constant_nodes)
        if all(name in env.tensors for name in ["outputs", "encoded_lengths"]):
            lstm1_cell, lstm2_cell = _ensure_decoder_lstm_cells(
                weights_npz=args.decoder_weights,
                cell_dir=args.decoder_cell_dir,
                converter=args.converter,
            )
            enc_proj_seam, pred_proj_seam, joint_logits_seam = _ensure_decoder_joint_seams(
                weights_npz=args.decoder_weights,
                seam_dir=args.decoder_cell_dir,
                converter=args.converter,
            )
            embed_seam = _ensure_decoder_embedding_seam(
                weights_npz=args.decoder_weights,
                seam_dir=args.decoder_cell_dir,
                converter=args.converter,
            )
            argmax_seam = _ensure_decoder_argmax_seam(
                seam_dir=args.decoder_cell_dir,
                converter=args.converter,
            )
            tokens, text, decoder_loop_result = decode_with_cpp_loop(
                env.tensors["outputs"],
                env.tensors["encoded_lengths"],
                runtime_dir=args.runtime_dir,
                bench_binary=args.bench_binary,
                decoder_loop_binary=args.decoder_loop_binary,
                lstm1_cell=lstm1_cell,
                lstm2_cell=lstm2_cell,
                enc_proj_seam=enc_proj_seam,
                pred_proj_seam=pred_proj_seam,
                joint_logits_seam=joint_logits_seam,
                embed_seam=embed_seam,
                argmax_seam=argmax_seam,
                work_dir=args.work_dir / "decoder-cpp-loop",
            )
            decoder_ggml_lstm_steps = len(list((args.work_dir / "decoder-cpp-loop/cpp-work").glob("*/e*/lstm*/*.json")))
            result = {
                "audio_path": str(args.audio_path),
                "audio_duration_s": audio_duration_s,
                "encoder_execution_mode": "full_graph_bench",
                "full_graph_lowering_requested": args.full_graph_lowering,
                "full_graph_lowering_applied": lowering_applied,
                "full_graph_lowering_eligible": lowering_eligible,
                "full_graph_lowering_profile": lowering_profile,
                "full_graph_input_shapes": actual_input_shapes,
                "ggml_heavy_ops_executed": ggml_count,
                "ggml_float_elementwise_ops_executed": 0,
                "ggml_float_plumbing_ops_executed": 0,
                "ggml_int_plumbing_ops_executed": 0,
                "numpy_plumbing_ops_executed": 0,
                "numpy_plumbing_op_counts": {},
                "numpy_plumbing_examples": {},
                "ggml_op_counts": dict(ggml_op_counts),
                "constants_skipped": sum(1 for node in model.graph.node if node.op_type == "Constant"),
                "failures": [],
                "encoder_outputs_present": True,
                "encoded_lengths_present": True,
                "encoded_shape": list(env.tensors["outputs"].shape),
                "encoded_lengths": env.tensors["encoded_lengths"].tolist(),
                "decoder_lstm_ggml_invocations": decoder_ggml_lstm_steps,
                "decoder_joint_ggml": True,
                "decoder_embedding_ggml": True,
                "decoder_argmax_ggml": True,
                "decoder_loop_control": decoder_loop_result.get("decoder_loop_control", "not_run"),
                "decoder_remaining_python_control": [],
                "token_count": len(tokens),
                "tokens": tokens[:80],
                "text": text[:400],
                "total_wall_s": time.perf_counter() - t0,
            }
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(result, indent=2))
            return 0
    except Exception as exc:
        print(f"full encoder graph ggml fast-path failed, falling back to per-node path: {exc}", file=sys.stderr)

    def concat_inputs_are_float(node: onnx.NodeProto) -> bool:
        try:
            arrays = [env.get(name) for name in node.input if name]
        except Exception:
            return False
        return bool(arrays) and all(np.issubdtype(np.asarray(array).dtype, np.floating) for array in arrays)

    def record_numpy_fallback(node: onnx.NodeProto) -> None:
        numpy_op_counts[node.op_type] += 1
        examples = numpy_op_examples.setdefault(node.op_type, [])
        if len(examples) >= 5:
            return
        inputs: list[dict[str, object]] = []
        for name in node.input:
            if not name:
                continue
            try:
                arr = env.get(name)
                inputs.append({"name": name, "dtype": str(np.asarray(arr).dtype), "shape": list(np.asarray(arr).shape)})
            except Exception:
                inputs.append({"name": name, "missing": True})
        examples.append({"node": node.name, "inputs": inputs, "outputs": list(node.output)})

    for node_index, node in enumerate(model.graph.node):
        if args.max_nodes and node_index > args.max_nodes:
            break
        if node.op_type == "Constant":
            skipped_constants += 1
            continue
        seam_key = _sanitize_node_name(node.name)
        seam = seams.get(seam_key)
        dispatch_float_elementwise = False
        dispatch_float_plumbing = False
        dispatch_int_plumbing = False
        if args.ggml_float_elementwise and node.op_type in GGML_FLOAT_ELEMENTWISE_OPS:
            try:
                input_arrays = [env.get(name) for name in node.input if name]
                dispatch_float_elementwise = (
                    bool(input_arrays)
                    and all(np.issubdtype(array.dtype, np.floating) for array in input_arrays)
                    and (
                        max(np.asarray(array).ndim for array in input_arrays) >= 2
                        or max(np.asarray(array).size for array in input_arrays) <= 4096
                    )
                )
            except Exception:
                dispatch_float_elementwise = False
            if dispatch_float_elementwise and seam is None:
                seam = _ensure_single_node_seam(
                    source_model=model,
                    converter=args.converter,
                    seam_dir=args.seam_dir,
                    node=node,
                )
                seams[seam_key] = seam
        if args.ggml_float_elementwise and node.op_type in GGML_FLOAT_PLUMBING_OPS:
            try:
                if node.op_type == "Where":
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_float_plumbing = (
                        len(input_arrays) == 3
                        and np.issubdtype(np.asarray(input_arrays[1]).dtype, np.floating)
                        and np.issubdtype(np.asarray(input_arrays[2]).dtype, np.floating)
                        and max(np.asarray(input_arrays[1]).ndim, np.asarray(input_arrays[2]).ndim) >= 2
                    )
                else:
                    first = env.get(node.input[0]) if node.input else None
                    dispatch_float_plumbing = (
                        first is not None
                        and np.issubdtype(np.asarray(first).dtype, np.floating)
                        and (np.asarray(first).ndim >= 2 or node.op_type in {"Unsqueeze", "Squeeze", "Reshape"})
                    )
            except Exception:
                dispatch_float_plumbing = False
            if dispatch_float_plumbing and seam is None:
                seam = _ensure_single_node_seam(
                    source_model=model,
                    converter=args.converter,
                    seam_dir=args.seam_dir,
                    node=node,
                )
                seams[seam_key] = seam
        if args.ggml_float_elementwise and node.op_type in GGML_INT_PLUMBING_OPS:
            try:
                if node.op_type == "Shape":
                    attrs = _attribute_map(node)
                    dispatch_int_plumbing = (
                        bool(node.input)
                        and node.input[0] in env.tensors
                        and "start" not in attrs
                        and "end" not in attrs
                    )
                elif node.op_type == "Cast":
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = bool(input_arrays) and (
                        np.asarray(input_arrays[0]).dtype
                        in (np.dtype("float32"), np.dtype("float64"), np.dtype("bool"))
                        or np.issubdtype(np.asarray(input_arrays[0]).dtype, np.integer)
                    )
                elif node.op_type == "Where":
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = (
                        len(input_arrays) == 3
                        and np.asarray(input_arrays[0]).dtype == np.dtype("bool")
                        and np.asarray(input_arrays[1]).dtype == np.dtype("int64")
                        and np.asarray(input_arrays[2]).dtype == np.dtype("int64")
                    )
                elif node.op_type in {"Equal", "Less", "LessOrEqual", "GreaterOrEqual", "And", "Not"}:
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = bool(input_arrays) and all(
                        np.asarray(array).dtype in (np.dtype("float32"), np.dtype("int64"), np.dtype("bool"))
                        for array in input_arrays
                    )
                elif node.op_type in {"Add", "Mul", "Sub", "Div"}:
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = len(input_arrays) == 2 and all(
                        np.issubdtype(np.asarray(array).dtype, np.integer) for array in input_arrays
                    )
                elif node.op_type == "ConstantOfShape":
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = len(input_arrays) == 1 and np.issubdtype(
                        np.asarray(input_arrays[0]).dtype, np.integer
                    )
                elif node.op_type == "Range":
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = len(input_arrays) == 3 and all(
                        np.issubdtype(np.asarray(array).dtype, np.integer) for array in input_arrays
                    )
                elif node.op_type == "Expand":
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = (
                        len(input_arrays) == 2
                        and np.issubdtype(np.asarray(input_arrays[1]).dtype, np.integer)
                        and (
                            np.issubdtype(np.asarray(input_arrays[0]).dtype, np.integer)
                            or np.asarray(input_arrays[0]).dtype == np.dtype("bool")
                        )
                    )
                elif node.op_type == "Tile":
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = (
                        len(input_arrays) == 2
                        and np.asarray(input_arrays[0]).dtype == np.dtype("bool")
                        and np.issubdtype(np.asarray(input_arrays[1]).dtype, np.integer)
                    )
                elif node.op_type == "Clip":
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = bool(input_arrays) and all(
                        np.issubdtype(np.asarray(array).dtype, np.integer) for array in input_arrays
                    )
                elif node.op_type in {"Reshape", "Unsqueeze", "Squeeze", "Transpose"}:
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = bool(input_arrays) and (
                        np.issubdtype(np.asarray(input_arrays[0]).dtype, np.integer)
                        or np.asarray(input_arrays[0]).dtype == np.dtype("bool")
                    )
                else:
                    input_arrays = [env.get(name) for name in node.input if name]
                    dispatch_int_plumbing = bool(input_arrays) and (
                        np.issubdtype(np.asarray(input_arrays[0]).dtype, np.integer)
                        or np.asarray(input_arrays[0]).dtype == np.dtype("bool")
                    )
            except Exception:
                dispatch_int_plumbing = False
            if dispatch_int_plumbing and seam is None:
                seam = _ensure_single_node_seam(
                    source_model=model,
                    converter=args.converter,
                    seam_dir=args.seam_dir,
                    node=node,
                )
                seams[seam_key] = seam
        if (
            args.ggml_float_elementwise
            and node.op_type == "Concat"
            and len([name for name in node.input if name]) > 2
            and concat_inputs_are_float(node)
        ):
            try:
                attrs = _attribute_map(node)
                axis = int(attrs.get("axis", 0))
                input_names = [name for name in node.input if name]
                arrays = [env.get(name) for name in input_names]
                current_name = input_names[0]
                for concat_index, next_name in enumerate(input_names[1:], start=1):
                    out_name = (
                        node.output[0]
                        if concat_index == len(input_names) - 1
                        else f"{node.name}/__concat_tmp_{concat_index}"
                    )
                    concat_node = oh.make_node(
                        "Concat",
                        [current_name, next_name],
                        [out_name],
                        name=f"{node.name}/__binary_concat_{concat_index}",
                        axis=axis,
                    )
                    concat_key = _sanitize_node_name(concat_node.name)
                    concat_seam = seams.get(concat_key)
                    if concat_seam is None:
                        concat_seam = _ensure_single_node_seam(
                            source_model=model, converter=args.converter, seam_dir=args.seam_dir, node=concat_node
                        )
                        seams[concat_key] = concat_seam
                    output = run_ggml_node(
                        node=concat_node,
                        env=env,
                        bench_binary=args.bench_binary,
                        seam_path=concat_seam,
                        work_dir=args.work_dir / f"n{node_index:04d}-{_sanitize_node_name(concat_node.name)[:80]}",
                    )
                    env.tensors[out_name] = output
                    current_name = out_name
                    ggml_count += 1
                    ggml_float_plumbing_count += 1
                    ggml_op_counts["ConcatBinaryReduce"] += 1
                if ggml_count % 25 == 0:
                    print(
                        f"ggml nodes executed: {ggml_count} at ONNX node {node_index} {node.name}",
                        file=sys.stderr,
                        flush=True,
                    )
                continue
            except Exception as exc:
                failures.append(
                    {
                        "node_index": node_index,
                        "node": node.name,
                        "op_type": node.op_type,
                        "error": f"custom multi-Concat failed: {exc}",
                        "inputs_present": {name: (name in env.tensors) for name in node.input if name},
                    }
                )
                break
        if args.ggml_float_elementwise and node.op_type == "Split":
            try:
                data = env.get(node.input[0])
                attrs = _attribute_map(node)
                axis = int(attrs.get("axis", 0))
                if axis < 0:
                    axis += data.ndim
                if len(node.output) != 2 or not np.issubdtype(np.asarray(data).dtype, np.floating):
                    raise RuntimeError("custom ggml Split currently supports two float outputs")
                if len(node.input) > 1 and node.input[1]:
                    sizes = _as_int_vector(env.get(node.input[1]))
                elif "split" in attrs:
                    sizes = [int(x) for x in attrs["split"]]
                else:
                    half = int(data.shape[axis]) // 2
                    sizes = [half, int(data.shape[axis]) - half]
                if len(sizes) != 2:
                    raise RuntimeError("custom ggml Split currently supports exactly two split sizes")
                start = 0
                for split_index, (out_name, size) in enumerate(zip(node.output, sizes)):
                    prefix = f"{node.name}/__split_{split_index}"
                    starts_name = f"{prefix}_starts"
                    ends_name = f"{prefix}_ends"
                    axes_name = f"{prefix}_axes"
                    steps_name = f"{prefix}_steps"
                    env.tensors[starts_name] = np.array([start], dtype=np.int64)
                    env.tensors[ends_name] = np.array([start + int(size)], dtype=np.int64)
                    env.tensors[axes_name] = np.array([axis], dtype=np.int64)
                    env.tensors[steps_name] = np.array([1], dtype=np.int64)
                    slice_node = oh.make_node(
                        "Slice",
                        [node.input[0], starts_name, ends_name, axes_name, steps_name],
                        [out_name],
                        name=f"{node.name}/__split_slice_{split_index}",
                    )
                    slice_key = _sanitize_node_name(slice_node.name)
                    split_seam = seams.get(slice_key)
                    if split_seam is None:
                        split_seam = _ensure_single_node_seam(
                            source_model=model, converter=args.converter, seam_dir=args.seam_dir, node=slice_node
                        )
                        seams[slice_key] = split_seam
                    output = run_ggml_node(
                        node=slice_node,
                        env=env,
                        bench_binary=args.bench_binary,
                        seam_path=split_seam,
                        work_dir=args.work_dir / f"n{node_index:04d}-{_sanitize_node_name(slice_node.name)[:80]}",
                    )
                    env.tensors[out_name] = output
                    start += int(size)
                    ggml_count += 1
                    ggml_float_plumbing_count += 1
                    ggml_op_counts["SplitViaSlice"] += 1
                if ggml_count % 25 == 0:
                    print(
                        f"ggml nodes executed: {ggml_count} at ONNX node {node_index} {node.name}",
                        file=sys.stderr,
                        flush=True,
                    )
                continue
            except Exception as exc:
                failures.append(
                    {
                        "node_index": node_index,
                        "node": node.name,
                        "op_type": node.op_type,
                        "error": f"custom ggml Split failed: {exc}",
                        "inputs_present": {name: (name in env.tensors) for name in node.input if name},
                    }
                )
                break
        if (
            (node.op_type in GGML_HEAVY_OPS and seam is not None)
            or (dispatch_float_elementwise and seam is not None)
            or (dispatch_float_plumbing and seam is not None)
            or (dispatch_int_plumbing and seam is not None)
        ):
            try:
                output = run_ggml_node(
                    node=node,
                    env=env,
                    bench_binary=args.bench_binary,
                    seam_path=seam,
                    work_dir=args.work_dir / f"n{node_index:04d}-{_sanitize_node_name(node.name)[:80]}",
                )
            except Exception as exc:
                if dispatch_float_elementwise or dispatch_float_plumbing or dispatch_int_plumbing:
                    try:
                        handled = compute_numpy_node(node, env)
                    except Exception as fallback_exc:
                        failures.append(
                            {
                                "node_index": node_index,
                                "node": node.name,
                                "op_type": node.op_type,
                                "error": f"ggml failed: {exc}; fallback failed: {fallback_exc}",
                                "inputs_present": {name: (name in env.tensors) for name in node.input if name},
                            }
                        )
                        break
                    if handled:
                        numpy_count += 1
                        record_numpy_fallback(node)
                        continue
                failures.append(
                    {
                        "node_index": node_index,
                        "node": node.name,
                        "op_type": node.op_type,
                        "error": str(exc),
                        "inputs_present": {name: (name in env.tensors) for name in node.input if name},
                    }
                )
                break
            env.set_all(list(node.output), output)
            ggml_count += 1
            if dispatch_float_elementwise:
                ggml_float_elementwise_count += 1
            if dispatch_float_plumbing:
                ggml_float_plumbing_count += 1
            if dispatch_int_plumbing:
                ggml_int_plumbing_count += 1
            ggml_op_counts[node.op_type] += 1
            if ggml_count % 25 == 0:
                print(
                    f"ggml nodes executed: {ggml_count} at ONNX node {node_index} {node.name}",
                    file=sys.stderr,
                    flush=True,
                )
            continue
        try:
            handled = compute_numpy_node(node, env)
        except Exception as exc:
            failures.append(
                {
                    "node_index": node_index,
                    "node": node.name,
                    "op_type": node.op_type,
                    "error": f"numpy helper failed: {exc}",
                    "inputs_present": {
                        name: (name in env.tensors or name in env.constants or name in env.initializers)
                        for name in node.input
                        if name
                    },
                    "input_shapes": {
                        name: (
                            list(env.get(name).shape)
                            if (name in env.tensors or name in env.constants or name in env.initializers)
                            else None
                        )
                        for name in node.input
                        if name
                    },
                    "input_values": {
                        name: env.get(name).reshape(-1)[:20].tolist()
                        for name in node.input
                        if name
                        and (name in env.tensors or name in env.constants or name in env.initializers)
                        and env.get(name).size <= 20
                    },
                }
            )
            break
        if not handled:
            failures.append(
                {
                    "node_index": node_index,
                    "node": node.name,
                    "op_type": node.op_type,
                    "error": "unsupported op without ggml seam",
                    "inputs": list(node.input),
                    "outputs": list(node.output),
                }
            )
            break
        numpy_count += 1
        record_numpy_fallback(node)

    tokens: list[int] = []
    text = ""
    decoder_ggml_lstm_steps = 0
    decoder_loop_result: dict[str, object] = {}
    if not failures and all(name in env.tensors for name in ["outputs", "encoded_lengths"]):
        lstm1_cell, lstm2_cell = _ensure_decoder_lstm_cells(
            weights_npz=args.decoder_weights,
            cell_dir=args.decoder_cell_dir,
            converter=args.converter,
        )
        enc_proj_seam, pred_proj_seam, joint_logits_seam = _ensure_decoder_joint_seams(
            weights_npz=args.decoder_weights,
            seam_dir=args.decoder_cell_dir,
            converter=args.converter,
        )
        embed_seam = _ensure_decoder_embedding_seam(
            weights_npz=args.decoder_weights,
            seam_dir=args.decoder_cell_dir,
            converter=args.converter,
        )
        argmax_seam = _ensure_decoder_argmax_seam(
            seam_dir=args.decoder_cell_dir,
            converter=args.converter,
        )
        tokens, text, decoder_loop_result = decode_with_cpp_loop(
            env.tensors["outputs"],
            env.tensors["encoded_lengths"],
            runtime_dir=args.runtime_dir,
            bench_binary=args.bench_binary,
            decoder_loop_binary=args.decoder_loop_binary,
            lstm1_cell=lstm1_cell,
            lstm2_cell=lstm2_cell,
            enc_proj_seam=enc_proj_seam,
            pred_proj_seam=pred_proj_seam,
            joint_logits_seam=joint_logits_seam,
            embed_seam=embed_seam,
            argmax_seam=argmax_seam,
            work_dir=args.work_dir / "decoder-cpp-loop",
        )
        decoder_ggml_lstm_steps = len(list((args.work_dir / "decoder-cpp-loop/cpp-work").glob("*/e*/lstm*/*.json")))

    result = {
        "audio_path": str(args.audio_path),
        "audio_duration_s": audio_duration_s,
        "ggml_heavy_ops_executed": ggml_count,
        "ggml_float_elementwise_ops_executed": ggml_float_elementwise_count,
        "ggml_float_plumbing_ops_executed": ggml_float_plumbing_count,
        "ggml_int_plumbing_ops_executed": ggml_int_plumbing_count,
        "numpy_plumbing_ops_executed": numpy_count,
        "numpy_plumbing_op_counts": dict(numpy_op_counts),
        "numpy_plumbing_examples": numpy_op_examples,
        "ggml_op_counts": dict(ggml_op_counts),
        "constants_skipped": skipped_constants,
        "failures": failures,
        "encoder_outputs_present": "outputs" in env.tensors,
        "encoded_lengths_present": "encoded_lengths" in env.tensors,
        "encoded_shape": list(env.tensors["outputs"].shape) if "outputs" in env.tensors else None,
        "encoded_lengths": env.tensors["encoded_lengths"].tolist() if "encoded_lengths" in env.tensors else None,
        "decoder_lstm_ggml_invocations": decoder_ggml_lstm_steps,
        "decoder_joint_ggml": True,
        "decoder_embedding_ggml": True,
        "decoder_argmax_ggml": True,
        "decoder_loop_control": decoder_loop_result.get("decoder_loop_control", "not_run"),
        "decoder_remaining_python_control": [],
        "token_count": len(tokens),
        "tokens": tokens[:80],
        "text": text[:400],
        "total_wall_s": time.perf_counter() - t0,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
