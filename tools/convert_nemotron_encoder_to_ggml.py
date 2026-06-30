#!/usr/bin/env python3
"""Convert a Nemotron ONNX encoder model into a first-slice custom ggml tensor file."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# ruff: noqa: E402
import numpy as np
import onnx
from onnx import helper as onnx_helper
from onnx import numpy_helper

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir

PrecisionMode = Literal["fp32", "q8_mixed"]
ModelPart = Literal["encoder", "encoder-step0"]
_MAGIC = b"NGGBENCH"
_SCHEMA_VERSION = 1
_ALIGNMENT = 32
_MAX_FOLDED_TENSOR_ELEMENTS = 1_000_000
_SUPPORTED_GGML_OPS = {
    "Constant",
    "Cast",
    "ConstantOfShape",
    "Gather",
    "Shape",
    "Reshape",
    "Transpose",
    "Add",
    "Mul",
    "Where",
    "Equal",
    "Less",
    "LessOrEqual",
    "GreaterOrEqual",
    "And",
    "Not",
    "Range",
    "Expand",
    "Tile",
    "Clip",
    "MatMul",
    "Concat",
    "Unsqueeze",
    "Squeeze",
    "Slice",
    "Split",
    "Div",
    "Neg",
    "Sub",
    "Pad",
    "Sigmoid",
    "Softmax",
    "Conv",
    "LayerNormalization",
    "Relu",
    "LSTMCell",
    "ArgMax",
}
_STATIC_FOLD_OPS = {
    "Cast",
    "ConstantOfShape",
    "Gather",
    "Shape",
    "Reshape",
    "Transpose",
    "Add",
    "Mul",
    "Where",
    "Equal",
    "Less",
    "LessOrEqual",
    "GreaterOrEqual",
    "And",
    "Not",
    "Range",
    "Expand",
    "Tile",
    "Clip",
    "Concat",
    "Unsqueeze",
    "Squeeze",
    "Slice",
    "Div",
    "Neg",
    "Sub",
}


@dataclass(frozen=True)
class TensorRecord:
    name: str
    storage_type: str
    logical_dtype: str
    shape: tuple[int, ...]
    byte_offset: int
    byte_length: int
    quantization: dict[str, object] | None = None


@dataclass(frozen=True)
class ConversionReport:
    source_runtime_dir: str
    source_model_path: str
    output_path: str
    precision_mode: PrecisionMode
    tensor_count: int
    quantized_tensor_count: int
    fp32_tensor_count: int
    total_payload_bytes: int
    graph_first_unsupported_node: str | None
    graph_first_unsupported_op: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CustomModelHeader:
    magic: bytes
    version: int
    metadata_length: int


@dataclass(frozen=True)
class LoweringStats:
    enabled: bool
    profiled_input_shapes: dict[str, list[int]]
    inferred_tensor_shape_count: int
    original_node_count: int
    lowered_node_count: int
    folded_node_count: int
    folded_output_count: int
    dce_removed_node_count: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _parse_model_part(raw: str) -> ModelPart:
    if raw not in {"encoder", "encoder-step0"}:
        raise argparse.ArgumentTypeError("model part must be 'encoder' or 'encoder-step0'")
    return raw  # type: ignore[return-value]


def _align(offset: int, alignment: int = _ALIGNMENT) -> int:
    return (offset + alignment - 1) // alignment * alignment


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _storage_and_payload(
    array: np.ndarray,
    precision_mode: PrecisionMode,
) -> tuple[str, bytes, dict[str, object] | None]:
    arr = np.asarray(array)
    if precision_mode == "q8_mixed" and arr.dtype == np.float32 and arr.ndim >= 2 and arr.size >= 256:
        max_abs = float(np.max(np.abs(arr)))
        scale = max(max_abs / 127.0, 1e-12)
        quant = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        return (
            "Q8_0_PER_TENSOR",
            quant.tobytes(order="C"),
            {"mode": "q8_0_per_tensor", "scale": scale},
        )
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    return ("F32", np.ascontiguousarray(arr).tobytes(order="C"), None)


def _json_safe_onnx_value(value: object) -> object:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytes):
        return {"type": "bytes", "hex": value.hex()}
    if isinstance(value, np.ndarray):
        return np.asarray(value).tolist()
    if isinstance(value, onnx.TensorProto):
        try:
            array = numpy_helper.to_array(value)
            return {
                "type": "TensorProto",
                "dtype": str(array.dtype),
                "shape": [int(dim) for dim in array.shape],
                "values": np.asarray(array).tolist(),
            }
        except Exception:
            return {
                "type": "TensorProto",
                "dtype": str(value.data_type),
                "shape": [int(dim) for dim in value.dims],
                "values_unavailable": True,
            }
    if isinstance(value, (list, tuple)):
        return [_json_safe_onnx_value(item) for item in value]
    if hasattr(value, "name") and value.__class__.__name__.endswith("Proto"):
        return str(value)
    return str(value)


def _encoder_model_path(runtime_dir: Path, part: ModelPart) -> Path:
    return runtime_dir / ("encoder-model.onnx" if part == "encoder" else "encoder-step0/encoder-model.onnx")


def _shape_overrides(runtime_dir: Path | None) -> dict[str, tuple[int, ...]]:
    if runtime_dir is None:
        return {}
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


def _value_info_shape(value_info: onnx.ValueInfoProto) -> tuple[int, ...] | None:
    dims: list[int] = []
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        else:
            return None
    return tuple(dims)


def _apply_shape_overrides_to_model(
    model: onnx.ModelProto,
    overrides: dict[str, tuple[int, ...]],
) -> onnx.ModelProto:
    patched = onnx.ModelProto()
    patched.CopyFrom(model)
    for value_info in patched.graph.input:
        shape = overrides.get(value_info.name)
        if shape is None:
            continue
        dims = value_info.type.tensor_type.shape.dim
        if len(dims) != len(shape):
            continue
        for dim_proto, dim_value in zip(dims, shape, strict=True):
            dim_proto.ClearField("dim_param")
            dim_proto.dim_value = int(dim_value)
    return patched


def _collect_shape_profile(model: onnx.ModelProto, runtime_dir: Path | None) -> dict[str, tuple[int, ...]]:
    profile = _shape_overrides(runtime_dir)
    for value_info in model.graph.input:
        if value_info.name in profile:
            continue
        shape = _value_info_shape(value_info)
        if shape is not None:
            profile[value_info.name] = shape

    inferred_model = _apply_shape_overrides_to_model(model, profile)
    try:
        inferred_model = onnx.shape_inference.infer_shapes(inferred_model)
    except Exception:
        return profile

    for value_info in (
        list(inferred_model.graph.input) + list(inferred_model.graph.value_info) + list(inferred_model.graph.output)
    ):
        shape = _value_info_shape(value_info)
        if shape is not None:
            profile[value_info.name] = shape
    for initializer in inferred_model.graph.initializer:
        profile.setdefault(initializer.name, tuple(int(dim) for dim in initializer.dims))
    return profile


def _normalize_static_array(value: np.ndarray | Any) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == np.bool_:
        return arr.astype(np.bool_, copy=False)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64, copy=False)
    return arr.astype(np.float32, copy=False)


def _tensor_value_attr(value: np.ndarray | Any) -> dict[str, object]:
    arr = _normalize_static_array(value)
    rendered: object
    if arr.ndim == 0:
        rendered = arr.reshape(1)[0].item()
    else:
        rendered = arr.tolist()
    return {
        "dtype": str(arr.dtype),
        "shape": [int(dim) for dim in arr.shape],
        "values": rendered,
    }


def _attribute_map(node: onnx.NodeProto) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    for attr in node.attribute:
        try:
            attrs[attr.name] = onnx_helper.get_attribute_value(attr)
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


def _evaluate_static_node(  # noqa: C901
    node: onnx.NodeProto,
    *,
    input_values: list[np.ndarray],
    static_shape_profile: dict[str, tuple[int, ...]],
) -> np.ndarray | list[np.ndarray] | None:
    op = node.op_type
    attrs = _attribute_map(node)
    ins = [np.asarray(value) for value in input_values]

    if op == "Shape":
        input_name = next((name for name in node.input if name), "")
        if input_name in static_shape_profile:
            data_shape = list(static_shape_profile[input_name])
        elif ins:
            data_shape = list(ins[0].shape)
        else:
            return None
        start = int(attrs.get("start", 0))
        end = attrs.get("end", None)
        if start < 0:
            start += len(data_shape)
        if end is None:
            end_i = len(data_shape)
        else:
            end_i = int(end)
            if end_i < 0:
                end_i += len(data_shape)
        return np.asarray(data_shape[start:end_i], dtype=np.int64)
    if op == "Gather":
        axis = int(attrs.get("axis", 0))
        return np.take(ins[0], ins[1].astype(np.int64, copy=False), axis=axis)
    if op == "Unsqueeze":
        data = ins[0]
        axes = _as_int_vector(ins[1]) if len(ins) > 1 else [int(axis) for axis in attrs.get("axes", [0])]
        result = data
        for axis in sorted(_normalize_axes(axes, data.ndim + len(axes))):
            result = np.expand_dims(result, axis=axis)
        return result
    if op == "Squeeze":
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
        return result
    if op == "Slice":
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
        return data[tuple(slices)]
    if op == "Neg":
        return -ins[0]
    if op == "Cast":
        return ins[0].astype(_onnx_dtype(int(attrs.get("to", 1))), copy=False)
    if op == "Reshape":
        data = ins[0]
        shape = _as_int_vector(ins[1])
        allowzero = int(attrs.get("allowzero", 0))
        out_shape: list[int] = []
        for i, dim in enumerate(shape):
            if dim == 0 and not allowzero:
                out_shape.append(int(data.shape[i]))
            else:
                out_shape.append(int(dim))
        return np.reshape(data, tuple(out_shape))
    if op == "Transpose":
        perm = list(attrs.get("perm", list(reversed(range(ins[0].ndim)))))
        return np.transpose(ins[0], perm)
    if op == "Concat":
        axis = int(attrs.get("axis", 0))
        return np.concatenate([np.asarray(item) for item in ins], axis=axis)
    if op == "Add":
        return ins[0] + ins[1]
    if op == "Sub":
        return ins[0] - ins[1]
    if op == "Mul":
        return ins[0] * ins[1]
    if op == "Div":
        return ins[0] / ins[1]
    if op == "Where":
        return np.where(ins[0], ins[1], ins[2])
    if op == "Equal":
        return np.equal(ins[0], ins[1])
    if op == "Less":
        return np.less(ins[0], ins[1])
    if op == "LessOrEqual":
        return np.less_equal(ins[0], ins[1])
    if op == "GreaterOrEqual":
        return np.greater_equal(ins[0], ins[1])
    if op == "And":
        return np.logical_and(ins[0], ins[1])
    if op == "Not":
        return np.logical_not(ins[0])
    if op == "ConstantOfShape":
        shape = tuple(_as_int_vector(ins[0]))
        value = np.asarray([0], dtype=np.float32)
        if "value" in attrs:
            value = numpy_helper.to_array(attrs["value"])
        return np.full(shape, np.asarray(value).reshape(-1)[0], dtype=value.dtype)
    if op == "Expand":
        data = ins[0]
        target = _as_int_vector(ins[1])
        in_shape = list(data.shape)
        rank = max(len(in_shape), len(target))
        aligned_in = [1] * (rank - len(in_shape)) + in_shape
        aligned_target = [1] * (rank - len(target)) + target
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
        return np.broadcast_to(data, tuple(out_shape)).copy()
    if op == "Range":
        start = np.asarray(ins[0]).reshape(-1)[0]
        limit = np.asarray(ins[1]).reshape(-1)[0]
        delta = np.asarray(ins[2]).reshape(-1)[0]
        return np.arange(start, limit, delta, dtype=np.asarray(ins[0]).dtype)
    if op == "Clip":
        data = ins[0]
        min_value = np.asarray(ins[1]).reshape(-1)[0] if len(ins) > 1 and ins[1].size else None
        max_value = np.asarray(ins[2]).reshape(-1)[0] if len(ins) > 2 and ins[2].size else None
        return np.clip(data, min_value, max_value)
    if op == "Tile":
        return np.tile(ins[0], _as_int_vector(ins[1]))
    return None


def _node_record_from_onnx(node: onnx.NodeProto, index: int) -> dict[str, object]:
    return {
        "name": node.name or f"unnamed_{index}_{node.op_type}",
        "op_type": node.op_type,
        "inputs": list(node.input),
        "outputs": list(node.output),
        "attributes": {
            attr.name: _json_safe_onnx_value(onnx_helper.get_attribute_value(attr)) for attr in node.attribute
        },
    }


def _constant_node_record(*, name: str, output_name: str, value: np.ndarray | Any) -> dict[str, object]:
    return {
        "name": name,
        "op_type": "Constant",
        "inputs": [],
        "outputs": [output_name],
        "attributes": {"value": _tensor_value_attr(value)},
    }


def _first_unsupported_node_from_records(node_records: list[dict[str, object]]) -> tuple[str | None, str | None]:
    for node in node_records:
        op_type = str(node.get("op_type", ""))
        if op_type not in _SUPPORTED_GGML_OPS:
            return (str(node.get("name", f"unnamed_{op_type}")), op_type)
    return (None, None)


def _dead_code_eliminate_nodes(
    node_records: list[dict[str, object]],
    *,
    graph_outputs: list[str],
) -> tuple[list[dict[str, object]], int]:
    needed_tensors = set(graph_outputs)
    kept_reversed: list[dict[str, object]] = []
    removed = 0
    for node in reversed(node_records):
        outputs = [str(name) for name in node.get("outputs", [])]
        if not outputs or any(output in needed_tensors for output in outputs):
            kept_reversed.append(node)
            for input_name in node.get("inputs", []):
                if input_name:
                    needed_tensors.add(str(input_name))
        else:
            removed += 1
    kept_reversed.reverse()
    return kept_reversed, removed


def _try_fold_node(
    node: onnx.NodeProto,
    *,
    static_env: dict[str, np.ndarray],
    static_shape_profile: dict[str, tuple[int, ...]],
) -> np.ndarray | list[np.ndarray] | None:
    if node.op_type not in _STATIC_FOLD_OPS:
        return None
    input_values: list[np.ndarray] = []
    for input_name in node.input:
        if not input_name:
            continue
        if input_name in static_env:
            input_values.append(static_env[input_name])
            continue
        if node.op_type == "Shape" and input_name in static_shape_profile:
            continue
        return None
    try:
        result = _evaluate_static_node(node, input_values=input_values, static_shape_profile=static_shape_profile)
    except Exception:
        return None
    if result is None:
        return None
    values = result if isinstance(result, list) else [result]
    if any(np.asarray(value).size > _MAX_FOLDED_TENSOR_ELEMENTS for value in values):
        return None
    return result


def _build_graph_node_records(
    model: onnx.ModelProto,
    *,
    runtime_dir: Path | None,
    lower_fixed_input_shapes: bool,
    static_shape_profile_override: dict[str, tuple[int, ...]] | None = None,
) -> tuple[list[dict[str, object]], LoweringStats]:
    if not lower_fixed_input_shapes:
        nodes = [_node_record_from_onnx(node, index) for index, node in enumerate(model.graph.node)]
        return nodes, LoweringStats(
            enabled=False,
            profiled_input_shapes={},
            inferred_tensor_shape_count=0,
            original_node_count=len(model.graph.node),
            lowered_node_count=len(nodes),
            folded_node_count=0,
            folded_output_count=0,
            dce_removed_node_count=0,
        )

    static_shape_profile = static_shape_profile_override or _collect_shape_profile(model, runtime_dir)
    static_env: dict[str, np.ndarray] = {}
    for initializer in model.graph.initializer:
        try:
            static_env[initializer.name] = _normalize_static_array(numpy_helper.to_array(initializer))
        except Exception:
            continue
    node_records: list[dict[str, object]] = []
    folded_node_count = 0
    folded_output_count = 0

    for index, node in enumerate(model.graph.node):
        if node.op_type == "Constant" and node.output:
            value_attr = next((attr for attr in node.attribute if attr.name == "value"), None)
            if value_attr is not None:
                try:
                    static_env[node.output[0]] = _normalize_static_array(numpy_helper.to_array(value_attr.t))
                except Exception:
                    pass
            node_records.append(_node_record_from_onnx(node, index))
            continue

        folded = _try_fold_node(node, static_env=static_env, static_shape_profile=static_shape_profile)
        if folded is None:
            node_records.append(_node_record_from_onnx(node, index))
            continue

        folded_values = folded if isinstance(folded, list) else [folded]
        if len(folded_values) != len(node.output):
            node_records.append(_node_record_from_onnx(node, index))
            continue

        folded_node_count += 1
        folded_output_count += len(folded_values)
        base_name = node.name or f"unnamed_{index}_{node.op_type}"
        for output_name, value in zip(node.output, folded_values, strict=True):
            normalized = _normalize_static_array(value)
            static_env[output_name] = normalized
            node_records.append(
                _constant_node_record(
                    name=f"lowered::{base_name}::{output_name}",
                    output_name=output_name,
                    value=normalized,
                )
            )

    lowered_nodes, dce_removed = _dead_code_eliminate_nodes(
        node_records,
        graph_outputs=[value.name for value in model.graph.output],
    )
    return lowered_nodes, LoweringStats(
        enabled=True,
        profiled_input_shapes={name: list(shape) for name, shape in static_shape_profile.items()},
        inferred_tensor_shape_count=len(static_shape_profile),
        original_node_count=len(model.graph.node),
        lowered_node_count=len(lowered_nodes),
        folded_node_count=folded_node_count,
        folded_output_count=folded_output_count,
        dce_removed_node_count=dce_removed,
    )


def build_custom_model(
    *,
    runtime_dir: Path | None,
    output_path: Path,
    precision_mode: PrecisionMode,
    model_part: ModelPart,
    source_onnx_path: Path | None = None,
    lower_fixed_input_shapes: bool = False,
) -> ConversionReport:
    runtime_root: Path | None = None
    if source_onnx_path is not None:
        model_path = source_onnx_path
        runtime_root = runtime_dir
    else:
        if runtime_dir is None:
            raise ValueError("runtime_dir is required when source_onnx_path is not provided")
        runtime = validate_nemotron_runtime_dir(runtime_dir)
        runtime_root = runtime.root
        model_path = _encoder_model_path(runtime.root, model_part)
    model = onnx.load(str(model_path), load_external_data=True)
    static_shape_profile_override = None
    if lower_fixed_input_shapes:
        lowering_shape_model = onnx.load(str(model_path), load_external_data=False)
        static_shape_profile_override = _collect_shape_profile(lowering_shape_model, runtime_root)

    payload = bytearray()
    records: list[TensorRecord] = []
    quantized_tensor_count = 0
    fp32_tensor_count = 0
    offset = 0
    for initializer in model.graph.initializer:
        array = numpy_helper.to_array(initializer)
        storage_type, tensor_bytes, quant = _storage_and_payload(array, precision_mode)
        if quant is None:
            fp32_tensor_count += 1
        else:
            quantized_tensor_count += 1
        aligned_offset = _align(offset)
        if aligned_offset > len(payload):
            payload.extend(b"\0" * (aligned_offset - len(payload)))
        payload.extend(tensor_bytes)
        records.append(
            TensorRecord(
                name=initializer.name,
                storage_type=storage_type,
                logical_dtype=str(array.dtype),
                shape=tuple(int(dim) for dim in array.shape),
                byte_offset=aligned_offset,
                byte_length=len(tensor_bytes),
                quantization=quant,
            )
        )
        offset = aligned_offset + len(tensor_bytes)

    node_records, lowering_stats = _build_graph_node_records(
        model,
        runtime_dir=runtime_root,
        lower_fixed_input_shapes=lower_fixed_input_shapes,
        static_shape_profile_override=static_shape_profile_override,
    )
    unsupported_node, unsupported_op = _first_unsupported_node_from_records(node_records)
    metadata = {
        "schema_version": _SCHEMA_VERSION,
        "format": "nemotron_ggml_encoder_bench_custom",
        "source_runtime_dir": str(runtime_root) if runtime_root is not None else "",
        "source_model_path": str(model_path),
        "source_model_sha256": _sha256(model_path),
        "conversion_timestamp_unix": time.time(),
        "tool": "convert_nemotron_encoder_to_ggml.py",
        "model_part": model_part,
        "precision_mode": precision_mode,
        "tensor_count": len(records),
        "quantized_tensor_count": quantized_tensor_count,
        "fp32_tensor_count": fp32_tensor_count,
        "total_payload_bytes": len(payload),
        "graph": {
            "first_unsupported_node": unsupported_node,
            "first_unsupported_op": unsupported_op,
            "inputs": [value.name for value in model.graph.input],
            "outputs": [value.name for value in model.graph.output],
            "lowering": lowering_stats.to_dict(),
            "nodes": node_records,
        },
        "tensor_records": [asdict(record) for record in records],
    }
    metadata_bytes = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header = struct.pack("<8sIQ", _MAGIC, _SCHEMA_VERSION, len(metadata_bytes))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        f.write(header)
        f.write(metadata_bytes)
        f.write(payload)

    return ConversionReport(
        source_runtime_dir=str(runtime_root) if runtime_root is not None else "",
        source_model_path=str(model_path),
        output_path=str(output_path),
        precision_mode=precision_mode,
        tensor_count=len(records),
        quantized_tensor_count=quantized_tensor_count,
        fp32_tensor_count=fp32_tensor_count,
        total_payload_bytes=len(payload),
        graph_first_unsupported_node=unsupported_node,
        graph_first_unsupported_op=unsupported_op,
    )


def read_custom_model_header(path: Path) -> CustomModelHeader:
    with path.open("rb") as f:
        raw = f.read(struct.calcsize("<8sIQ"))
    if len(raw) != struct.calcsize("<8sIQ"):
        raise ValueError(f"file too small for custom ggml header: {path}")
    magic, version, metadata_length = struct.unpack("<8sIQ", raw)
    return CustomModelHeader(magic=magic, version=version, metadata_length=metadata_length)


def read_custom_model_metadata(path: Path) -> dict[str, object]:
    header = read_custom_model_header(path)
    if header.magic != _MAGIC:
        raise ValueError(f"invalid custom ggml magic in {path}: {header.magic!r}")
    with path.open("rb") as f:
        f.seek(struct.calcsize("<8sIQ"))
        metadata_bytes = f.read(header.metadata_length)
    return json.loads(metadata_bytes.decode("utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--source-onnx-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=["fp32", "q8_mixed"], default="fp32")
    parser.add_argument("--model-part", type=_parse_model_part, default="encoder")
    parser.add_argument("--report-json", type=Path)
    parser.add_argument(
        "--lower-fixed-input-shapes",
        action="store_true",
        help="offline-lower static shape/plumbing subgraphs using the fixed Nemotron streaming input-shape profile",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.runtime_dir is None and args.source_onnx_path is None:
        raise SystemExit("either --runtime-dir or --source-onnx-path is required")
    report = build_custom_model(
        runtime_dir=args.runtime_dir,
        output_path=args.output,
        precision_mode=args.precision,
        model_part=args.model_part,
        source_onnx_path=args.source_onnx_path,
        lower_fixed_input_shapes=args.lower_fixed_input_shapes,
    )
    rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
