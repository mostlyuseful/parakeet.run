#!/usr/bin/env python3
"""Export custom no-ORT Nemotron int4 encoder artifacts.

The output format is intentionally simple for a future C++20 loader:

* manifest.json with graph/tensor/quantization metadata
* steady/tensors/*.bin and step0/tensors/*.bin numeric tensor payloads

This tool parses ONNX as an offline conversion input only. The runtime artifact does
not require ONNX or ONNX Runtime, and this tool does not import ONNX Runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

MANIFEST_NAME = "manifest.json"
FORMAT_NAME = "parakeet-nemotron-int4-cpp-artifact"
FORMAT_VERSION = 1
ENCODER_MODEL = "encoder-model.onnx"
ENCODER_STEP0_MODEL = "encoder-step0/encoder-model.onnx"


@dataclass(frozen=True)
class TensorRecord:
    name: str
    file: str
    role: str
    onnx_data_type: int
    onnx_data_type_name: str
    numpy_dtype: str
    shape: tuple[int, ...]
    byte_size: int
    sha256: str
    consumers: tuple[str, ...]


@dataclass(frozen=True)
class MatMulNBitsRecord:
    node_name: str
    input: str
    output: str
    weight: str
    scales: str
    zero_points: str | None
    bits: int | None
    block_size: int | None
    axis: int | None
    k: int | None
    n: int | None
    accuracy_level: int | None


@dataclass(frozen=True)
class NodeRecord:
    index: int
    name: str
    op_type: str
    domain: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attributes: dict[str, Any]


@dataclass(frozen=True)
class ValueRecord:
    name: str
    source: str
    elem_type: int
    elem_type_name: str
    shape: tuple[int | str, ...]


@dataclass(frozen=True)
class GraphRecord:
    label: str
    source_model: str
    source_model_sha256: str
    ir_version: int
    producer_name: str
    producer_version: str
    opset_imports: tuple[dict[str, int], ...]
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    node_count: int
    initializer_count: int
    matmul_nbits_count: int
    execution_plan_version: int
    tensors: tuple[TensorRecord, ...]
    values: tuple[ValueRecord, ...]
    matmul_nbits: tuple[MatMulNBitsRecord, ...]
    nodes: tuple[NodeRecord, ...]


@dataclass(frozen=True)
class ExportReport:
    format: str
    format_version: int
    source_runtime_dir: str | None
    streaming: dict[str, Any] | None
    graph_metadata: dict[str, Any]
    graphs: tuple[GraphRecord, ...]


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _attribute_int(node: onnx.NodeProto, name: str) -> int | None:
    for attr in node.attribute:
        if attr.name == name:
            value = onnx.helper.get_attribute_value(attr)
            if isinstance(value, int):
                return int(value)
    return None


def _data_type_name(data_type: int) -> str:
    try:
        return onnx.TensorProto.DataType.Name(data_type)
    except ValueError:  # pragma: no cover - defensive for future ONNX enum values
        return f"UNKNOWN_{data_type}"


def _safe_tensor_filename(index: int, name: str, payload_hash: str) -> str:
    del name
    # Keep names stable and filesystem-friendly. The manifest carries the original ONNX name.
    return f"tensor-{index:05d}-{payload_hash[:16]}.bin"


def _tensor_consumers(model: onnx.ModelProto) -> dict[str, tuple[str, ...]]:
    consumers: dict[str, list[str]] = {}
    for node_index, node in enumerate(model.graph.node):
        node_name = node.name or f"{node.op_type}_{node_index}"
        for input_name in node.input:
            if input_name:
                consumers.setdefault(input_name, []).append(node_name)
    return {name: tuple(values) for name, values in consumers.items()}


def _tensor_role(name: str, matmul_nodes: Iterable[onnx.NodeProto]) -> str:
    for node in matmul_nodes:
        inputs = list(node.input)
        if len(inputs) > 1 and name == inputs[1]:
            return "matmul_nbits_weight_packed_int4"
        if len(inputs) > 2 and name == inputs[2]:
            return "matmul_nbits_scales"
        if len(inputs) > 3 and name == inputs[3]:
            return "matmul_nbits_zero_points"
    return "initializer"


def _array_bytes(tensor: onnx.TensorProto) -> tuple[np.ndarray, bytes]:
    array = np.ascontiguousarray(numpy_helper.to_array(tensor))
    return array, array.tobytes(order="C")


def _append_tensor_record(
    *,
    output_dir: Path,
    label: str,
    tensor: onnx.TensorProto,
    name: str,
    role: str,
    consumers: tuple[str, ...],
    tensor_records: list[TensorRecord],
) -> TensorRecord:
    array, payload = _array_bytes(tensor)
    payload_hash = _sha256_bytes(payload)
    file_name = _safe_tensor_filename(len(tensor_records), name, payload_hash)
    relative_file = f"{label}/tensors/{file_name}"
    (output_dir / relative_file).write_bytes(payload)
    record = TensorRecord(
        name=name,
        file=relative_file,
        role=role,
        onnx_data_type=int(tensor.data_type),
        onnx_data_type_name=_data_type_name(int(tensor.data_type)),
        numpy_dtype=array.dtype.str,
        shape=tuple(int(dim) for dim in array.shape),
        byte_size=len(payload),
        sha256=payload_hash,
        consumers=consumers,
    )
    tensor_records.append(record)
    return record


def _attribute_value(
    *,
    output_dir: Path,
    label: str,
    node_name: str,
    attribute: onnx.AttributeProto,
    tensor_records: list[TensorRecord],
) -> Any:
    value = onnx.helper.get_attribute_value(attribute)
    if isinstance(value, onnx.TensorProto):
        tensor = onnx.TensorProto()
        tensor.CopyFrom(value)
        tensor_name = f"{node_name}::{attribute.name}"
        tensor.name = tensor_name
        _append_tensor_record(
            output_dir=output_dir,
            label=label,
            tensor=tensor,
            name=tensor_name,
            role="constant_node_attribute",
            consumers=(node_name,),
            tensor_records=tensor_records,
        )
        return {"kind": "tensor", "tensor": tensor_name}
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, list):
        return [item.decode("utf-8") if isinstance(item, bytes) else item for item in value]
    # Nested graph attributes are not expected in the current encoder exports, but preserve a useful marker.
    return {"kind": attribute.type, "unsupported": True}


def _value_shape(value: onnx.ValueInfoProto) -> tuple[int | str, ...]:
    dims: list[int | str] = []
    tensor_type = value.type.tensor_type
    for index, dim in enumerate(tensor_type.shape.dim):
        if dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        elif dim.dim_param:
            dims.append(str(dim.dim_param))
        else:
            dims.append(f"unknown_{index}")
    return tuple(dims)


def _shape_inferred_model(model: onnx.ModelProto) -> onnx.ModelProto:
    try:
        return shape_inference.infer_shapes(model, strict_mode=False, data_prop=False)
    except Exception:
        # Keep export robust for future ONNX ops. Missing value_info should block only
        # rank-aware executor work, not basic artifact generation.
        return model


def _value_records(model: onnx.ModelProto) -> tuple[ValueRecord, ...]:
    model = _shape_inferred_model(model)
    records: list[ValueRecord] = []
    seen: set[str] = set()
    groups = (
        ("input", model.graph.input),
        ("value_info", model.graph.value_info),
        ("output", model.graph.output),
    )
    for source, values in groups:
        for value in values:
            if value.name in seen or not value.type.HasField("tensor_type"):
                continue
            seen.add(value.name)
            elem_type = int(value.type.tensor_type.elem_type)
            records.append(
                ValueRecord(
                    name=value.name,
                    source=source,
                    elem_type=elem_type,
                    elem_type_name=_data_type_name(elem_type),
                    shape=_value_shape(value),
                )
            )
    return tuple(records)


def _node_records(
    *,
    model: onnx.ModelProto,
    output_dir: Path,
    label: str,
    tensor_records: list[TensorRecord],
) -> tuple[NodeRecord, ...]:
    records: list[NodeRecord] = []
    for index, node in enumerate(model.graph.node):
        node_name = node.name or f"{node.op_type}_{index}"
        records.append(
            NodeRecord(
                index=index,
                name=node_name,
                op_type=node.op_type,
                domain=node.domain,
                inputs=tuple(node.input),
                outputs=tuple(node.output),
                attributes={
                    attribute.name: _attribute_value(
                        output_dir=output_dir,
                        label=label,
                        node_name=node_name,
                        attribute=attribute,
                        tensor_records=tensor_records,
                    )
                    for attribute in sorted(node.attribute, key=lambda item: item.name)
                },
            )
        )
    return tuple(records)


def _export_graph(*, label: str, model_path: Path, output_dir: Path) -> GraphRecord:
    model = onnx.load(model_path, load_external_data=True)
    matmul_nodes = tuple(node for node in model.graph.node if node.op_type == "MatMulNBits")
    consumers = _tensor_consumers(model)
    tensor_dir = output_dir / label / "tensors"
    tensor_dir.mkdir(parents=True, exist_ok=True)

    tensor_records: list[TensorRecord] = []
    for tensor in sorted(model.graph.initializer, key=lambda item: item.name):
        _append_tensor_record(
            output_dir=output_dir,
            label=label,
            tensor=tensor,
            name=tensor.name,
            role=_tensor_role(tensor.name, matmul_nodes),
            consumers=tuple(sorted(consumers.get(tensor.name, ()))),
            tensor_records=tensor_records,
        )

    matmul_records: list[MatMulNBitsRecord] = []
    for node_index, node in enumerate(matmul_nodes):
        inputs = list(node.input)
        matmul_records.append(
            MatMulNBitsRecord(
                node_name=node.name or f"MatMulNBits_{node_index}",
                input=inputs[0] if len(inputs) > 0 else "",
                weight=inputs[1] if len(inputs) > 1 else "",
                scales=inputs[2] if len(inputs) > 2 else "",
                zero_points=inputs[3] if len(inputs) > 3 and inputs[3] else None,
                output=node.output[0] if node.output else "",
                bits=_attribute_int(node, "bits"),
                block_size=_attribute_int(node, "block_size"),
                axis=_attribute_int(node, "axis"),
                k=_attribute_int(node, "K"),
                n=_attribute_int(node, "N"),
                accuracy_level=_attribute_int(node, "accuracy_level"),
            )
        )

    nodes = _node_records(model=model, output_dir=output_dir, label=label, tensor_records=tensor_records)
    values = _value_records(model)
    return GraphRecord(
        label=label,
        source_model=str(model_path),
        source_model_sha256=_sha256_file(model_path),
        ir_version=int(model.ir_version),
        producer_name=model.producer_name,
        producer_version=model.producer_version,
        opset_imports=tuple({"domain": opset.domain, "version": int(opset.version)} for opset in model.opset_import),
        input_names=tuple(value.name for value in model.graph.input),
        output_names=tuple(value.name for value in model.graph.output),
        node_count=len(model.graph.node),
        initializer_count=len(model.graph.initializer),
        matmul_nbits_count=len(matmul_nodes),
        execution_plan_version=1,
        tensors=tuple(tensor_records),
        values=values,
        matmul_nbits=tuple(matmul_records),
        nodes=nodes,
    )


def _read_runtime_manifest(runtime_dir: Path | None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if runtime_dir is None:
        return None, {}
    manifest_path = runtime_dir / "nemotron-runtime-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Nemotron runtime manifest does not exist: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    streaming = payload.get("streaming")
    return streaming if isinstance(streaming, dict) else None, {
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "cache_support": payload.get("cache_support"),
    }


def _write_manifest(output_dir: Path, report: ExportReport) -> None:
    payload = asdict(report)
    (output_dir / MANIFEST_NAME).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def export_artifact(
    *,
    output_dir: Path,
    steady_model: Path,
    step0_model: Path,
    runtime_dir: Path | None = None,
    overwrite: bool = False,
) -> ExportReport:
    """Export a deterministic JSON+binary artifact for both encoder graphs."""

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    streaming, graph_metadata = _read_runtime_manifest(runtime_dir)
    graphs = (
        _export_graph(label="steady", model_path=steady_model, output_dir=output_dir),
        _export_graph(label="step0", model_path=step0_model, output_dir=output_dir),
    )
    report = ExportReport(
        format=FORMAT_NAME,
        format_version=FORMAT_VERSION,
        source_runtime_dir=str(runtime_dir) if runtime_dir is not None else None,
        streaming=streaming,
        graph_metadata=graph_metadata,
        graphs=graphs,
    )
    _write_manifest(output_dir, report)
    return report


def _default_steady_model(runtime_dir: Path | None) -> Path | None:
    if runtime_dir is None:
        return None
    direct = runtime_dir / ENCODER_MODEL
    if direct.is_file():
        return direct
    return None


def _default_step0_model(runtime_dir: Path | None) -> Path | None:
    if runtime_dir is None:
        return None
    nested = runtime_dir / ENCODER_STEP0_MODEL
    if nested.is_file():
        return nested
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="artifact directory to create")
    parser.add_argument("--runtime-dir", type=Path, help="Nemotron runtime directory for streaming manifest metadata")
    parser.add_argument("--steady-model", type=Path, help="int4 steady encoder ONNX model")
    parser.add_argument("--step0-model", type=Path, help="int4 encoder-step0 ONNX model")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    steady_model = args.steady_model or _default_steady_model(args.runtime_dir)
    step0_model = args.step0_model or _default_step0_model(args.runtime_dir)
    if steady_model is None:
        raise SystemExit("--steady-model is required when --runtime-dir does not contain encoder-model.onnx")
    if step0_model is None:
        raise SystemExit(
            "--step0-model is required when --runtime-dir does not contain encoder-step0/encoder-model.onnx"
        )
    report = export_artifact(
        output_dir=args.output_dir,
        steady_model=steady_model,
        step0_model=step0_model,
        runtime_dir=args.runtime_dir,
        overwrite=args.overwrite,
    )
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
