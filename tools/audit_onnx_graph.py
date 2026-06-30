#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "onnx",
#   "onnxruntime",
# ]
# ///
"""Audit ONNX graph contracts and operator inventories for backend planning."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import onnx
import onnxruntime as ort
from onnx import TensorProto

INT8_NAME_HINTS = ("int8", "q8", "quant")

_DTYPE_BYTES = {
    TensorProto.FLOAT: 4,
    TensorProto.UINT8: 1,
    TensorProto.INT8: 1,
    TensorProto.UINT16: 2,
    TensorProto.INT16: 2,
    TensorProto.INT32: 4,
    TensorProto.INT64: 8,
    TensorProto.BOOL: 1,
    TensorProto.FLOAT16: 2,
    TensorProto.DOUBLE: 8,
    TensorProto.UINT32: 4,
    TensorProto.UINT64: 8,
    TensorProto.COMPLEX64: 8,
    TensorProto.COMPLEX128: 16,
    TensorProto.BFLOAT16: 2,
}


@dataclass(frozen=True)
class ValueInfo:
    name: str
    dtype: str
    shape: list[str | int]
    dynamic_axes: list[str]


@dataclass(frozen=True)
class ModelAudit:
    path: str
    precision: str
    size_bytes: int
    ir_version: int
    opset_imports: dict[str, int]
    inputs: list[ValueInfo]
    outputs: list[ValueInfo]
    node_count: int
    initializer_count: int
    estimated_initializer_bytes: int
    operator_counts: dict[str, int]
    top_operators: list[tuple[str, int]]


@dataclass(frozen=True)
class AuditReport:
    model_path: str
    available_onnxruntime_providers: list[str]
    vulkan_provider_available: bool
    models: list[ModelAudit]


def _precision(path: Path) -> str:
    lowered = path.as_posix().lower()
    if any(hint in lowered for hint in INT8_NAME_HINTS):
        return "int8"
    return "fp32"


def _shape(value: onnx.ValueInfoProto) -> tuple[str, list[str | int]]:
    tensor_type = value.type.tensor_type
    dtype = TensorProto.DataType.Name(tensor_type.elem_type)
    shape: list[str | int] = []
    for dim in tensor_type.shape.dim:
        if dim.dim_param:
            shape.append(dim.dim_param)
        elif dim.HasField("dim_value"):
            shape.append(dim.dim_value)
        else:
            shape.append("?")
    return dtype, shape


def _value_info(value: onnx.ValueInfoProto) -> ValueInfo:
    dtype, shape = _shape(value)
    return ValueInfo(
        name=value.name,
        dtype=dtype,
        shape=shape,
        dynamic_axes=[str(dim) for dim in shape if isinstance(dim, str) and dim not in {"?", ""}],
    )


def _initializer_size(initializer: onnx.TensorProto) -> int:
    if not initializer.dims:
        elements = 1
    else:
        elements = 1
        for dim in initializer.dims:
            elements *= int(dim)
    return elements * _DTYPE_BYTES.get(initializer.data_type, 0)


def discover_onnx_files(model_path: Path) -> list[Path]:
    root = model_path.expanduser()
    if root.is_file() and root.suffix.lower() == ".onnx":
        return [root]
    return sorted(root.rglob("*.onnx"))


def audit_model(path: Path) -> ModelAudit:
    model = onnx.load(path, load_external_data=False)
    op_counts = Counter(node.op_type for node in model.graph.node)
    opsets = {opset.domain or "ai.onnx": opset.version for opset in model.opset_import}
    estimated_initializer_bytes = sum(_initializer_size(initializer) for initializer in model.graph.initializer)

    return ModelAudit(
        path=str(path),
        precision=_precision(path),
        size_bytes=path.stat().st_size,
        ir_version=model.ir_version,
        opset_imports=opsets,
        inputs=[_value_info(value) for value in model.graph.input],
        outputs=[_value_info(value) for value in model.graph.output],
        node_count=len(model.graph.node),
        initializer_count=len(model.graph.initializer),
        estimated_initializer_bytes=estimated_initializer_bytes,
        operator_counts=dict(sorted(op_counts.items())),
        top_operators=op_counts.most_common(20),
    )


def build_report(model_path: Path) -> AuditReport:
    files = discover_onnx_files(model_path)
    if not files:
        raise SystemExit(f"no .onnx files found under {model_path}")
    providers = ort.get_available_providers()
    return AuditReport(
        model_path=str(model_path),
        available_onnxruntime_providers=providers,
        vulkan_provider_available="VulkanExecutionProvider" in providers,
        models=[audit_model(path) for path in files],
    )


def _human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def format_markdown(report: AuditReport) -> str:
    lines = [
        "# ONNX graph audit",
        "",
        f"Model path: `{report.model_path}`",
        "",
        "## ONNX Runtime providers",
        "",
        ", ".join(f"`{provider}`" for provider in report.available_onnxruntime_providers),
        "",
        f"Vulkan provider available locally: `{report.vulkan_provider_available}`",
        "",
    ]

    for model in report.models:
        lines.extend(
            [
                f"## `{Path(model.path).name}`",
                "",
                f"- Precision: `{model.precision}`",
                f"- File size: {_human_bytes(model.size_bytes)}",
                f"- IR version: `{model.ir_version}`",
                f"- Opsets: {', '.join(f'{domain}={version}' for domain, version in model.opset_imports.items())}",
                f"- Nodes: `{model.node_count}`",
                f"- Initializers: `{model.initializer_count}` (~{_human_bytes(model.estimated_initializer_bytes)})",
                "",
                "### Inputs",
                "",
            ]
        )
        for value in model.inputs:
            lines.append(f"- `{value.name}`: `{value.dtype}` shape `{value.shape}` dynamic_axes `{value.dynamic_axes}`")
        lines.extend(["", "### Outputs", ""])
        for value in model.outputs:
            lines.append(f"- `{value.name}`: `{value.dtype}` shape `{value.shape}` dynamic_axes `{value.dynamic_axes}`")
        lines.extend(["", "### Top operators", ""])
        for op, count in model.top_operators:
            lines.append(f"- `{op}`: {count}")
        lines.extend(["", "### Full operator inventory", ""])
        for op, count in model.operator_counts.items():
            lines.append(f"- `{op}`: {count}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _to_jsonable(report: AuditReport) -> dict[str, Any]:
    return asdict(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args()

    report = build_report(args.model_path)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(_to_jsonable(report), indent=2) + "\n", encoding="utf-8")
    markdown = format_markdown(report)
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if not args.json_out and not args.markdown_out:
        print(markdown)


if __name__ == "__main__":
    main()
