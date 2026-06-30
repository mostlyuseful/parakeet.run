#!/usr/bin/env python3
"""Audit and prototype shared-weight Nemotron encoder/encoder-step0 ONNX graphs.

The Nemotron streaming export has two encoder ONNX graphs: a special first-chunk
``encoder-step0`` graph and the steady-state encoder graph. ONNX Runtime loads
these as independent sessions, so identical weights are normally resident twice.

This tool first proves how much weight data is actually shared by value. It can
also emit a prototype combined encoder with one top-level ``If(is_first_chunk)``
node and one shared top-level initializer per unique tensor value. The prototype
is deliberately generated as post-export graph surgery before touching the real
export path.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ENCODER_MODEL = "encoder-model.onnx"
ENCODER_STEP0_MODEL = "encoder-step0/encoder-model.onnx"
OUTPUT_NAMES = [
    "outputs",
    "encoded_lengths",
    "cache_last_channel_next",
    "cache_last_time_next",
    "cache_last_channel_next_len",
]


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    bytes: int
    sha256: str

    @property
    def signature(self) -> tuple[str, tuple[int, ...], str]:
        return (self.dtype, self.shape, self.sha256)


@dataclass(frozen=True)
class EncoderInitializerAudit:
    steady_path: str
    step0_path: str
    steady_nodes: int
    step0_nodes: int
    steady_op_counts: dict[str, int]
    step0_op_counts: dict[str, int]
    steady_initializer_count: int
    step0_initializer_count: int
    steady_initializer_bytes: int
    step0_initializer_bytes: int
    same_name_same_value_count: int
    same_name_same_value_bytes: int
    same_name_different_count: int
    same_name_different_bytes: int
    steady_only_name_count: int
    step0_only_name_count: int
    unique_steady_initializer_count: int
    unique_step0_initializer_count: int
    shared_by_value_unique_count: int
    shared_by_value_unique_bytes: int
    shared_by_value_unique_fraction_of_steady: float
    shared_by_value_unique_fraction_of_step0: float
    potential_two_session_weight_bytes: int
    potential_combined_unique_weight_bytes: int
    potential_raw_initializer_savings_bytes: int
    potential_raw_initializer_savings_fraction: float
    largest_same_name_different: tuple[dict[str, Any], ...]
    largest_steady_only_names: tuple[dict[str, Any], ...]
    largest_step0_only_names: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CombinedEncoderResult:
    output_path: str
    shared_initializer_count: int
    shared_initializer_bytes: int
    then_branch_nodes: int
    else_branch_nodes: int
    checker_passed: bool
    checker_error: str | None
    ort_smoke_passed: bool | None
    ort_smoke_error: str | None


def _tensor_info(tensor: TensorProto) -> TensorInfo:
    array = np.ascontiguousarray(numpy_helper.to_array(tensor))
    return TensorInfo(
        name=tensor.name,
        dtype=str(array.dtype),
        shape=tuple(int(dim) for dim in array.shape),
        bytes=int(array.nbytes),
        sha256=hashlib.sha256(array.tobytes()).hexdigest(),
    )


def _initializer_infos(model: onnx.ModelProto) -> dict[str, TensorInfo]:
    return {tensor.name: _tensor_info(tensor) for tensor in model.graph.initializer}


def _signature_to_names(infos: dict[str, TensorInfo]) -> dict[tuple[str, tuple[int, ...], str], list[str]]:
    grouped: dict[tuple[str, tuple[int, ...], str], list[str]] = defaultdict(list)
    for info in infos.values():
        grouped[info.signature].append(info.name)
    return {signature: sorted(names) for signature, names in grouped.items()}


def _signature_bytes(infos: dict[str, TensorInfo]) -> dict[tuple[str, tuple[int, ...], str], int]:
    result: dict[tuple[str, tuple[int, ...], str], int] = {}
    for info in infos.values():
        result[info.signature] = max(result.get(info.signature, 0), info.bytes)
    return result


def _op_counts(model: onnx.ModelProto) -> dict[str, int]:
    return dict(sorted(Counter(node.op_type for node in model.graph.node).items()))


def _top_infos(names: list[str], infos: dict[str, TensorInfo], *, limit: int = 12) -> tuple[dict[str, Any], ...]:
    rows = sorted((infos[name] for name in names), key=lambda info: (-info.bytes, info.name))[:limit]
    return tuple(
        {
            "name": info.name,
            "dtype": info.dtype,
            "shape": list(info.shape),
            "bytes": info.bytes,
            "sha256": info.sha256,
        }
        for info in rows
    )


def audit_initializers(*, steady_path: Path, step0_path: Path) -> EncoderInitializerAudit:
    steady = onnx.load(steady_path)
    step0 = onnx.load(step0_path)
    steady_infos = _initializer_infos(steady)
    step0_infos = _initializer_infos(step0)
    all_names = set(steady_infos) | set(step0_infos)
    same_name_same_value = [
        name
        for name in all_names
        if name in steady_infos and name in step0_infos and steady_infos[name] == step0_infos[name]
    ]
    same_name_different = [
        name
        for name in all_names
        if name in steady_infos and name in step0_infos and steady_infos[name] != step0_infos[name]
    ]
    steady_only = [name for name in steady_infos if name not in step0_infos]
    step0_only = [name for name in step0_infos if name not in steady_infos]

    steady_signature_bytes = _signature_bytes(steady_infos)
    step0_signature_bytes = _signature_bytes(step0_infos)
    shared_signatures = set(steady_signature_bytes) & set(step0_signature_bytes)
    unique_steady_bytes = sum(steady_signature_bytes.values())
    unique_step0_bytes = sum(step0_signature_bytes.values())
    shared_unique_bytes = sum(steady_signature_bytes[signature] for signature in shared_signatures)
    combined_unique_bytes = sum((steady_signature_bytes | step0_signature_bytes).values())
    two_session_bytes = sum(info.bytes for info in steady_infos.values()) + sum(
        info.bytes for info in step0_infos.values()
    )
    savings_bytes = two_session_bytes - combined_unique_bytes

    same_name_different_top = sorted(
        (steady_infos[name] for name in same_name_different), key=lambda info: (-info.bytes, info.name)
    )[:12]

    return EncoderInitializerAudit(
        steady_path=str(steady_path),
        step0_path=str(step0_path),
        steady_nodes=len(steady.graph.node),
        step0_nodes=len(step0.graph.node),
        steady_op_counts=_op_counts(steady),
        step0_op_counts=_op_counts(step0),
        steady_initializer_count=len(steady_infos),
        step0_initializer_count=len(step0_infos),
        steady_initializer_bytes=sum(info.bytes for info in steady_infos.values()),
        step0_initializer_bytes=sum(info.bytes for info in step0_infos.values()),
        same_name_same_value_count=len(same_name_same_value),
        same_name_same_value_bytes=sum(steady_infos[name].bytes for name in same_name_same_value),
        same_name_different_count=len(same_name_different),
        same_name_different_bytes=sum(steady_infos[name].bytes for name in same_name_different),
        steady_only_name_count=len(steady_only),
        step0_only_name_count=len(step0_only),
        unique_steady_initializer_count=len(steady_signature_bytes),
        unique_step0_initializer_count=len(step0_signature_bytes),
        shared_by_value_unique_count=len(shared_signatures),
        shared_by_value_unique_bytes=shared_unique_bytes,
        shared_by_value_unique_fraction_of_steady=(
            shared_unique_bytes / unique_steady_bytes if unique_steady_bytes else 0.0
        ),
        shared_by_value_unique_fraction_of_step0=(
            shared_unique_bytes / unique_step0_bytes if unique_step0_bytes else 0.0
        ),
        potential_two_session_weight_bytes=two_session_bytes,
        potential_combined_unique_weight_bytes=combined_unique_bytes,
        potential_raw_initializer_savings_bytes=savings_bytes,
        potential_raw_initializer_savings_fraction=savings_bytes / two_session_bytes if two_session_bytes else 0.0,
        largest_same_name_different=tuple(
            {
                "name": info.name,
                "dtype": info.dtype,
                "shape": list(info.shape),
                "bytes": info.bytes,
                "steady_sha256": info.sha256,
                "step0_sha256": step0_infos[info.name].sha256,
            }
            for info in same_name_different_top
        ),
        largest_steady_only_names=_top_infos(steady_only, steady_infos),
        largest_step0_only_names=_top_infos(step0_only, step0_infos),
    )


def _canonical_initializer_map(
    steady: onnx.ModelProto, step0: onnx.ModelProto
) -> tuple[dict[str, str], dict[str, str], dict[tuple[str, tuple[int, ...], str], TensorProto]]:
    steady_infos = _initializer_infos(steady)
    step0_infos = _initializer_infos(step0)
    steady_groups = _signature_to_names(steady_infos)
    step0_groups = _signature_to_names(step0_infos)
    signatures = sorted(
        set(steady_groups) | set(step0_groups),
        key=lambda signature: (signature[0], signature[1], signature[2]),
    )
    steady_name_map: dict[str, str] = {}
    step0_name_map: dict[str, str] = {}
    tensors_by_signature: dict[tuple[str, tuple[int, ...], str], TensorProto] = {}
    steady_tensors = {tensor.name: tensor for tensor in steady.graph.initializer}
    step0_tensors = {tensor.name: tensor for tensor in step0.graph.initializer}
    for index, signature in enumerate(signatures):
        steady_names = steady_groups.get(signature, [])
        step0_names = step0_groups.get(signature, [])
        candidate_names = steady_names + step0_names
        # Always use synthetic names. A single global original-name map is unsafe because the
        # two source graphs can reuse the same initializer name for different tensor values.
        canonical_name = f"shared_initializer_{index}"
        source_name = candidate_names[0]
        source_tensor = steady_tensors.get(source_name) or step0_tensors[source_name]
        tensor = copy.deepcopy(source_tensor)
        tensor.name = canonical_name
        tensors_by_signature[signature] = tensor
        for name in steady_names:
            steady_name_map[name] = canonical_name
        for name in step0_names:
            step0_name_map[name] = canonical_name
    return steady_name_map, step0_name_map, tensors_by_signature


def _rewrite_branch_graph(
    model: onnx.ModelProto, initializer_name_map: dict[str, str], *, name: str
) -> onnx.GraphProto:
    graph = copy.deepcopy(model.graph)
    graph.name = name
    graph_output_names = {value.name for value in graph.output}
    outer_capture_names = {value.name for value in graph.input} | set(initializer_name_map.values())
    local_value_names = {
        output_name
        for node in graph.node
        for output_name in node.output
        if output_name and output_name not in graph_output_names and output_name not in outer_capture_names
    }
    local_name_map = {value_name: f"{name}/{value_name}" for value_name in local_value_names}
    for node in graph.node:
        if node.name:
            node.name = f"{name}/{node.name}"
        for index, input_name in enumerate(node.input):
            if input_name in initializer_name_map:
                node.input[index] = initializer_name_map[input_name]
            elif input_name in local_name_map:
                node.input[index] = local_name_map[input_name]
        for index, output_name in enumerate(node.output):
            if output_name in local_name_map:
                node.output[index] = local_name_map[output_name]
    for value_info in graph.value_info:
        if value_info.name in local_name_map:
            value_info.name = local_name_map[value_info.name]
    del graph.initializer[:]
    del graph.sparse_initializer[:]
    # Leave branch graph inputs empty. ONNX control-flow subgraphs can reference outer-scope
    # values, and If does not pass non-condition inputs positionally.
    del graph.input[:]
    return graph


def build_combined_encoder(
    *, steady_path: Path, step0_path: Path, output_path: Path, run_checker: bool = True, ort_smoke: bool = False
) -> CombinedEncoderResult:
    steady = onnx.load(steady_path)
    step0 = onnx.load(step0_path)
    steady_initializer_name_map, step0_initializer_name_map, tensors_by_signature = _canonical_initializer_map(
        steady, step0
    )
    then_branch = _rewrite_branch_graph(step0, step0_initializer_name_map, name="encoder_step0_branch")
    else_branch = _rewrite_branch_graph(steady, steady_initializer_name_map, name="encoder_steady_branch")

    inputs = [copy.deepcopy(value) for value in steady.graph.input]
    inputs.append(helper.make_tensor_value_info("is_first_chunk", TensorProto.BOOL, []))
    outputs = [copy.deepcopy(value) for value in steady.graph.output]
    if_node = helper.make_node(
        "If",
        inputs=["is_first_chunk"],
        outputs=[value.name for value in outputs],
        name="nemotron_encoder_step0_switch",
        then_branch=then_branch,
        else_branch=else_branch,
    )
    graph = helper.make_graph(
        [if_node],
        "nemotron_combined_encoder_shared_initializers",
        inputs,
        outputs,
        initializer=[copy.deepcopy(tensor) for tensor in tensors_by_signature.values()],
    )
    model = helper.make_model(graph, opset_imports=[copy.deepcopy(opset) for opset in steady.opset_import])
    model.ir_version = steady.ir_version
    model.producer_name = "parakeet-run-prototype-shared-encoder"
    model.producer_version = "0"
    model.doc_string = (
        "Prototype combined Nemotron encoder. The If branches capture outer audio/cache inputs and shared "
        "top-level initializers; generated post-export for RAM feasibility measurement."
    )

    checker_passed = False
    checker_error: str | None = None
    if run_checker:
        try:
            onnx.checker.check_model(model)
            checker_passed = True
        except Exception as exc:  # pragma: no cover - exact checker exception type varies by onnx version
            checker_error = f"{type(exc).__name__}: {exc}"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, output_path)

    ort_smoke_passed: bool | None = None
    ort_smoke_error: str | None = None
    if ort_smoke:
        try:
            _run_ort_smoke(output_path)
            ort_smoke_passed = True
        except Exception as exc:  # pragma: no cover - smoke is integration exercised by CLI
            ort_smoke_passed = False
            ort_smoke_error = f"{type(exc).__name__}: {exc}"

    shared_bytes = sum(
        int(np.ascontiguousarray(numpy_helper.to_array(tensor)).nbytes) for tensor in tensors_by_signature.values()
    )
    return CombinedEncoderResult(
        output_path=str(output_path),
        shared_initializer_count=len(tensors_by_signature),
        shared_initializer_bytes=shared_bytes,
        then_branch_nodes=len(then_branch.node),
        else_branch_nodes=len(else_branch.node),
        checker_passed=checker_passed,
        checker_error=checker_error,
        ort_smoke_passed=ort_smoke_passed,
        ort_smoke_error=ort_smoke_error,
    )


def _input_shape(input_value: onnx.ValueInfoProto) -> tuple[int, ...]:
    dims: list[int] = []
    for dim in input_value.type.tensor_type.shape.dim:
        value = int(dim.dim_value) if dim.dim_value > 0 else 1
        dims.append(value)
    return tuple(dims)


def _run_ort_smoke(path: Path) -> None:
    import onnxruntime as ort

    model = onnx.load(path, load_external_data=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds: dict[str, np.ndarray] = {}
    for input_value in model.graph.input:
        if input_value.name == "is_first_chunk":
            feeds[input_value.name] = np.array(True)
            continue
        elem_type = input_value.type.tensor_type.elem_type
        shape = _input_shape(input_value)
        if elem_type == TensorProto.INT64:
            feeds[input_value.name] = np.ones(shape, dtype=np.int64)
        else:
            feeds[input_value.name] = np.zeros(shape, dtype=np.float32)
    session.run(None, feeds)
    feeds["is_first_chunk"] = np.array(False)
    session.run(None, feeds)


def format_bytes(value: int) -> str:
    return f"{value / (1024 * 1024):.2f} MiB"


def format_markdown(report: dict[str, Any]) -> str:
    audit = report["audit"]
    lines = [
        "# Nemotron encoder-step0 shared initializer audit",
        "",
        f"Steady encoder: `{audit['steady_path']}`",
        f"Step0 encoder: `{audit['step0_path']}`",
        "",
        "## Summary",
        "",
        f"- steady initializers: `{audit['steady_initializer_count']}` / "
        f"`{format_bytes(audit['steady_initializer_bytes'])}`",
        f"- step0 initializers: `{audit['step0_initializer_count']}` / "
        f"`{format_bytes(audit['step0_initializer_bytes'])}`",
        f"- same-name same-value bytes: `{format_bytes(audit['same_name_same_value_bytes'])}`",
        f"- shared-by-value unique bytes: `{format_bytes(audit['shared_by_value_unique_bytes'])}`",
        f"- shared-by-value fraction of steady unique bytes: "
        f"`{audit['shared_by_value_unique_fraction_of_steady']:.4f}`",
        f"- potential two-session raw initializer bytes: `{format_bytes(audit['potential_two_session_weight_bytes'])}`",
        f"- potential combined raw initializer bytes: "
        f"`{format_bytes(audit['potential_combined_unique_weight_bytes'])}`",
        f"- potential raw initializer savings: "
        f"`{format_bytes(audit['potential_raw_initializer_savings_bytes'])}` "
        f"(`{audit['potential_raw_initializer_savings_fraction']:.4f}`)",
        "",
        "## Name-level differences",
        "",
        f"- same-name different tensors: `{audit['same_name_different_count']}` / "
        f"`{format_bytes(audit['same_name_different_bytes'])}`",
        f"- steady-only names: `{audit['steady_only_name_count']}`",
        f"- step0-only names: `{audit['step0_only_name_count']}`",
        "",
    ]
    combined = report.get("combined_encoder")
    if combined is not None:
        lines += [
            "## Combined encoder prototype",
            "",
            f"- output: `{combined['output_path']}`",
            f"- shared initializers: `{combined['shared_initializer_count']}` / "
            f"`{format_bytes(combined['shared_initializer_bytes'])}`",
            f"- then/step0 branch nodes: `{combined['then_branch_nodes']}`",
            f"- else/steady branch nodes: `{combined['else_branch_nodes']}`",
            f"- ONNX checker passed: `{combined['checker_passed']}`",
            f"- ORT smoke passed: `{combined['ort_smoke_passed']}`",
        ]
        if combined.get("checker_error"):
            lines.append(f"- checker error: `{combined['checker_error']}`")
        if combined.get("ort_smoke_error"):
            lines.append(f"- ORT smoke error: `{combined['ort_smoke_error']}`")
        lines.append("")
    lines += [
        "## Interpretation",
        "",
        "This audit measures raw ONNX initializer sharing only. Actual process RSS can still be higher because "
        "ONNX Runtime may build branch-local execution plans, prepacked MatMul/GEMM weights, and allocator arenas. "
        "A combined graph must therefore be validated with current RSS measurements before claiming product "
        "RAM savings.",
    ]
    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path, help="Nemotron runtime directory")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--combined-out", type=Path, help="write a prototype combined encoder ONNX model")
    parser.add_argument("--skip-checker", action="store_true", help="do not run onnx.checker on the combined model")
    parser.add_argument("--ort-smoke", action="store_true", help="run a simple ORT smoke test for the combined model")
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    steady_path = args.model_path / ENCODER_MODEL
    step0_path = args.model_path / ENCODER_STEP0_MODEL
    audit = audit_initializers(steady_path=steady_path, step0_path=step0_path)
    report: dict[str, Any] = {"model_path": str(args.model_path), "audit": asdict(audit)}
    if args.combined_out is not None:
        combined = build_combined_encoder(
            steady_path=steady_path,
            step0_path=step0_path,
            output_path=args.combined_out,
            run_checker=not args.skip_checker,
            ort_smoke=args.ort_smoke,
        )
        report["combined_encoder"] = asdict(combined)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = format_markdown(report)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(markdown)


if __name__ == "__main__":
    main()
