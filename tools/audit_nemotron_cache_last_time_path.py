#!/usr/bin/env python3
"""Audit the cache_last_time_next producer path on a real Nemotron chunk fixture."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as oh

REPO = Path(__file__).resolve().parents[1]
CONVERTER = REPO / "tools/convert_nemotron_encoder_to_ggml.py"
FIXTURE_EXPORT = REPO / "tools/export_nemotron_encoder_chunk_fixture.py"


@dataclass(frozen=True)
class OutputError:
    name: str
    shape: list[int]
    max_abs_error: float
    max_rel_error: float


@dataclass(frozen=True)
class CacheTimeAuditReport:
    runtime_dir: str
    audio_path: str
    chunk_index: int
    source_model: str
    extracted_model: str
    converted_model: str
    output_names: list[str]
    errors: list[OutputError]
    first_large_error_name: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime_dir": self.runtime_dir,
            "audio_path": self.audio_path,
            "chunk_index": self.chunk_index,
            "source_model": self.source_model,
            "extracted_model": self.extracted_model,
            "converted_model": self.converted_model,
            "output_names": self.output_names,
            "errors": [asdict(x) for x in self.errors],
            "first_large_error_name": self.first_large_error_name,
        }


def _run(cmd: list[str | Path], *, timeout: int) -> None:
    subprocess.run([str(x) for x in cmd], cwd=str(REPO), check=True, timeout=timeout)


def _export_fixture(*, runtime_dir: Path, audio_path: Path, chunk_index: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            FIXTURE_EXPORT,
            "--runtime-dir",
            runtime_dir,
            "--audio-path",
            audio_path,
            "--chunk-index",
            str(chunk_index),
            "--output-npz",
            out_dir / "chunk.npz",
            "--output-json",
            out_dir / "chunk-report.json",
            "--output-bundle-dir",
            out_dir / "chunk-bundle",
        ],
        timeout=240,
    )
    return out_dir / "chunk-bundle" / "fixture-manifest.json"


def _load_inputs_from_fixture(fixture_manifest: Path) -> dict[str, np.ndarray]:
    payload = json.loads(fixture_manifest.read_text(encoding="utf-8"))
    base = fixture_manifest.parent
    feeds: dict[str, np.ndarray] = {}
    for tensor in payload["tensors"]:
        if tensor["role"] != "input":
            continue
        dtype = {"float32": np.float32, "int64": np.int64, "bool": np.bool_}[tensor["dtype"]]
        feeds[str(tensor["name"])] = np.fromfile(base / tensor["path"], dtype=dtype).reshape(tuple(tensor["shape"]))
    return feeds


def _make_extracted_model(*, source_model: Path, output_names: list[str], out_path: Path) -> None:
    model = onnx.load(str(source_model), load_external_data=True)
    shape_model = onnx.load(str(source_model), load_external_data=False)
    inferred = onnx.shape_inference.infer_shapes(shape_model)
    graph = inferred.graph
    value_info_by_name = {
        value.name: value for value in list(graph.value_info) + list(graph.output) + list(graph.input)
    }
    output_infos = []
    for name in output_names:
        value = value_info_by_name.get(name)
        if value is None:
            raise KeyError(f"missing value_info for output {name}")
        output_infos.append(value)
    extracted = oh.make_model(
        oh.make_graph(
            list(model.graph.node),
            "cache_time_audit",
            list(model.graph.input),
            output_infos,
            list(model.graph.initializer),
        ),
        opset_imports=list(model.opset_import),
    )
    extracted.ir_version = model.ir_version
    onnx.save_model(extracted, str(out_path), save_as_external_data=True, all_tensors_to_one_file=False)


def _convert_model(*, runtime_dir: Path, source_onnx: Path, out_model: Path) -> None:
    _run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            CONVERTER,
            "--runtime-dir",
            runtime_dir,
            "--source-onnx-path",
            source_onnx,
            "--output",
            out_model,
            "--precision",
            "fp32",
        ],
        timeout=240,
    )


def _run_ort(*, model_path: Path, feeds: dict[str, np.ndarray], output_names: list[str]) -> dict[str, np.ndarray]:
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    values = sess.run(output_names, feeds)
    return {name: np.asarray(value) for name, value in zip(output_names, values, strict=True)}


def _run_bench(*, bench_binary: Path, model_path: Path, fixture_manifest: Path, out_dir: Path) -> dict[str, np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = out_dir / "graph-outputs"
    _run(
        [
            bench_binary,
            "--model",
            model_path,
            "--fixture-manifest",
            fixture_manifest,
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-graph-outputs-dir",
            outputs_dir,
            "--json-out",
            out_dir / "bench-report.json",
        ],
        timeout=240,
    )
    manifest = json.loads((outputs_dir / "manifest.json").read_text(encoding="utf-8"))
    outputs: dict[str, np.ndarray] = {}
    for item in manifest["outputs"]:
        dtype = {"float32": np.float32, "int64": np.int64, "bool": np.bool_}[item["dtype"]]
        outputs[str(item["name"])] = np.fromfile(outputs_dir / item["path"], dtype=dtype).reshape(tuple(item["shape"]))
    return outputs


def _compare(
    output_names: list[str], ort_outputs: dict[str, np.ndarray], bench_outputs: dict[str, np.ndarray]
) -> list[OutputError]:
    rows: list[OutputError] = []
    for name in output_names:
        a = bench_outputs[name]
        b = ort_outputs[name]
        if np.issubdtype(a.dtype, np.floating):
            abs_err = float(np.max(np.abs(a - b)))
            rel_err = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
        else:
            abs_err = float(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64))))
            rel_err = 0.0
        rows.append(
            OutputError(name=name, shape=[int(x) for x in a.shape], max_abs_error=abs_err, max_rel_error=rel_err)
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--chunk-index", type=int, default=0)
    parser.add_argument("--bench-binary", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=REPO / ".tmp/ggml-cache-time-audit")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    fixture_manifest = _export_fixture(
        runtime_dir=args.runtime_dir,
        audio_path=args.audio_path,
        chunk_index=args.chunk_index,
        out_dir=args.work_dir / "fixture",
    )
    source_model = args.runtime_dir / "encoder-step0/encoder-model.onnx"
    output_names = [f"/layers.{i}/conv/depthwise_conv/Slice_2_output_0" for i in range(24)] + [
        "/Concat_5_output_0",
        "cache_last_time_next",
    ]
    extracted_model = args.work_dir / "cache-time-path.onnx"
    converted_model = args.work_dir / "cache-time-path.nggb"
    _make_extracted_model(source_model=source_model, output_names=output_names, out_path=extracted_model)
    _convert_model(runtime_dir=args.runtime_dir, source_onnx=extracted_model, out_model=converted_model)
    feeds = _load_inputs_from_fixture(fixture_manifest)
    ort_outputs = _run_ort(model_path=extracted_model, feeds=feeds, output_names=output_names)
    bench_outputs = _run_bench(
        bench_binary=args.bench_binary,
        model_path=converted_model,
        fixture_manifest=fixture_manifest,
        out_dir=args.work_dir / "bench",
    )
    errors = _compare(output_names, ort_outputs, bench_outputs)
    first_large = next((row.name for row in errors if row.max_abs_error > 1e-3), None)
    report = CacheTimeAuditReport(
        runtime_dir=str(args.runtime_dir),
        audio_path=str(args.audio_path),
        chunk_index=args.chunk_index,
        source_model=str(source_model),
        extracted_model=str(extracted_model),
        converted_model=str(converted_model),
        output_names=output_names,
        errors=errors,
        first_large_error_name=first_large,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
