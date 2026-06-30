#!/usr/bin/env python3
"""Audit plain vs lowered ggml encoder-step0 graphs on a real chunk fixture."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CONVERTER = REPO / "tools/convert_nemotron_encoder_to_ggml.py"
FIXTURE_EXPORT = REPO / "tools/export_nemotron_encoder_chunk_fixture.py"
BUILD_SCRIPT = REPO / "tools/build_nemotron_ggml_encoder_bench.sh"


@dataclass(frozen=True)
class TensorErrorSummary:
    name: str
    max_abs_error: float
    max_rel_error: float


@dataclass(frozen=True)
class BenchRunSummary:
    report_path: str
    parity_status: str
    error_message: str
    unsupported_node: str
    unsupported_op: str


@dataclass(frozen=True)
class AuditReport:
    runtime_dir: str
    audio_path: str
    chunk_index: int
    bench_binary: str
    plain_model: str
    lowered_model: str
    plain_run: BenchRunSummary
    lowered_run: BenchRunSummary
    plain_vs_ref: list[TensorErrorSummary] | None
    lowered_vs_ref: list[TensorErrorSummary] | None
    lowered_vs_plain: list[TensorErrorSummary] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime_dir": self.runtime_dir,
            "audio_path": self.audio_path,
            "chunk_index": self.chunk_index,
            "bench_binary": self.bench_binary,
            "plain_model": self.plain_model,
            "lowered_model": self.lowered_model,
            "plain_run": asdict(self.plain_run),
            "lowered_run": asdict(self.lowered_run),
            "plain_vs_ref": None if self.plain_vs_ref is None else [asdict(x) for x in self.plain_vs_ref],
            "lowered_vs_ref": None if self.lowered_vs_ref is None else [asdict(x) for x in self.lowered_vs_ref],
            "lowered_vs_plain": None if self.lowered_vs_plain is None else [asdict(x) for x in self.lowered_vs_plain],
        }


def _ensure_bench_binary(path: Path | None, build_dir: Path) -> Path:
    if path is not None and path.exists():
        return path
    proc = subprocess.run(
        [str(BUILD_SCRIPT), str(build_dir)],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    return Path(proc.stdout.strip().splitlines()[-1])


def _run(cmd: list[str | Path], *, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(x) for x in cmd], cwd=str(REPO), check=False, timeout=timeout, text=True, capture_output=True
    )


def _convert_model(*, runtime_dir: Path, output: Path, lower: bool) -> None:
    cmd: list[str | Path] = [
        "uv",
        "run",
        "--no-sync",
        "python",
        CONVERTER,
        "--runtime-dir",
        runtime_dir,
        "--source-onnx-path",
        runtime_dir / "encoder-step0/encoder-model.onnx",
        "--output",
        output,
        "--precision",
        "fp32",
    ]
    if lower:
        cmd.append("--lower-fixed-input-shapes")
    proc = _run(cmd, timeout=240)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)


def _export_fixture(*, runtime_dir: Path, audio_path: Path, chunk_index: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / "chunk.npz"
    report = out_dir / "chunk-report.json"
    bundle = out_dir / "chunk-bundle"
    proc = _run(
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
            npz,
            "--output-json",
            report,
            "--output-bundle-dir",
            bundle,
        ],
        timeout=240,
    )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)
    if proc.stdout:
        print(proc.stdout, end="")
    return bundle / "fixture-manifest.json"


def _run_bench_dump(
    *, bench: Path, model: Path, fixture_manifest: Path, out_dir: Path
) -> tuple[BenchRunSummary, Path | None]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = out_dir / "graph-outputs"
    report = out_dir / "bench-report.json"
    proc = _run(
        [
            bench,
            "--model",
            model,
            "--fixture-manifest",
            fixture_manifest,
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-graph-outputs-dir",
            outputs_dir,
            "--json-out",
            report,
        ],
        timeout=240,
    )
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    payload = json.loads(report.read_text(encoding="utf-8"))
    row = payload.get("row", {})
    summary = BenchRunSummary(
        report_path=str(report),
        parity_status=str(row.get("parity_status", "unknown")),
        error_message=str(row.get("error_message", "")),
        unsupported_node=str(row.get("unsupported_node", "")),
        unsupported_op=str(row.get("unsupported_op", "")),
    )
    return summary, (outputs_dir if (outputs_dir / "manifest.json").exists() else None)


def _load_fixture_outputs(fixture_manifest: Path) -> dict[str, np.ndarray]:
    payload = json.loads(fixture_manifest.read_text(encoding="utf-8"))
    base = fixture_manifest.parent
    out: dict[str, np.ndarray] = {}
    for tensor in payload["tensors"]:
        if tensor["role"] != "output":
            continue
        dtype = {"float32": np.float32, "int64": np.int64, "bool": np.bool_}[tensor["dtype"]]
        out[str(tensor["name"])] = np.fromfile(base / tensor["path"], dtype=dtype).reshape(tuple(tensor["shape"]))
    return out


def _load_dumped_outputs(outputs_dir: Path) -> dict[str, np.ndarray]:
    manifest = json.loads((outputs_dir / "manifest.json").read_text(encoding="utf-8"))
    out: dict[str, np.ndarray] = {}
    for item in manifest["outputs"]:
        dtype = {"float32": np.float32, "int64": np.int64, "bool": np.bool_}[item["dtype"]]
        out[str(item["name"])] = np.fromfile(outputs_dir / item["path"], dtype=dtype).reshape(tuple(item["shape"]))
    return out


def _compare(lhs: dict[str, np.ndarray], rhs: dict[str, np.ndarray]) -> list[TensorErrorSummary]:
    rows: list[TensorErrorSummary] = []
    for name in lhs:
        a = lhs[name]
        b = rhs[name]
        if np.issubdtype(a.dtype, np.floating):
            abs_err = float(np.max(np.abs(a - b)))
            rel_err = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12)))
        else:
            abs_err = float(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64))))
            rel_err = 0.0
        rows.append(TensorErrorSummary(name=name, max_abs_error=abs_err, max_rel_error=rel_err))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--chunk-index", type=int, default=0)
    parser.add_argument("--bench-binary", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=REPO / ".tmp/ggml-lowering-audit-tool")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    bench = _ensure_bench_binary(args.bench_binary, args.work_dir / "build")
    fixture_manifest = _export_fixture(
        runtime_dir=args.runtime_dir,
        audio_path=args.audio_path,
        chunk_index=args.chunk_index,
        out_dir=args.work_dir / "fixture",
    )
    plain_model = args.work_dir / "encoder-step0-plain.nggb"
    lowered_model = args.work_dir / "encoder-step0-lowered.nggb"
    _convert_model(runtime_dir=args.runtime_dir, output=plain_model, lower=False)
    _convert_model(runtime_dir=args.runtime_dir, output=lowered_model, lower=True)
    plain_run, plain_outputs_dir = _run_bench_dump(
        bench=bench, model=plain_model, fixture_manifest=fixture_manifest, out_dir=args.work_dir / "plain"
    )
    lowered_run, lowered_outputs_dir = _run_bench_dump(
        bench=bench, model=lowered_model, fixture_manifest=fixture_manifest, out_dir=args.work_dir / "lowered"
    )
    ref_outputs = _load_fixture_outputs(fixture_manifest)
    plain_outputs = _load_dumped_outputs(plain_outputs_dir) if plain_outputs_dir is not None else None
    lowered_outputs = _load_dumped_outputs(lowered_outputs_dir) if lowered_outputs_dir is not None else None

    report = AuditReport(
        runtime_dir=str(args.runtime_dir),
        audio_path=str(args.audio_path),
        chunk_index=args.chunk_index,
        bench_binary=str(bench),
        plain_model=str(plain_model),
        lowered_model=str(lowered_model),
        plain_run=plain_run,
        lowered_run=lowered_run,
        plain_vs_ref=None if plain_outputs is None else _compare(plain_outputs, ref_outputs),
        lowered_vs_ref=None if lowered_outputs is None else _compare(lowered_outputs, ref_outputs),
        lowered_vs_plain=None
        if plain_outputs is None or lowered_outputs is None
        else _compare(lowered_outputs, plain_outputs),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
