#!/usr/bin/env python3
"""Benchmark the in-process ggml Nemotron pipeline on a real chunk fixture.

This harness exports a real Nemotron chunk fixture, resolves whether the fixed-shape
lowered encoder graph is eligible, runs the C++ in-process pipeline (`--run-pipeline`),
and emits a combined JSON report. It can optionally run both plain and lowered encoder
models and assert/report token equality between them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CONVERTER = REPO / "tools/convert_nemotron_encoder_to_ggml.py"
FIXTURE_EXPORT = REPO / "tools/export_nemotron_encoder_chunk_fixture.py"
BUILD_SCRIPT = REPO / "tools/build_nemotron_ggml_encoder_bench.sh"
NO_ORT_RUNNER = REPO / "tools/run_nemotron_ggml_no_ort_encoder_tokens.py"

_SPEC = importlib.util.spec_from_file_location("run_nemotron_ggml_no_ort_encoder_tokens", NO_ORT_RUNNER)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"failed to load helper module: {NO_ORT_RUNNER}")
_no_ort_runner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _no_ort_runner
_SPEC.loader.exec_module(_no_ort_runner)


def _run(cmd: list[str | Path], *, timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(x) for x in cmd],
        cwd=str(REPO),
        check=False,
        timeout=timeout,
        capture_output=True,
        text=True,
    )


def _ensure_bench_binary(path: Path | None, build_dir: Path) -> Path:
    if path is not None and path.exists():
        return path
    proc = _run([BUILD_SCRIPT, build_dir], timeout=600)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)
    return Path(proc.stdout.strip().splitlines()[-1])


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
        timeout=300,
    )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)
    return bundle / "fixture-manifest.json"


def _load_fixture_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _fixture_input_shapes(path: Path) -> dict[str, list[int]]:
    payload = _load_fixture_manifest(path)
    return {str(t["name"]): list(t["shape"]) for t in payload["tensors"] if t["role"] == "input"}


def _resolve_pipeline_lowering_mode(
    *,
    runtime_dir: Path,
    fixture_manifest: Path,
    requested_mode: str,
) -> tuple[bool, bool, dict[str, list[int]], dict[str, list[int]]]:
    profile = _no_ort_runner._fixed_streaming_input_shape_profile(runtime_dir)
    actual_shapes = _fixture_input_shapes(fixture_manifest)
    eligible = bool(profile) and all(tuple(actual_shapes.get(name, [])) == shape for name, shape in profile.items())
    if requested_mode == "off":
        return False, eligible, {name: list(shape) for name, shape in profile.items()}, actual_shapes
    if requested_mode == "on":
        if not eligible:
            expected_shapes = {name: list(shape) for name, shape in profile.items()}
            raise ValueError(
                "fixed-shape lowering was requested for pipeline benchmarking, "
                "but fixture inputs do not match the Nemotron streaming chunk contract: "
                f"expected={expected_shapes} actual={actual_shapes}"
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
    return _no_ort_runner._ensure_full_encoder_graph_model(
        source_onnx_path=source_onnx_path,
        runtime_dir=runtime_dir,
        converter=converter,
        cache_dir=cache_dir,
        lower_fixed_input_shapes=lower_fixed_input_shapes,
    )


def _ensure_decoder_artifacts(*, decoder_weights: Path, decoder_cell_dir: Path, converter: Path) -> dict[str, Path]:
    lstm1, lstm2 = _no_ort_runner._ensure_decoder_lstm_cells(
        weights_npz=decoder_weights,
        cell_dir=decoder_cell_dir,
        converter=converter,
    )
    enc_proj, pred_proj, joint_logits = _no_ort_runner._ensure_decoder_joint_seams(
        weights_npz=decoder_weights,
        seam_dir=decoder_cell_dir,
        converter=converter,
    )
    embed = _no_ort_runner._ensure_decoder_embedding_seam(
        weights_npz=decoder_weights,
        seam_dir=decoder_cell_dir,
        converter=converter,
    )
    argmax = _no_ort_runner._ensure_decoder_argmax_seam(
        seam_dir=decoder_cell_dir,
        converter=converter,
    )
    return {
        "lstm1": lstm1,
        "lstm2": lstm2,
        "enc_proj": enc_proj,
        "pred_proj": pred_proj,
        "joint_logits": joint_logits,
        "embed": embed,
        "argmax": argmax,
    }


def _run_pipeline(
    *,
    bench_binary: Path,
    model_path: Path,
    fixture_manifest: Path,
    threads: int,
    decoder_artifacts: dict[str, Path],
    vocab_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline_json = out_dir / "pipeline-output.json"
    report_json = out_dir / "bench-report.json"
    proc = _run(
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
            "--threads",
            str(threads),
            "--run-pipeline",
            "--pipeline-lstm1",
            decoder_artifacts["lstm1"],
            "--pipeline-lstm2",
            decoder_artifacts["lstm2"],
            "--pipeline-enc-proj",
            decoder_artifacts["enc_proj"],
            "--pipeline-pred-proj",
            decoder_artifacts["pred_proj"],
            "--pipeline-joint-logits",
            decoder_artifacts["joint_logits"],
            "--pipeline-embed",
            decoder_artifacts["embed"],
            "--pipeline-argmax",
            decoder_artifacts["argmax"],
            "--pipeline-vocab",
            vocab_path,
            "--pipeline-output-json",
            pipeline_json,
            "--json-out",
            report_json,
        ],
        timeout=600,
    )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)
    bench_payload = json.loads(report_json.read_text(encoding="utf-8"))
    pipe_payload = json.loads(pipeline_json.read_text(encoding="utf-8"))
    fixture_payload = _load_fixture_manifest(fixture_manifest)
    audio_duration_s = float(fixture_payload["chunk_samples"]) / float(fixture_payload["sample_rate"])
    wall_s = float(bench_payload["row"]["per_run_wall_seconds"])
    return {
        "model_path": str(model_path),
        "bench_report_path": str(report_json),
        "pipeline_output_path": str(pipeline_json),
        "wall_s": wall_s,
        "audio_duration_s": audio_duration_s,
        "rtf": wall_s / audio_duration_s if audio_duration_s > 0 else None,
        "bench_report": bench_payload,
        "pipeline_output": pipe_payload,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, default=REPO / ".tmp/nemotron-dual-export-fresh")
    parser.add_argument(
        "--audio-path", type=Path, default=REPO / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"
    )
    parser.add_argument("--chunk-index", type=int, default=0)
    parser.add_argument("--bench-binary", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--converter", type=Path, default=CONVERTER)
    parser.add_argument(
        "--decoder-weights", type=Path, default=REPO / ".tmp/ggml-pure-decoder-weights/decoder_weights.npz"
    )
    parser.add_argument("--decoder-cell-dir", type=Path, default=REPO / ".tmp/ggml-decoder-cells")
    parser.add_argument(
        "--full-graph-lowering",
        choices=["auto", "off", "on"],
        default="auto",
        help=(
            "pipeline lowering mode: auto=use lowered graph only when the exported chunk fixture matches "
            "the Nemotron streaming chunk contract; off=always plain; on=require the contract and use lowered"
        ),
    )
    parser.add_argument("--compare-plain-and-lowered", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=REPO / ".tmp/ggml-pipeline-bench")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.work_dir / "result.json"
    bench_binary = _ensure_bench_binary(args.bench_binary, args.work_dir / "build")
    fixture_manifest = _export_fixture(
        runtime_dir=args.runtime_dir,
        audio_path=args.audio_path,
        chunk_index=args.chunk_index,
        out_dir=args.work_dir / "fixture",
    )
    lowering_applied, lowering_eligible, lowering_profile, actual_shapes = _resolve_pipeline_lowering_mode(
        runtime_dir=args.runtime_dir,
        fixture_manifest=fixture_manifest,
        requested_mode=args.full_graph_lowering,
    )
    encoder_model = args.runtime_dir / "encoder-step0" / "encoder-model.onnx"
    plain_model = _ensure_full_encoder_graph_model(
        source_onnx_path=encoder_model,
        runtime_dir=args.runtime_dir,
        converter=args.converter,
        cache_dir=args.work_dir / "full-graph-model",
        lower_fixed_input_shapes=False,
    )
    lowered_model = _ensure_full_encoder_graph_model(
        source_onnx_path=encoder_model,
        runtime_dir=args.runtime_dir,
        converter=args.converter,
        cache_dir=args.work_dir / "full-graph-model",
        lower_fixed_input_shapes=True,
    )
    selected_model = lowered_model if lowering_applied else plain_model
    decoder_artifacts = _ensure_decoder_artifacts(
        decoder_weights=args.decoder_weights,
        decoder_cell_dir=args.decoder_cell_dir,
        converter=args.converter,
    )
    vocab_path = args.runtime_dir / "vocab.txt"

    selected_run = _run_pipeline(
        bench_binary=bench_binary,
        model_path=selected_model,
        fixture_manifest=fixture_manifest,
        threads=args.threads,
        decoder_artifacts=decoder_artifacts,
        vocab_path=vocab_path,
        out_dir=args.work_dir / "selected",
    )

    plain_run = None
    lowered_run = None
    lowered_matches_plain_tokens = None
    lowered_matches_plain_text = None
    if args.compare_plain_and_lowered:
        plain_run = _run_pipeline(
            bench_binary=bench_binary,
            model_path=plain_model,
            fixture_manifest=fixture_manifest,
            threads=args.threads,
            decoder_artifacts=decoder_artifacts,
            vocab_path=vocab_path,
            out_dir=args.work_dir / "plain",
        )
        lowered_run = _run_pipeline(
            bench_binary=bench_binary,
            model_path=lowered_model,
            fixture_manifest=fixture_manifest,
            threads=args.threads,
            decoder_artifacts=decoder_artifacts,
            vocab_path=vocab_path,
            out_dir=args.work_dir / "lowered",
        )
        lowered_matches_plain_tokens = (
            plain_run["pipeline_output"]["tokens"] == lowered_run["pipeline_output"]["tokens"]
        )
        lowered_matches_plain_text = plain_run["pipeline_output"]["text"] == lowered_run["pipeline_output"]["text"]

    result = {
        "runtime_dir": str(args.runtime_dir),
        "audio_path": str(args.audio_path),
        "chunk_index": args.chunk_index,
        "fixture_manifest": str(fixture_manifest),
        "bench_binary": str(bench_binary),
        "threads": args.threads,
        "full_graph_lowering_requested": args.full_graph_lowering,
        "full_graph_lowering_applied": lowering_applied,
        "full_graph_lowering_eligible": lowering_eligible,
        "full_graph_lowering_profile": lowering_profile,
        "fixture_input_shapes": actual_shapes,
        "plain_model": str(plain_model),
        "lowered_model": str(lowered_model),
        "selected_model": str(selected_model),
        "selected_run": selected_run,
        "plain_run": plain_run,
        "lowered_run": lowered_run,
        "lowered_matches_plain_tokens": lowered_matches_plain_tokens,
        "lowered_matches_plain_text": lowered_matches_plain_text,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
