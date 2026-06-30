#!/usr/bin/env python3
"""Benchmark a persistent in-process ggml Nemotron streaming session.

This exports multiple real Nemotron encoder chunk fixtures, resolves fixed-shape
auto-lowering against the chunk contract, converts both the first-chunk
`encoder-step0` and steady-state `encoder-model` graphs, and invokes the C++
bench binary once so model/decoder artifacts are loaded once for the whole run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CONVERTER = REPO / "tools/convert_nemotron_encoder_to_ggml.py"
BUILD_SCRIPT = REPO / "tools/build_nemotron_ggml_encoder_bench.sh"
NO_ORT_RUNNER = REPO / "tools/run_nemotron_ggml_no_ort_encoder_tokens.py"
FIXTURE_EXPORT = REPO / "tools/export_nemotron_encoder_chunk_fixture.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module {name}: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_no_ort_runner = _load_module("run_nemotron_ggml_no_ort_encoder_tokens", NO_ORT_RUNNER)
_fixture_export = _load_module("export_nemotron_encoder_chunk_fixture", FIXTURE_EXPORT)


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


def _fixture_input_shapes(manifest_path: Path) -> dict[str, list[int]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {str(t["name"]): list(t["shape"]) for t in payload["tensors"] if t["role"] == "input"}


def _resolve_streaming_lowering_mode(
    *,
    runtime_dir: Path,
    fixture_manifests: list[Path],
    requested_mode: str,
) -> tuple[bool, bool, dict[str, list[int]], list[dict[str, list[int]]]]:
    profile = _no_ort_runner._fixed_streaming_input_shape_profile(runtime_dir)
    actual_shapes = [_fixture_input_shapes(path) for path in fixture_manifests]
    eligible = bool(profile) and all(
        all(tuple(shapes.get(name, [])) == shape for name, shape in profile.items()) for shapes in actual_shapes
    )
    rendered_profile = {name: list(shape) for name, shape in profile.items()}
    if requested_mode == "off":
        return False, eligible, rendered_profile, actual_shapes
    if requested_mode == "on" and not eligible:
        raise ValueError(
            "fixed-shape lowering was requested for persistent streaming, but at least one fixture does not "
            f"match the Nemotron streaming chunk contract: expected={rendered_profile} actual={actual_shapes}"
        )
    return eligible, eligible, rendered_profile, actual_shapes


def _export_chunk_fixtures(*, runtime_dir: Path, audio_path: Path, chunk_count: int, out_dir: Path) -> list[Path]:
    exporter = _fixture_export.NemotronEncoderChunkReferenceExporter(runtime_dir)
    manifests: list[Path] = []
    for chunk_index in range(chunk_count):
        fixture = exporter.export_chunk(audio_path=audio_path, chunk_index=chunk_index)
        bundle_dir = out_dir / f"chunk-{chunk_index:04d}"
        manifest = _fixture_export._write_fixture_bundle(bundle_dir, fixture)
        manifests.append(manifest)
    return manifests


def _ensure_full_encoder_graph_model(
    *,
    source_onnx_path: Path,
    runtime_dir: Path,
    cache_dir: Path,
    lower_fixed_input_shapes: bool,
) -> Path:
    return _no_ort_runner._ensure_full_encoder_graph_model(
        source_onnx_path=source_onnx_path,
        runtime_dir=runtime_dir,
        converter=CONVERTER,
        cache_dir=cache_dir,
        lower_fixed_input_shapes=lower_fixed_input_shapes,
    )


def _ensure_decoder_artifacts(*, decoder_weights: Path, decoder_cell_dir: Path) -> dict[str, Path]:
    lstm1, lstm2 = _no_ort_runner._ensure_decoder_lstm_cells(
        weights_npz=decoder_weights,
        cell_dir=decoder_cell_dir,
        converter=CONVERTER,
    )
    enc_proj, pred_proj, joint_logits = _no_ort_runner._ensure_decoder_joint_seams(
        weights_npz=decoder_weights,
        seam_dir=decoder_cell_dir,
        converter=CONVERTER,
    )
    embed = _no_ort_runner._ensure_decoder_embedding_seam(
        weights_npz=decoder_weights,
        seam_dir=decoder_cell_dir,
        converter=CONVERTER,
    )
    argmax = _no_ort_runner._ensure_decoder_argmax_seam(
        seam_dir=decoder_cell_dir,
        converter=CONVERTER,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, default=REPO / ".tmp/nemotron-dual-export-fresh")
    parser.add_argument(
        "--audio-path",
        type=Path,
        default=REPO / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav",
    )
    parser.add_argument("--chunk-count", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bench-binary", type=Path, default=None)
    parser.add_argument(
        "--fast-cpu-matmul",
        action="store_true",
        help="pass --fast-cpu-matmul to the C++ runner; default keeps ggml MatMul for proof compatibility",
    )
    parser.add_argument(
        "--fast-cpu-matmul-backend",
        choices=["openmp", "blas"],
        default="openmp",
        help="backend for --fast-cpu-matmul; blas passes --fast-cpu-matmul-blas to the C++ runner",
    )
    parser.add_argument(
        "--encoder-session-mode",
        choices=["step0-and-next", "single-step0", "single-next"],
        default="step0-and-next",
        help=(
            "step0-and-next uses the first-chunk encoder for chunk 0 and the steady-state encoder after that; "
            "single-* modes load only one encoder graph for memory/throughput probes"
        ),
    )
    parser.add_argument(
        "--full-graph-lowering",
        choices=["auto", "off", "on"],
        default="auto",
        help="auto applies fixed-shape lowering only when every exported chunk matches the streaming contract",
    )
    parser.add_argument(
        "--decoder-weights",
        type=Path,
        default=REPO / ".tmp/ggml-pure-decoder-weights/decoder_weights.npz",
    )
    parser.add_argument("--decoder-cell-dir", type=Path, default=REPO / ".tmp/ggml-decoder-cells")
    parser.add_argument("--work-dir", type=Path, default=REPO / ".tmp/ggml-streaming-session-bench")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.chunk_count < 1:
        raise ValueError("--chunk-count must be >= 1")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.work_dir / "result.json"
    bench_binary = _ensure_bench_binary(args.bench_binary, args.work_dir / "build")
    fixture_manifests = _export_chunk_fixtures(
        runtime_dir=args.runtime_dir,
        audio_path=args.audio_path,
        chunk_count=args.chunk_count,
        out_dir=args.work_dir / "fixtures",
    )
    lowering_applied, lowering_eligible, lowering_profile, actual_shapes = _resolve_streaming_lowering_mode(
        runtime_dir=args.runtime_dir,
        fixture_manifests=fixture_manifests,
        requested_mode=args.full_graph_lowering,
    )

    step0_model: Path | None = None
    next_model: Path | None = None
    if args.encoder_session_mode in {"step0-and-next", "single-step0"}:
        step0_model = _ensure_full_encoder_graph_model(
            source_onnx_path=args.runtime_dir / "encoder-step0" / "encoder-model.onnx",
            runtime_dir=args.runtime_dir,
            cache_dir=args.work_dir / "models" / "step0",
            lower_fixed_input_shapes=lowering_applied,
        )
    if args.encoder_session_mode in {"step0-and-next", "single-next"}:
        next_model = _ensure_full_encoder_graph_model(
            source_onnx_path=args.runtime_dir / "encoder-model.onnx",
            runtime_dir=args.runtime_dir,
            cache_dir=args.work_dir / "models" / "next",
            lower_fixed_input_shapes=lowering_applied,
        )
    primary_model = next_model if args.encoder_session_mode == "single-next" else step0_model
    if primary_model is None:
        raise RuntimeError("failed to resolve primary encoder model")
    decoder_artifacts = _ensure_decoder_artifacts(
        decoder_weights=args.decoder_weights,
        decoder_cell_dir=args.decoder_cell_dir,
    )

    manifest_list_path = args.work_dir / "fixture-manifests.txt"
    manifest_list_path.write_text("\n".join(str(path) for path in fixture_manifests) + "\n", encoding="utf-8")
    bench_report_path = args.work_dir / "bench-report.json"
    session_output_path = args.work_dir / "session-output.json"
    proc = _run(
        [
            bench_binary,
            "--model",
            primary_model,
            *(
                ["--streaming-next-model", next_model]
                if args.encoder_session_mode == "step0-and-next" and next_model is not None
                else []
            ),
            "--streaming-fixture-manifest-list",
            manifest_list_path,
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--threads",
            str(args.threads),
            *(
                ["--fast-cpu-matmul-blas"]
                if args.fast_cpu_matmul and args.fast_cpu_matmul_backend == "blas"
                else (["--fast-cpu-matmul"] if args.fast_cpu_matmul else [])
            ),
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
            args.runtime_dir / "vocab.txt",
            "--streaming-session-output-json",
            session_output_path,
            "--json-out",
            bench_report_path,
        ],
        timeout=1800,
    )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)

    bench_report = json.loads(bench_report_path.read_text(encoding="utf-8"))
    session_output = json.loads(session_output_path.read_text(encoding="utf-8"))
    result = {
        "runtime_dir": str(args.runtime_dir),
        "audio_path": str(args.audio_path),
        "chunk_count_requested": args.chunk_count,
        "fixture_manifests": [str(path) for path in fixture_manifests],
        "fixture_manifest_list": str(manifest_list_path),
        "bench_binary": str(bench_binary),
        "threads": args.threads,
        "encoder_session_mode": args.encoder_session_mode,
        "fast_cpu_matmul": args.fast_cpu_matmul,
        "fast_cpu_matmul_backend": args.fast_cpu_matmul_backend if args.fast_cpu_matmul else None,
        "full_graph_lowering_requested": args.full_graph_lowering,
        "full_graph_lowering_applied": lowering_applied,
        "full_graph_lowering_eligible": lowering_eligible,
        "full_graph_lowering_profile": lowering_profile,
        "fixture_input_shapes": actual_shapes,
        "step0_model": str(step0_model) if step0_model is not None else None,
        "next_model": str(next_model) if next_model is not None else None,
        "primary_model": str(primary_model),
        "bench_report_path": str(bench_report_path),
        "session_output_path": str(session_output_path),
        "bench_report": bench_report,
        "session_output": session_output,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
