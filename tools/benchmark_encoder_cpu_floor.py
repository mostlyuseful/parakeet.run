#!/usr/bin/env python3
"""Benchmark encoder-only CPU performance and extract encoder weights for Phase 0."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from parakeet_run.audio import load_wav_info
from parakeet_run.benchmark import collect_environment_metadata
from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import load_parakeet_onnx_asr_model
from parakeet_run.providers import resolve_onnxruntime_providers
from parakeet_run.vulkan_eval import run_provider_recognize_eval

DEFAULT_AUDIO_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"
TMP_DIR_DEFAULT = Path(".tmp")


@dataclass(frozen=True)
class EncoderFloorRun:
    """CPU-only encoder-only benchmark result."""

    audio_path: str
    model_path: str
    provider: str
    precision: str
    warmup_iterations: int
    iterations: int
    per_iteration_wall_clock_seconds: tuple[float, ...]
    avg_wall_clock_seconds: float
    median_wall_clock_seconds: float
    audio_duration_seconds: float
    median_real_time_factor: float
    avg_real_time_factor: float
    transcript: str
    encoder_outputs_shape: tuple[int, ...]
    encoder_lengths_shape: tuple[int, ...]
    encoder_outputs_dtype: str
    encoder_lengths_dtype: str


@dataclass(frozen=True)
class EncoderFloorComparison:
    """Cross-run comparison between encoder-only and full CPU ASR timings."""

    model_path: str
    audio_path: str
    short_description: str
    encoder_floor_median_wall_clock_seconds: float
    encoder_floor_avg_wall_clock_seconds: float
    encoder_floor_median_real_time_factor: float
    cpu_full_median_wall_clock_seconds: float
    cpu_full_avg_wall_clock_seconds: float
    cpu_full_median_real_time_factor: float
    overhead_wall_clock_seconds: float
    encoder_share_of_full_cpu_wall_clock: float
    encoder_vs_full_median_speedup: float


def _resolve_model_dir(path: Path) -> Path:
    if path.is_dir():
        return path
    if path.name == "encoder-model.onnx":
        return path.parent
    raise SystemExit(f"model path must be a model directory or encoder-model.onnx file: {path}")


def _encoder_model_path(model_path: Path) -> Path:
    resolved = _resolve_model_dir(model_path)
    encoder = resolved / "encoder-model.onnx"
    if not encoder.is_file():
        raise SystemExit(f"encoder-model.onnx not found under: {resolved}")
    return encoder


def _load_audio_features(*, audio_path: Path, model):
    if not audio_path.is_file():
        raise SystemExit(f"audio fixture does not exist: {audio_path}")

    from onnx_asr.utils import read_wav_files

    waveforms, waveforms_lens, sample_rate = read_wav_files(str(audio_path))
    waveforms, waveforms_lens = model.resampler(waveforms, waveforms_lens, sample_rate)

    asr = model.asr
    features, features_lens = asr._preprocessor(waveforms, waveforms_lens)
    return features, features_lens


def _extract_encoder_features_from_ort(*, audio_path: Path, model_path: Path, precision: Precision) -> tuple:
    """Run ORT encoder to extract post-subsampling features and pos_enc for numpy floor."""
    import onnxruntime as ort

    encoder = _encoder_model_path(model_path)
    providers = resolve_onnxruntime_providers(Provider.cpu).providers
    session = ort.InferenceSession(str(encoder), providers=list(providers))

    model = load_parakeet_onnx_asr_model(model_path=model_path, precision=precision, providers=list(providers))
    features, features_lens = _load_audio_features(audio_path=audio_path, model=model)

    # Run encoder to get intermediate outputs: pre_encode output + pos_enc
    # We need to add intermediate outputs to the graph
    return features, features_lens, model, session


def run_numpy_encoder_floor(
    *,
    weight_dir: Path,
    audio_path: Path,
    model_path: Path,
    precision: Precision,
    iterations: int,
    warmup_iterations: int,
) -> dict[str, Any]:
    """Run the standalone numpy encoder and compare with ORT CPU encoder."""
    import shutil
    import tempfile

    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    from parakeet_run.encoder_floor import ConformerEncoder, write_weight_mapping

    # Ensure weight mapping exists
    map_path = weight_dir / "encoder-layer-weight-mapping.json"
    if not map_path.exists():
        write_weight_mapping(weight_dir, model_path=_encoder_model_path(model_path))

    encoder = ConformerEncoder.from_weight_dir(weight_dir)

    # Build CPU reference model and extract features + intermediates
    from parakeet_run.vulkan_rewrite_reference import prepare_cpu_reference_model_dir

    tmp_dir = tempfile.mkdtemp(prefix="enc-floor-")
    try:
        cpu_ref = Path(tmp_dir) / "cpu-ref"
        prepare_cpu_reference_model_dir(model_path, cpu_ref)

        # Load features through onnx_asr model (CPU ref, no custom ops)
        providers = resolve_onnxruntime_providers(Provider.cpu).providers
        asr_model = load_parakeet_onnx_asr_model(model_path=cpu_ref, precision=precision, providers=list(providers))
        features, features_lens = _load_audio_features(audio_path=audio_path, model=asr_model)
        audio_duration = load_wav_info(audio_path).duration_seconds

        # Build augmented model in a separate dir (so external data is found)
        aug_dir = Path(tmp_dir) / "aug"
        aug_dir.mkdir()
        for f in cpu_ref.iterdir():
            if f.is_file():
                shutil.copy2(f, aug_dir / f.name)

        ref_onnx = onnx.load(str(aug_dir / "encoder-model.onnx"), load_external_data=False)
        ref_onnx.graph.output.append(
            helper.make_tensor_value_info("/pre_encode/out/Add_output_0", TensorProto.FLOAT, None)
        )
        ref_onnx.graph.output.append(helper.make_tensor_value_info("/pos_enc/Slice_output_0", TensorProto.FLOAT, None))
        onnx.save(ref_onnx, str(aug_dir / "encoder-model.onnx"))

        session = ort.InferenceSession(str(aug_dir / "encoder-model.onnx"), providers=["CPUExecutionProvider"])
        result = session.run(None, {"audio_signal": features, "length": features_lens})
        ort_outputs = result[0]  # [B, C, T_enc]
        pre_encode_out = result[2]  # post-subsampling [B, T_sub, 1024]
        pos_enc = result[3]  # [1, T_pos, 1024]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Warmup + timed numpy runs
    for _ in range(warmup_iterations):
        encoder.forward(pre_encode_out, features_lens, pos_enc)

    timings: list[float] = []
    numpy_output = None
    for _ in range(iterations):
        start = time.perf_counter()
        numpy_output, _ = encoder.forward(pre_encode_out, features_lens, pos_enc)
        timings.append(time.perf_counter() - start)

    ort_output_cl = ort_outputs.transpose(0, 2, 1)
    max_abs_error = float(np.abs(numpy_output - ort_output_cl).max())

    median_sec = float(np.median(timings))
    avg_sec = float(np.mean(timings))

    return {
        "numpy_ort_max_abs_error": max_abs_error,
        "numpy_ort_transcript_exact_match": None,
        "numpy_median_wall_clock_seconds": median_sec,
        "numpy_avg_wall_clock_seconds": avg_sec,
        "numpy_median_real_time_factor": median_sec / audio_duration if audio_duration > 0 else float("inf"),
        "numpy_avg_real_time_factor": avg_sec / audio_duration if audio_duration > 0 else float("inf"),
        "ort_encoder_outputs_shape": tuple(int(x) for x in ort_outputs.shape),
        "numpy_encoder_outputs_shape": tuple(int(x) for x in numpy_output.shape),
        "pos_enc_frames": pos_enc.shape[1],
        "pre_encode_frames": pre_encode_out.shape[1],
    }


def run_encoder_floor(
    *, model_path: Path, audio_path: Path, precision: Precision, iterations: int, warmup_iterations: int
) -> EncoderFloorRun:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if warmup_iterations < 0:
        raise ValueError("warmup-iterations must be non-negative")

    # Use CPU reference model to avoid VulkanProjection custom ops
    import tempfile

    from parakeet_run.vulkan_rewrite_reference import prepare_cpu_reference_model_dir

    tmp = tempfile.mkdtemp(prefix="enc-floor-ref-")
    try:
        cpu_ref = Path(tmp) / "model"
        prepare_cpu_reference_model_dir(model_path, cpu_ref)
        providers = resolve_onnxruntime_providers(Provider.cpu).providers
        model = load_parakeet_onnx_asr_model(model_path=cpu_ref, precision=precision, providers=list(providers))
    except Exception:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
        raise

    features, features_lens = _load_audio_features(audio_path=audio_path, model=model)
    audio_duration = load_wav_info(audio_path).duration_seconds
    asr = model.asr

    # Warmup run(s) include feature-to-encoder handoff and any lazy init on first call.
    for _ in range(warmup_iterations):
        outputs, _ = asr._encoder.run(
            ["outputs", "encoded_lengths"], {"audio_signal": features, "length": features_lens}
        )
        # keep references to avoid static-analysis dead-code concerns
        assert outputs is not None

    timings: list[float] = []
    raw_outputs = None
    encoded_lengths = None
    transcript: str | None = None
    for _ in range(iterations):
        start = time.perf_counter()
        raw_outputs, encoded_lengths = asr._encoder.run(
            ["outputs", "encoded_lengths"], {"audio_signal": features, "length": features_lens}
        )
        timings.append(time.perf_counter() - start)

    avg_seconds = sum(timings) / len(timings)
    median_seconds = float(statistics.median(timings))
    # Keep a transcript as context for traceability, but avoid invoking the decoder path here.
    # The encoder floor metric is intentionally isolated to just encoder inference.
    transcript = ""
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    return EncoderFloorRun(
        audio_path=str(audio_path),
        model_path=str(model_path),
        provider=Provider.cpu.value,
        precision=precision.value,
        warmup_iterations=warmup_iterations,
        iterations=iterations,
        per_iteration_wall_clock_seconds=tuple(float(v) for v in timings),
        avg_wall_clock_seconds=avg_seconds,
        median_wall_clock_seconds=median_seconds,
        audio_duration_seconds=audio_duration,
        median_real_time_factor=median_seconds / audio_duration if audio_duration > 0 else float("inf"),
        avg_real_time_factor=avg_seconds / audio_duration if audio_duration > 0 else float("inf"),
        transcript=transcript,
        encoder_outputs_shape=tuple(int(x) for x in raw_outputs.shape),
        encoder_lengths_shape=tuple(int(x) for x in encoded_lengths.shape),
        encoder_outputs_dtype=str(raw_outputs.dtype),
        encoder_lengths_dtype=str(encoded_lengths.dtype),
    )


def run_encoder_floor_comparison(
    *,
    floor_run: EncoderFloorRun,
    audio_path: Path,
    model_path: Path,
    precision: Precision,
    iterations: int,
    warmup_iterations: int,
) -> EncoderFloorComparison:
    # Full CPU ASR uses the raw model (with decoder/joiner).
    # The encoder floor already used the CPU reference model internally.
    full_run = run_provider_recognize_eval(
        input_path=audio_path,
        model_path=model_path,
        precision=precision,
        provider=Provider.cpu,
        iterations=iterations,
        warmup_iterations=warmup_iterations,
        audio_duration_seconds=load_wav_info(audio_path).duration_seconds,
    )

    overhead = full_run.steady_state_median_wall_clock_seconds - floor_run.median_wall_clock_seconds
    share = (
        floor_run.median_wall_clock_seconds / full_run.steady_state_median_wall_clock_seconds
        if full_run.steady_state_median_wall_clock_seconds > 0
        else float("inf")
    )
    speedup = (
        full_run.steady_state_median_wall_clock_seconds / floor_run.median_wall_clock_seconds
        if floor_run.median_wall_clock_seconds > 0
        else float("inf")
    )
    return EncoderFloorComparison(
        model_path=str(model_path),
        audio_path=str(audio_path),
        short_description=(
            f"Encoder floor run on {audio_path.name}: {floor_run.iterations} iterations"
            f" with {floor_run.warmup_iterations} warmups"
        ),
        encoder_floor_median_wall_clock_seconds=floor_run.median_wall_clock_seconds,
        encoder_floor_avg_wall_clock_seconds=floor_run.avg_wall_clock_seconds,
        encoder_floor_median_real_time_factor=floor_run.median_real_time_factor,
        cpu_full_median_wall_clock_seconds=full_run.steady_state_median_wall_clock_seconds,
        cpu_full_avg_wall_clock_seconds=full_run.steady_state_avg_wall_clock_seconds,
        cpu_full_median_real_time_factor=full_run.steady_state_median_real_time_factor,
        overhead_wall_clock_seconds=overhead,
        encoder_share_of_full_cpu_wall_clock=share,
        encoder_vs_full_median_speedup=speedup,
    )


def extract_encoder_initializers(*, model_dir: Path, output_dir: Path) -> dict[str, Any]:
    try:
        import onnx
        from onnx import numpy_helper
    except ImportError as exc:
        raise SystemExit("onnx is required for weight extraction") from exc

    import shutil
    import tempfile

    import numpy as np

    encoder_model = _encoder_model_path(model_dir)
    external_data_path = encoder_model.with_suffix(".onnx.data")
    base_dir = encoder_model.parent
    if external_data_path.exists():
        # Work around security hardlink detection in some onnx builds by loading from a
        # temporary regular copy instead of the original hardlinked .onnx.data file.
        with tempfile.TemporaryDirectory(dir=str(base_dir)) as temp_dir:
            safe_model = Path(temp_dir) / "encoder-model.onnx"
            safe_data = Path(temp_dir) / "encoder-model.onnx.data"
            shutil.copy2(encoder_model, safe_model)
            shutil.copy2(external_data_path, safe_data)
            model = onnx.load(str(safe_model), load_external_data=True)
            base_dir = safe_model.parent
    else:
        model = onnx.load(str(encoder_model), load_external_data=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    initializers_dir = output_dir / "encoder-initializers"
    initializers_dir.mkdir(parents=True, exist_ok=True)

    metadata_entries: list[dict[str, Any]] = []
    byte_count = 0
    for initializer in sorted(model.graph.initializer, key=lambda init: init.name):
        array = numpy_helper.to_array(initializer, base_dir=base_dir)
        byte_count += array.nbytes
        output_path = initializers_dir / f"{initializer.name}.npy"
        np.save(output_path, array)
        metadata_entries.append(
            {
                "name": initializer.name,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "bytes": int(array.nbytes),
                "path": str(output_path.relative_to(output_dir)),
            }
        )

    manifest_path = output_dir / "encoder-initializers-metadata.json"
    metadata = {
        "model_path": str(encoder_model),
        "initializer_count": len(metadata_entries),
        "total_bytes": int(byte_count),
        "total_mb": float(byte_count / (1024 * 1024)),
        "initializers": metadata_entries,
        "initializers_dir": "encoder-initializers",
    }
    manifest_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def _format_markdown(report: dict[str, Any]) -> str:
    floor = report.get("encoder_run", {})
    compare = report.get("comparison", {})
    weights = report.get("weight_extraction", {})
    lines = [
        "# Encoder floor benchmark",
        "",
        f"model: `{report.get('model_path', '')}`",
        f"audio: `{report.get('audio_path', '')}`",
        f"precision: `{report.get('precision', '')}`",
        "",
        "## Run details",
        f"- iterations: {floor.get('iterations', 0)}",
        f"- warmup iterations: {floor.get('warmup_iterations', 0)}",
        f"- encoder median wall-clock: {compare.get('encoder_floor_median_wall_clock_seconds', float('nan')):.6f}s",
        f"- encoder median RTF: {compare.get('encoder_floor_median_real_time_factor', float('nan')):.6f}",
        f"- full CPU median wall-clock: {compare.get('cpu_full_median_wall_clock_seconds', float('nan')):.6f}s",
        f"- full CPU median RTF: {compare.get('cpu_full_median_real_time_factor', float('nan')):.6f}",
        f"- overhead (full - encoder): {compare.get('overhead_wall_clock_seconds', float('nan')):.6f}s",
        f"- encoder/full CPU median share: {compare.get('encoder_share_of_full_cpu_wall_clock', float('nan')):.3f}",
        f"- encoder speedup vs full median: {compare.get('encoder_vs_full_median_speedup', float('nan')):.3f}x",
        "",
    ]
    if weights:
        lines.extend(
            [
                "## Weight extraction",
                f"- extracted initializer count: {weights.get('initializer_count', 0)}",
                f"- estimated bytes: {weights.get('total_bytes', 0):,}",
                f"- initializers: `{weights.get('initializers_dir', 'encoder-initializers')}`",
                f"- metadata: `{weights.get('metadata_path', '')}`",
            ]
        )
    numpy_enc = report.get("numpy_encoder", {})
    if numpy_enc and "error" not in numpy_enc:
        lines.extend(
            [
                "",
                "## Numpy encoder floor",
                f"- max abs error vs ORT: {numpy_enc.get('numpy_ort_max_abs_error', float('nan')):.2e}",
                f"- numpy median wall-clock: {numpy_enc.get('numpy_median_wall_clock_seconds', float('nan')):.6f}s",
                f"- numpy median RTF: {numpy_enc.get('numpy_median_real_time_factor', float('nan')):.6f}",
                f"- pos_enc frames: {numpy_enc.get('pos_enc_frames', 0)}",
                f"- pre_encode frames: {numpy_enc.get('pre_encode_frames', 0)}",
            ]
        )
    elif numpy_enc and "error" in numpy_enc:
        lines.extend(["", "## Numpy encoder floor", f"- error: {numpy_enc['error']}"])
    return "\n".join(lines) + "\n"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path, help="Parakeet model directory containing encoder-model.onnx")
    parser.add_argument("audio_path", type=Path, nargs="?", default=DEFAULT_AUDIO_PATH, help="audio fixture path")
    parser.add_argument("--precision", choices=[Precision.fp32.value], default=Precision.fp32.value)
    parser.add_argument("--iterations", type=int, default=1, help="timed encoder+transcript runs")
    parser.add_argument("--warmup-iterations", type=int, default=1, help="untimed warmup encoder runs")
    parser.add_argument("--json", action="store_true", help="print JSON report to stdout")
    parser.add_argument("--json-out", type=Path, help="write machine-readable JSON report")
    parser.add_argument("--markdown-out", type=Path, help="write markdown report")
    parser.add_argument(
        "--extract-weights", action="store_true", help="extract encoder initializers to per-tensor .npy files"
    )
    parser.add_argument(
        "--weights-dir", type=Path, default=TMP_DIR_DEFAULT, help="output directory for weight artifacts"
    )
    parser.add_argument(
        "--weights-subdir", type=Path, default=Path("encoder-weight-baseline"), help="subdir under --weights-dir"
    )
    parser.add_argument("--numpy", action="store_true", help="also run standalone numpy encoder and compare with ORT")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:]) if argv is None else argv
    args = _parse_args(argv)
    precision = Precision(args.precision)
    model_dir = _resolve_model_dir(args.model_path)
    env = collect_environment_metadata()
    report: dict[str, Any] = {
        "model_path": str(model_dir),
        "audio_path": str(args.audio_path),
        "precision": precision.value,
        "environment": env,
    }

    try:
        floor_run = run_encoder_floor(
            model_path=model_dir,
            audio_path=args.audio_path,
            precision=precision,
            iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
        )
    except Exception as exc:  # pragma: no cover - exercised by integration/manual commands
        print(f"failed to run encoder floor benchmark: {exc}", file=sys.stderr)
        return 2

    try:
        comparison = run_encoder_floor_comparison(
            floor_run=floor_run,
            audio_path=args.audio_path,
            model_path=model_dir,
            precision=precision,
            iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
        )
        report["comparison"] = asdict(comparison)
    except Exception as exc:
        print(f"Full CPU ASR comparison skipped: {exc}", file=sys.stderr)
        report["comparison"] = {"error": str(exc), "skipped": True}

    report["encoder_run"] = asdict(floor_run)

    if args.numpy:
        weight_dir = args.weights_dir / args.weights_subdir
        if not (weight_dir / "encoder-initializers-metadata.json").exists():
            print("Extracting weights first (required for --numpy)...", file=sys.stderr)
            extract_encoder_initializers(model_dir=model_dir, output_dir=weight_dir)
        try:
            numpy_result = run_numpy_encoder_floor(
                weight_dir=weight_dir,
                audio_path=args.audio_path,
                model_path=model_dir,
                precision=precision,
                iterations=args.iterations,
                warmup_iterations=args.warmup_iterations,
            )
            report["numpy_encoder"] = numpy_result
            parity_met = numpy_result["numpy_ort_max_abs_error"] < 1e-3
            print(
                f"\nNumpy encoder vs ORT: max_abs_error={numpy_result['numpy_ort_max_abs_error']:.2e}"
                f" {'✓' if parity_met else '✗'}",
                file=sys.stderr,
            )
        except Exception as exc:
            print(f"numpy encoder run failed: {exc}", file=sys.stderr)
            report["numpy_encoder"] = {"error": str(exc)}

    if args.extract_weights:
        output_dir = args.weights_dir / args.weights_subdir
        metadata = extract_encoder_initializers(model_dir=model_dir, output_dir=output_dir)
        metadata_path = output_dir / "encoder-initializers-metadata.json"
        metadata["metadata_path"] = str(metadata_path)
        report["weight_extraction"] = metadata

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    markdown = _format_markdown(report)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
