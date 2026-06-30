#!/usr/bin/env python3
"""Benchmark decoder/joiner-only cost with a precomputed encoder floor."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from onnx_asr.utils import read_wav_files

from parakeet_run.audio import load_wav_info
from parakeet_run.benchmark import _load_onnx_asr_model, collect_environment_metadata
from parakeet_run.config import Precision, Provider
from parakeet_run.providers import available_onnxruntime_providers
from parakeet_run.vulkan_eval import run_provider_recognize_eval

DEFAULT_AUDIO_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"


@dataclass(frozen=True)
class DecoderJoinerFloorRun:
    """One decoder/joiner-only benchmarked run."""

    audio_path: str
    model_path: str
    provider: str
    requested_provider: str
    precision: str
    warmup_iterations: int
    steady_state_iterations: int
    precompute_wall_clock_seconds: float
    per_iteration_wall_clock_seconds: tuple[float, ...]
    avg_wall_clock_seconds: float
    median_wall_clock_seconds: float
    avg_real_time_factor: float
    median_real_time_factor: float
    transcript: str
    transcript_chars: int
    decoded_token_count: int
    encoder_outputs_shape: tuple[int, ...]
    encoder_lengths_shape: tuple[int, ...]
    features_shape: tuple[int, ...]
    fallback_used: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class DecoderJoinerComparison:
    """Decoder/joiner cost versus full ASR end-to-end timing."""

    model_path: str
    audio_path: str
    short_description: str
    decoder_floor_median_wall_clock_seconds: float
    decoder_floor_avg_wall_clock_seconds: float
    decoder_floor_median_real_time_factor: float
    full_run_median_wall_clock_seconds: float
    full_run_avg_wall_clock_seconds: float
    full_run_median_real_time_factor: float
    decoder_share_of_full_median_wall_clock: float
    full_run_overhead_vs_decoder_floor_wall_clock: float
    decoder_floor_vs_full_median_speedup: float
    full_provider: str
    full_requested_provider: str


@dataclass(frozen=True)
class DecoderJoinerBenchmark:
    """Machine-readable decoder/joiner benchmark report."""

    model_path: str
    audio_path: str
    precision: str
    floor_run: dict[str, Any]
    full_run: dict[str, Any]
    comparison: dict[str, Any]
    environment: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _provider_choices() -> tuple[str, ...]:
    return (Provider.cpu.value, Provider.vulkan.value)


def _resolve_model_dir(path: Path) -> Path:
    if path.is_dir():
        return path
    if path.name in {
        "encoder-model.onnx",
        "decoder_joint-model.onnx",
        "decoder-joint-model.onnx",
        "decoder_joint.onnx",
    }:
        return path.parent
    raise SystemExit(f"model path must be a model directory or encoder/decoder model file: {path}")


def _load_audio_features(*, audio_path: Path, model) -> tuple[np.ndarray, np.ndarray]:
    if not audio_path.is_file():
        raise SystemExit(f"audio fixture does not exist: {audio_path}")

    waveforms, waveforms_lens, sample_rate = read_wav_files(str(audio_path))
    waveforms, waveforms_lens = model.resampler(waveforms, waveforms_lens, sample_rate)
    return model.asr._preprocessor(waveforms, waveforms_lens)


def _decode_once(*, asr, encoder_outputs: np.ndarray, encoder_lengths: np.ndarray) -> tuple[str, int]:
    decoded = next(asr._decoding(encoder_outputs, encoder_lengths), None)
    if decoded is None:
        return "", 0
    token_ids, token_timestamps, _ = decoded
    transcript = asr._decode_tokens(
        token_ids,
        token_timestamps,
        None,
    ).text
    return transcript, len(token_ids)


def run_decoder_joiner_floor(
    *,
    model_path: Path,
    audio_path: Path,
    precision: Precision,
    provider: Provider,
    iterations: int,
    warmup_iterations: int,
) -> DecoderJoinerFloorRun:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if warmup_iterations < 0:
        raise ValueError("warmup-iterations must be non-negative")

    model, provider_selection = _load_onnx_asr_model(model_path=model_path, precision=precision, provider=provider)
    asr = model.asr
    features, features_lens = _load_audio_features(audio_path=audio_path, model=model)
    audio_duration = load_wav_info(audio_path).duration_seconds

    precompute_started = time.perf_counter()
    encoder_outputs, encoder_lengths = asr._encoder.run(
        ["outputs", "encoded_lengths"],
        {"audio_signal": features, "length": features_lens},
    )
    encoder_outputs_t = encoder_outputs.transpose(0, 2, 1)
    precompute_wall_clock_seconds = time.perf_counter() - precompute_started

    for _ in range(warmup_iterations):
        _decode_once(asr=asr, encoder_outputs=encoder_outputs_t, encoder_lengths=encoder_lengths)

    timings: list[float] = []
    transcript = ""
    decoded_token_count = 0
    for _ in range(iterations):
        started = time.perf_counter()
        transcript, decoded_token_count = _decode_once(
            asr=asr,
            encoder_outputs=encoder_outputs_t,
            encoder_lengths=encoder_lengths,
        )
        timings.append(time.perf_counter() - started)

    avg_seconds = sum(timings) / len(timings)
    median_seconds = float(statistics.median(timings))
    return DecoderJoinerFloorRun(
        audio_path=str(audio_path),
        model_path=str(model_path),
        provider=provider_selection.primary,
        requested_provider=provider.value,
        precision=precision.value,
        warmup_iterations=warmup_iterations,
        steady_state_iterations=iterations,
        precompute_wall_clock_seconds=precompute_wall_clock_seconds,
        per_iteration_wall_clock_seconds=tuple(float(v) for v in timings),
        avg_wall_clock_seconds=avg_seconds,
        median_wall_clock_seconds=median_seconds,
        avg_real_time_factor=avg_seconds / audio_duration if audio_duration > 0 else float("inf"),
        median_real_time_factor=median_seconds / audio_duration if audio_duration > 0 else float("inf"),
        transcript=transcript,
        transcript_chars=len(transcript),
        decoded_token_count=decoded_token_count,
        encoder_outputs_shape=tuple(int(v) for v in encoder_outputs.shape),
        encoder_lengths_shape=tuple(int(v) for v in encoder_lengths.shape),
        features_shape=tuple(int(v) for v in features.shape),
        fallback_used=provider_selection.fallback_used,
        fallback_reason=provider_selection.fallback_reason,
    )


def build_comparison(
    *,
    floor_run: DecoderJoinerFloorRun,
    full_run,
) -> DecoderJoinerComparison:
    decoder_share = (
        floor_run.median_wall_clock_seconds / full_run.steady_state_median_wall_clock_seconds
        if full_run.steady_state_median_wall_clock_seconds > 0
        else float("inf")
    )
    overhead = full_run.steady_state_median_wall_clock_seconds - floor_run.median_wall_clock_seconds
    speedup = (
        full_run.steady_state_median_wall_clock_seconds / floor_run.median_wall_clock_seconds
        if floor_run.median_wall_clock_seconds > 0
        else float("inf")
    )

    return DecoderJoinerComparison(
        model_path=floor_run.model_path,
        audio_path=floor_run.audio_path,
        short_description=(
            f"Decoder/joiner floor run on {Path(floor_run.audio_path).name}: "
            f"{floor_run.steady_state_iterations} iterations with {floor_run.warmup_iterations} warmups"
        ),
        decoder_floor_median_wall_clock_seconds=floor_run.median_wall_clock_seconds,
        decoder_floor_avg_wall_clock_seconds=floor_run.avg_wall_clock_seconds,
        decoder_floor_median_real_time_factor=floor_run.median_real_time_factor,
        full_run_median_wall_clock_seconds=full_run.steady_state_median_wall_clock_seconds,
        full_run_avg_wall_clock_seconds=full_run.steady_state_avg_wall_clock_seconds,
        full_run_median_real_time_factor=full_run.steady_state_median_real_time_factor,
        decoder_share_of_full_median_wall_clock=decoder_share,
        full_run_overhead_vs_decoder_floor_wall_clock=overhead,
        decoder_floor_vs_full_median_speedup=speedup,
        full_provider=full_run.provider,
        full_requested_provider=full_run.requested_provider,
    )


def _format_markdown(report: DecoderJoinerBenchmark) -> str:
    floor = report.floor_run
    compare = report.comparison
    lines = [
        "# Decoder/joiner floor benchmark",
        "",
        f"model: `{report.model_path}`",
        f"audio: `{report.audio_path}`",
        f"precision: `{report.precision}`",
        f"requested provider: `{floor['requested_provider']}`",
        f"provider used: `{floor['provider']}`",
        f"available providers: `{', '.join(report.environment.get('onnxruntime_available_providers', []))}`",
        "",
        "## Decoder/joiner run",
        f"- iterations: {floor['steady_state_iterations']}",
        f"- warmup iterations: {floor['warmup_iterations']}",
        f"- precompute wall-clock: {floor['precompute_wall_clock_seconds']:.6f}s",
        f"- median wall-clock: {floor['median_wall_clock_seconds']:.6f}s",
        f"- median RTF: {floor['median_real_time_factor']:.6f}",
        f"- transcript: {floor['transcript']}",
        f"- decoded token count: {floor['decoded_token_count']}",
        "",
        "## Full ASR baseline",
        f"- requested provider: {report.full_run['requested_provider']}",
        f"- provider: {report.full_run['provider']}",
        f"- median wall-clock: {report.full_run['steady_state_median_wall_clock_seconds']:.6f}s",
        f"- median RTF: {report.full_run['steady_state_median_real_time_factor']:.6f}",
        f"- model-load seconds: {report.full_run['model_load_wall_clock_seconds']:.6f}s",
        f"- transcript: {report.full_run['transcript']}",
        "",
        "## Comparison",
        f"- full run median RTF: {compare['full_run_median_real_time_factor']:.6f}",
        f"- decoder-floor median wall-clock: {compare['decoder_floor_median_wall_clock_seconds']:.6f}s",
        f"- decoder-floor share of full median: {compare['decoder_share_of_full_median_wall_clock']:.3f}",
        f"- full-run median vs floor speedup: {compare['decoder_floor_vs_full_median_speedup']:.3f}x",
        f"- full-run overhead vs decoder floor: {compare['full_run_overhead_vs_decoder_floor_wall_clock']:.6f}s",
    ]
    return "\n".join(lines) + "\n"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", type=Path, help="Parakeet model directory")
    parser.add_argument("audio_path", type=Path, nargs="?", default=DEFAULT_AUDIO_PATH, help="audio fixture path")
    parser.add_argument("--precision", choices=[Precision.fp32.value], default=Precision.fp32.value)
    parser.add_argument("--provider", choices=_provider_choices(), default=Provider.cpu.value)
    parser.add_argument(
        "--full-provider",
        dest="full_provider",
        choices=_provider_choices(),
        default=Provider.cpu.value,
        help="provider to use for the full ASR baseline run",
    )
    parser.add_argument("--iterations", type=int, default=3, help="timed decoder/joiner runs")
    parser.add_argument("--warmup-iterations", type=int, default=1, help="warmup decoder/joiner runs")
    parser.add_argument("--json", action="store_true", help="print JSON report to stdout")
    parser.add_argument("--json-out", type=Path, help="write machine-readable JSON")
    parser.add_argument("--markdown-out", type=Path, help="write markdown report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(sys.argv[1:]) if argv is None else argv)
    if not args.audio_path.is_file():
        print(f"audio fixture does not exist: {args.audio_path}", file=sys.stderr)
        return 2

    model_dir = _resolve_model_dir(args.model_path)
    requested_provider = Provider(args.provider)
    full_provider = Provider(args.full_provider)

    try:
        floor_run = run_decoder_joiner_floor(
            model_path=model_dir,
            audio_path=args.audio_path,
            precision=Precision(args.precision),
            provider=requested_provider,
            iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
        )

        full_run = run_provider_recognize_eval(
            input_path=args.audio_path,
            model_path=model_dir,
            precision=Precision(args.precision),
            provider=full_provider,
            iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
            audio_duration_seconds=load_wav_info(args.audio_path).duration_seconds,
            optimize_decoding=True,
        )
        comparison = build_comparison(floor_run=floor_run, full_run=full_run)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"failed to run decoder/joiner benchmark: {exc}", file=sys.stderr)
        return 2

    env = collect_environment_metadata(available_providers=available_onnxruntime_providers())
    report = DecoderJoinerBenchmark(
        model_path=str(model_dir),
        audio_path=str(args.audio_path),
        precision=Precision(args.precision).value,
        floor_run=asdict(floor_run),
        full_run=asdict(full_run),
        comparison=asdict(comparison),
        environment=env,
    )

    payload = report.to_dict() | {
        "requested_provider": requested_provider.value,
        "full_provider": full_provider.value,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    markdown = _format_markdown(report)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(markdown)

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
