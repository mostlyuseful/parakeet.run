#!/usr/bin/env python
"""Profile the exact CPU Nemotron cache-aware live path on canonical fixtures.

The tool instruments the real ``NemotronCacheAwareStreamingSession`` rather than
copying its live loop. It reports the feasibility/profile-gate numbers needed
before trying OpenVINO, thread/session tuning, oneDNN, or quantization.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from parakeet_run.audio import load_wav_info
from parakeet_run.benchmark import collect_environment_metadata
from parakeet_run.config import Precision, Provider
from parakeet_run.nemotron_onnx_backend import (
    NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV,
    NEMOTRON_TORCH_NUM_THREADS_ENV,
)
from parakeet_run.streaming import NemotronCacheAwareStreamingSession
from parakeet_run.text_metrics import character_error_rate, normalize_transcript, word_error_rate

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_PATHS = (
    REPO_ROOT / "tests" / "fixtures" / "librispeech_dummy_1272-128104-0000.wav",
    REPO_ROOT / "tests" / "fixtures" / "librispeech_dummy_1272-128104-0004.wav",
)
PRACTICAL_TARGET_RTF = 0.25
ASPIRATIONAL_TARGET_RTF = 0.01


class OrtExecutionMode(str, Enum):
    sequential = "sequential"
    parallel = "parallel"


class OrtGraphOptimizationLevel(str, Enum):
    disable = "disable"
    basic = "basic"
    extended = "extended"
    all = "all"


@dataclass(frozen=True)
class ThreadTuningConfig:
    torch_num_threads: int | None = None
    torch_num_interop_threads: int | None = None
    ort_intra_op_num_threads: int | None = None
    ort_inter_op_num_threads: int | None = None
    ort_execution_mode: OrtExecutionMode | None = None
    ort_graph_optimization_level: OrtGraphOptimizationLevel | None = None
    ort_mem_pattern_enabled: bool | None = None
    ort_cpu_mem_arena_enabled: bool | None = None


@dataclass
class TimingAccumulator:
    seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def record_call(self, bucket: str, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            self.seconds[bucket] += time.perf_counter() - started
            self.counts[bucket] += 1


class _TimedRunSession:
    def __init__(self, session: Any, timings: TimingAccumulator, bucket: str) -> None:
        self._session = session
        self._timings = timings
        self._bucket = bucket

    def run(self, *args: Any, **kwargs: Any) -> Any:
        return self._timings.record_call(self._bucket, self._session.run, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


@dataclass(frozen=True)
class ProfileRun:
    input: str
    iteration: int
    provider: str
    audio_duration_seconds: float
    model_load_seconds: float
    processing_wall_seconds: float
    real_time_factor: float
    speedup_needed_for_rtf_0_25: float
    speedup_needed_for_rtf_0_01: float
    transcript: str
    transcript_chars: int
    normalized_reference_match: bool | None
    wer: float | None
    cer: float | None
    chunks: int
    frames: int
    emitted_tokens: int
    timing_seconds: dict[str, float]
    timing_counts: dict[str, int]
    timing_summary_seconds: dict[str, float]
    thread_config: ThreadTuningConfig
    rss_after_model_load_mb: float | None = None
    rss_after_processing_mb: float | None = None
    max_rss_mb: float | None = None


@dataclass(frozen=True)
class ProfileSummary:
    input: str
    iterations: int
    audio_duration_seconds: float
    median_processing_wall_seconds: float
    median_real_time_factor: float
    median_speedup_needed_for_rtf_0_25: float
    median_speedup_needed_for_rtf_0_01: float
    normalized_reference_match_all: bool | None
    median_timing_summary_seconds: dict[str, float]


@dataclass(frozen=True)
class ProfileReport:
    backend: str
    model_path: str
    provider: str
    practical_target_rtf: float
    aspirational_target_rtf: float
    inputs: tuple[str, ...]
    runs: tuple[ProfileRun, ...]
    summaries: tuple[ProfileSummary, ...]
    environment: dict[str, Any]
    thread_config: ThreadTuningConfig
    encoder_provider_names: tuple[str, ...] | None = None
    decoder_provider_names: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _current_rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _max_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def speedup_needed(real_time_factor: float, target_rtf: float) -> float:
    if target_rtf <= 0:
        raise ValueError("target_rtf must be positive")
    return real_time_factor / target_rtf


def _configure_torch_threads(config: ThreadTuningConfig) -> None:
    if config.torch_num_threads is None and config.torch_num_interop_threads is None:
        return
    import torch

    if config.torch_num_threads is not None:
        torch.set_num_threads(config.torch_num_threads)
    if config.torch_num_interop_threads is not None:
        torch.set_num_interop_threads(config.torch_num_interop_threads)


def _make_ort_session_options(config: ThreadTuningConfig) -> Any | None:
    if (
        config.ort_intra_op_num_threads is None
        and config.ort_inter_op_num_threads is None
        and config.ort_execution_mode is None
        and config.ort_graph_optimization_level is None
        and config.ort_mem_pattern_enabled is None
        and config.ort_cpu_mem_arena_enabled is None
    ):
        return None
    import onnxruntime as ort

    options = ort.SessionOptions()
    if config.ort_intra_op_num_threads is not None:
        options.intra_op_num_threads = config.ort_intra_op_num_threads
    if config.ort_inter_op_num_threads is not None:
        options.inter_op_num_threads = config.ort_inter_op_num_threads
    if config.ort_execution_mode is OrtExecutionMode.sequential:
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    elif config.ort_execution_mode is OrtExecutionMode.parallel:
        options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
    if config.ort_graph_optimization_level is not None:
        level = {
            OrtGraphOptimizationLevel.disable: ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            OrtGraphOptimizationLevel.basic: ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            OrtGraphOptimizationLevel.extended: ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            OrtGraphOptimizationLevel.all: ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }[config.ort_graph_optimization_level]
        options.graph_optimization_level = level
    if config.ort_mem_pattern_enabled is not None:
        options.enable_mem_pattern = config.ort_mem_pattern_enabled
    if config.ort_cpu_mem_arena_enabled is not None:
        options.enable_cpu_mem_arena = config.ort_cpu_mem_arena_enabled
    return options


def _read_reference(path: Path) -> str | None:
    reference_path = path.with_suffix(".txt")
    if not reference_path.is_file():
        return None
    return reference_path.read_text(encoding="utf-8").strip()


def _patch_session_for_timing(session: NemotronCacheAwareStreamingSession, timings: TimingAccumulator) -> None:
    feature_buffer = session._feature_buffer
    original_feature_update = feature_buffer.update
    original_get_feature_buffer = feature_buffer.get_feature_buffer

    def timed_feature_update(audio: Any) -> Any:
        return timings.record_call("feature_update", original_feature_update, audio)

    def timed_get_feature_buffer() -> Any:
        return timings.record_call("feature_get_buffer", original_get_feature_buffer)

    feature_buffer.update = timed_feature_update
    feature_buffer.get_feature_buffer = timed_get_feature_buffer

    runtime = session._runtime
    original_run_encoder = runtime._run_encoder

    def timed_run_encoder(*args: Any, **kwargs: Any) -> Any:
        return timings.record_call("encoder_session", original_run_encoder, *args, **kwargs)

    runtime._run_encoder = timed_run_encoder
    runtime._decoder_joint_session = _TimedRunSession(runtime._decoder_joint_session, timings, "decoder_joint_run")

    original_prompt = runtime._apply_prompt_conditioning

    def timed_prompt(encoded: Any) -> Any:
        return timings.record_call("prompt_conditioning", original_prompt, encoded)

    runtime._apply_prompt_conditioning = timed_prompt

    original_decode_impl = runtime._decode_impl

    def timed_decode_impl(*args: Any, **kwargs: Any) -> Any:
        return timings.record_call("decode_impl", original_decode_impl, *args, **kwargs)

    runtime._decode_impl = timed_decode_impl

    original_decode_tokens = runtime._model._decode_tokens

    def timed_decode_tokens(*args: Any, **kwargs: Any) -> Any:
        return timings.record_call("token_rendering", original_decode_tokens, *args, **kwargs)

    runtime._model._decode_tokens = timed_decode_tokens


def _timing_summary(timing_seconds: dict[str, float]) -> dict[str, float]:
    feature_seconds = timing_seconds.get("feature_update", 0.0) + timing_seconds.get("feature_get_buffer", 0.0)
    encoder_seconds = timing_seconds.get("encoder_session", 0.0)
    if encoder_seconds == 0.0:
        encoder_seconds = timing_seconds.get("encoder_step0_run", 0.0) + timing_seconds.get("encoder_steady_run", 0.0)
    decode_impl_seconds = timing_seconds.get("decode_impl", 0.0)
    decoder_joint_seconds = timing_seconds.get("decoder_joint_run", 0.0)
    decode_python_overhead = max(0.0, decode_impl_seconds - decoder_joint_seconds)
    return {
        "feature_buffer_logmel": feature_seconds,
        "encoder_session": encoder_seconds,
        "prompt_conditioning": timing_seconds.get("prompt_conditioning", 0.0),
        "rnnt_decoder_joint_session": decoder_joint_seconds,
        "rnnt_decode_python_overhead": decode_python_overhead,
        "token_rendering": timing_seconds.get("token_rendering", 0.0),
    }


def run_profile_once(
    *,
    model_path: Path,
    audio_path: Path,
    provider: Provider = Provider.cpu,
    iteration: int = 1,
    chunk_bytes: int = 32_768,
    thread_config: ThreadTuningConfig = ThreadTuningConfig(),
    encoder_provider_names: Sequence[str] | None = None,
    decoder_provider_names: Sequence[str] | None = None,
) -> ProfileRun:
    audio_info = load_wav_info(audio_path)
    reference = _read_reference(audio_path)
    audio_bytes = audio_path.read_bytes()
    timings = TimingAccumulator()
    encoder_session_options = _make_ort_session_options(thread_config)
    decoder_session_options = _make_ort_session_options(thread_config)

    load_started = time.perf_counter()
    session = NemotronCacheAwareStreamingSession(
        model_path=model_path,
        precision=Precision.fp32,
        provider=provider,
        encoder_session_options=encoder_session_options,
        decoder_session_options=decoder_session_options,
        encoder_provider_names=encoder_provider_names,
        decoder_provider_names=decoder_provider_names,
    )
    model_load_seconds = time.perf_counter() - load_started
    rss_after_model_load_mb = _current_rss_mb()
    _patch_session_for_timing(session, timings)

    started = time.perf_counter()
    try:
        for offset in range(0, len(audio_bytes), chunk_bytes):
            session.feed(audio_bytes[offset : offset + chunk_bytes])
        completed = session.finalize()
    finally:
        frames = int(session._frame_offset)
        emitted_tokens = len(session._tokens)
        stats = session.stats
        session.close()
    processing_wall_seconds = time.perf_counter() - started
    rss_after_processing_mb = _current_rss_mb()
    rtf = processing_wall_seconds / audio_info.duration_seconds if audio_info.duration_seconds > 0 else float("inf")
    transcript = completed.text
    if reference is None:
        normalized_match = None
        wer = None
        cer = None
    else:
        normalized_match = normalize_transcript(reference) == normalize_transcript(transcript)
        wer = word_error_rate(reference, transcript)
        cer = character_error_rate(reference, transcript)

    timing_seconds = dict(timings.seconds)
    return ProfileRun(
        input=str(audio_path),
        iteration=iteration,
        provider=provider.value,
        audio_duration_seconds=audio_info.duration_seconds,
        model_load_seconds=model_load_seconds,
        processing_wall_seconds=processing_wall_seconds,
        real_time_factor=rtf,
        speedup_needed_for_rtf_0_25=speedup_needed(rtf, PRACTICAL_TARGET_RTF),
        speedup_needed_for_rtf_0_01=speedup_needed(rtf, ASPIRATIONAL_TARGET_RTF),
        transcript=transcript,
        transcript_chars=len(transcript),
        normalized_reference_match=normalized_match,
        wer=wer,
        cer=cer,
        chunks=stats.chunk_count,
        frames=frames,
        emitted_tokens=emitted_tokens,
        timing_seconds=timing_seconds,
        timing_counts=dict(timings.counts),
        timing_summary_seconds=_timing_summary(timing_seconds),
        thread_config=thread_config,
        rss_after_model_load_mb=rss_after_model_load_mb,
        rss_after_processing_mb=rss_after_processing_mb,
        max_rss_mb=_max_rss_mb(),
    )


def summarize_runs(runs: Sequence[ProfileRun]) -> tuple[ProfileSummary, ...]:
    by_input: dict[str, list[ProfileRun]] = defaultdict(list)
    for run in runs:
        by_input[run.input].append(run)

    summaries: list[ProfileSummary] = []
    for input_path, input_runs in sorted(by_input.items()):
        summary_keys = sorted({key for run in input_runs for key in run.timing_summary_seconds})
        median_summary = {
            key: statistics.median(run.timing_summary_seconds.get(key, 0.0) for run in input_runs)
            for key in summary_keys
        }
        matches = [run.normalized_reference_match for run in input_runs]
        if any(match is None for match in matches):
            normalized_match_all = None
        else:
            normalized_match_all = all(bool(match) for match in matches)
        summaries.append(
            ProfileSummary(
                input=input_path,
                iterations=len(input_runs),
                audio_duration_seconds=input_runs[0].audio_duration_seconds,
                median_processing_wall_seconds=statistics.median(run.processing_wall_seconds for run in input_runs),
                median_real_time_factor=statistics.median(run.real_time_factor for run in input_runs),
                median_speedup_needed_for_rtf_0_25=statistics.median(
                    run.speedup_needed_for_rtf_0_25 for run in input_runs
                ),
                median_speedup_needed_for_rtf_0_01=statistics.median(
                    run.speedup_needed_for_rtf_0_01 for run in input_runs
                ),
                normalized_reference_match_all=normalized_match_all,
                median_timing_summary_seconds=median_summary,
            )
        )
    return tuple(summaries)


def run_profile_report(
    *,
    model_path: Path,
    audio_paths: Sequence[Path],
    iterations: int = 1,
    provider: Provider = Provider.cpu,
    chunk_bytes: int = 32_768,
    thread_config: ThreadTuningConfig = ThreadTuningConfig(),
    encoder_provider_names: Sequence[str] | None = None,
    decoder_provider_names: Sequence[str] | None = None,
) -> ProfileReport:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    _configure_torch_threads(thread_config)
    runs: list[ProfileRun] = []
    for audio_path in audio_paths:
        for iteration in range(1, iterations + 1):
            runs.append(
                run_profile_once(
                    model_path=model_path,
                    audio_path=audio_path,
                    provider=provider,
                    iteration=iteration,
                    chunk_bytes=chunk_bytes,
                    thread_config=thread_config,
                    encoder_provider_names=encoder_provider_names,
                    decoder_provider_names=decoder_provider_names,
                )
            )
    environment = collect_environment_metadata()
    environment["nemotron_torch_num_threads_env"] = os.environ.get(NEMOTRON_TORCH_NUM_THREADS_ENV)
    environment["nemotron_torch_num_interop_threads_env"] = os.environ.get(NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV)
    return ProfileReport(
        backend="nemotron-live-cpu-profile",
        model_path=str(model_path),
        provider=provider.value,
        practical_target_rtf=PRACTICAL_TARGET_RTF,
        aspirational_target_rtf=ASPIRATIONAL_TARGET_RTF,
        inputs=tuple(str(path) for path in audio_paths),
        runs=tuple(runs),
        summaries=summarize_runs(runs),
        environment=environment,
        thread_config=thread_config,
        encoder_provider_names=tuple(encoder_provider_names) if encoder_provider_names is not None else None,
        decoder_provider_names=tuple(decoder_provider_names) if decoder_provider_names is not None else None,
    )


def format_markdown_report(report: ProfileReport) -> str:
    lines = [
        "# Nemotron live CPU feasibility/profile report",
        "",
        f"Model path: `{report.model_path}`",
        f"Provider: `{report.provider}`",
        f"Practical target RTF: `{report.practical_target_rtf:.3f}`",
        f"Aspirational target RTF: `{report.aspirational_target_rtf:.3f}`",
        "",
        "## Thread/session configuration",
        "",
    ]
    lines.append(f"- encoder_provider_names: `{report.encoder_provider_names}`")
    lines.append(f"- decoder_provider_names: `{report.decoder_provider_names}`")
    for key, value in asdict(report.thread_config).items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Environment",
            "",
        ]
    )
    for key in (
        "power_source",
        "cpu_scaling_governor",
        "platform_profile",
        "onnxruntime_version",
        "nemotron_torch_num_threads_env",
        "nemotron_torch_num_interop_threads_env",
    ):
        lines.append(f"- {key}: `{report.environment.get(key)}`")
    lines.extend(["", "## Summary", ""])
    for summary in report.summaries:
        lines.extend(
            [
                f"### `{summary.input}`",
                "",
                f"- audio duration: `{summary.audio_duration_seconds:.3f}s`",
                f"- iterations: `{summary.iterations}`",
                f"- median wall time: `{summary.median_processing_wall_seconds:.4f}s`",
                f"- median RTF: `{summary.median_real_time_factor:.4f}`",
                f"- speedup needed for RTF ≤ 0.25: `{summary.median_speedup_needed_for_rtf_0_25:.2f}x`",
                f"- speedup needed for RTF ≤ 0.01: `{summary.median_speedup_needed_for_rtf_0_01:.2f}x`",
                f"- normalized fixture transcript match: `{summary.normalized_reference_match_all}`",
                "",
                "Timing bucket medians:",
                "",
            ]
        )
        for bucket, seconds in summary.median_timing_summary_seconds.items():
            share = (
                seconds / summary.median_processing_wall_seconds if summary.median_processing_wall_seconds > 0 else 0.0
            )
            lines.append(f"- {bucket}: `{seconds:.4f}s` ({share:.1%})")
        lines.append("")
    lines.extend(["## Per-run details", ""])
    for run in report.runs:
        lines.extend(
            [
                f"- `{run.input}` iteration {run.iteration}: wall `{run.processing_wall_seconds:.4f}s`, "
                f"RTF `{run.real_time_factor:.4f}`, chunks `{run.chunks}`, frames `{run.frames}`, "
                f"tokens `{run.emitted_tokens}`, WER `{run.wer}`, "
                f"RSS load `{run.rss_after_model_load_mb}`, RSS after `{run.rss_after_processing_mb}`, "
                f"max RSS `{run.max_rss_mb}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("audio_paths", nargs="*", type=Path, default=list(DEFAULT_AUDIO_PATHS))
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--chunk-bytes", type=int, default=32_768)
    parser.add_argument("--torch-num-threads", type=int)
    parser.add_argument("--torch-num-interop-threads", type=int)
    parser.add_argument("--ort-intra-op-num-threads", type=int)
    parser.add_argument("--ort-inter-op-num-threads", type=int)
    parser.add_argument("--ort-execution-mode", choices=[mode.value for mode in OrtExecutionMode])
    parser.add_argument(
        "--encoder-provider-name",
        action="append",
        dest="encoder_provider_names",
        help=(
            "raw ONNX Runtime encoder provider name; may be repeated, "
            "e.g. OpenVINOExecutionProvider then CPUExecutionProvider"
        ),
    )
    parser.add_argument(
        "--decoder-provider-name",
        action="append",
        dest="decoder_provider_names",
        help="raw ONNX Runtime decoder/joint provider name; may be repeated",
    )
    parser.add_argument(
        "--ort-graph-optimization",
        choices=[level.value for level in OrtGraphOptimizationLevel],
        help="measurement-only ORT graph optimization level override",
    )
    parser.add_argument(
        "--ort-mem-pattern",
        choices=["on", "off"],
        help="measurement-only ORT memory pattern reuse override",
    )
    parser.add_argument(
        "--ort-cpu-mem-arena",
        choices=["on", "off"],
        help="measurement-only ORT CPU memory arena override",
    )
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    thread_config = ThreadTuningConfig(
        torch_num_threads=args.torch_num_threads,
        torch_num_interop_threads=args.torch_num_interop_threads,
        ort_intra_op_num_threads=args.ort_intra_op_num_threads,
        ort_inter_op_num_threads=args.ort_inter_op_num_threads,
        ort_execution_mode=OrtExecutionMode(args.ort_execution_mode) if args.ort_execution_mode else None,
        ort_graph_optimization_level=OrtGraphOptimizationLevel(args.ort_graph_optimization)
        if args.ort_graph_optimization
        else None,
        ort_mem_pattern_enabled=(args.ort_mem_pattern == "on") if args.ort_mem_pattern else None,
        ort_cpu_mem_arena_enabled=(args.ort_cpu_mem_arena == "on") if args.ort_cpu_mem_arena else None,
    )
    report = run_profile_report(
        model_path=args.model_path,
        audio_paths=args.audio_paths,
        iterations=args.iterations,
        chunk_bytes=args.chunk_bytes,
        thread_config=thread_config,
        encoder_provider_names=args.encoder_provider_names,
        decoder_provider_names=args.decoder_provider_names,
    )
    payload = report.to_dict()
    markdown = format_markdown_report(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
