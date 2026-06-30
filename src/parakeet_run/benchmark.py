"""Opt-in transcription benchmark helpers."""

from __future__ import annotations

import platform
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from parakeet_run.audio import load_wav_info
from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import OnnxTranscription, load_parakeet_onnx_asr_model, transcribe_file
from parakeet_run.power import detect_power_status, detect_system_power_context
from parakeet_run.providers import (
    CPU_EXECUTION_PROVIDER,
    VULKAN_EXECUTION_PROVIDER,
    available_onnxruntime_providers,
    resolve_onnxruntime_providers,
)

Transcriber = Callable[[str, Path, Precision, Provider], OnnxTranscription]


@dataclass(frozen=True)
class BenchmarkRun:
    """One benchmarked transcription run."""

    input: str
    provider: str
    requested_provider: str
    precision: str
    audio_duration_seconds: float
    wall_clock_seconds: float
    real_time_factor: float
    transcript_chars: int
    fallback_used: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class BenchmarkComparison:
    """CPU vs Vulkan comparison summary."""

    cpu_wall_clock_seconds: float | None
    vulkan_wall_clock_seconds: float | None
    vulkan_available: bool
    vulkan_speedup_vs_cpu: float | None
    vulkan_faster_than_cpu: bool | None
    performance_goal_met: bool | None
    note: str


@dataclass(frozen=True)
class BenchmarkReport:
    """Machine-readable benchmark report."""

    backend: str
    model_path: str
    precision: str
    inputs: tuple[str, ...]
    runs: tuple[BenchmarkRun, ...]
    comparison: BenchmarkComparison
    environment: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SmokeBenchmarkRun:
    """One steady-state smoke benchmark run with model load separated."""

    input: str
    provider: str
    requested_provider: str
    precision: str
    audio_duration_seconds: float
    model_load_wall_clock_seconds: float
    warmup_iterations: int
    steady_state_iterations: int
    steady_state_total_wall_clock_seconds: float
    steady_state_avg_wall_clock_seconds: float
    steady_state_real_time_factor: float
    transcript_chars: int
    fallback_used: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class SmokeBenchmarkReport:
    """Machine-readable CPU vs Vulkan smoke benchmark report."""

    backend: str
    model_path: str
    precision: str
    input: str
    runs: tuple[SmokeBenchmarkRun, ...]
    comparison: BenchmarkComparison
    environment: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _onnxruntime_metadata() -> tuple[str | None, tuple[str, ...]]:
    try:
        import onnxruntime as ort
    except ImportError:
        return None, ()
    return getattr(ort, "__version__", None), tuple(ort.get_available_providers())


def collect_environment_metadata(*, available_providers: Sequence[str] | None = None) -> dict[str, Any]:
    """Collect basic environment metadata for benchmark output."""

    ort_version, ort_available = _onnxruntime_metadata()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "onnxruntime_version": ort_version,
        "onnxruntime_available_providers": list(available_providers or ort_available),
        **detect_power_status(),
        **detect_system_power_context(),
        "timing_note": "wall_clock_seconds currently includes model load plus transcription",
    }


def benchmark_provider_plan(available: Sequence[str] | None = None) -> tuple[Provider, ...]:
    """Return providers to benchmark: CPU always, Vulkan when compiled in."""

    available_tuple = tuple(available) if available is not None else available_onnxruntime_providers()
    providers = [Provider.cpu]
    if VULKAN_EXECUTION_PROVIDER in set(available_tuple):
        providers.append(Provider.vulkan)
    return tuple(providers)


def _default_transcriber(
    input_path: str, model_path: Path, precision: Precision, provider: Provider
) -> OnnxTranscription:
    return transcribe_file(input_path=input_path, model_path=model_path, precision=precision, provider=provider)


def run_onnx_benchmark(
    *,
    input_paths: Sequence[str],
    model_path: Path,
    precision: Precision,
    available_providers: Sequence[str] | None = None,
    transcriber: Transcriber = _default_transcriber,
) -> BenchmarkReport:
    """Run the explicit opt-in ONNX CPU/Vulkan benchmark."""

    provider_plan = benchmark_provider_plan(available_providers)
    runs: list[BenchmarkRun] = []
    durations = {input_path: load_wav_info(Path(input_path)).duration_seconds for input_path in input_paths}

    for provider in provider_plan:
        for input_path in input_paths:
            started = time.perf_counter()
            transcription = transcriber(input_path, model_path, precision, provider)
            elapsed = time.perf_counter() - started
            audio_duration = durations[input_path]
            runs.append(
                BenchmarkRun(
                    input=input_path,
                    provider=transcription.provider,
                    requested_provider=provider.value,
                    precision=precision.value,
                    audio_duration_seconds=audio_duration,
                    wall_clock_seconds=elapsed,
                    real_time_factor=elapsed / audio_duration if audio_duration > 0 else float("inf"),
                    transcript_chars=len(transcription.text),
                    fallback_used=transcription.fallback_used,
                    fallback_reason=transcription.fallback_reason,
                )
            )

    comparison = compare_cpu_vulkan(runs, available_providers=available_providers)
    return BenchmarkReport(
        backend="onnx",
        model_path=str(model_path),
        precision=precision.value,
        inputs=tuple(input_paths),
        runs=tuple(runs),
        comparison=comparison,
        environment=collect_environment_metadata(available_providers=available_providers),
    )


def compare_cpu_vulkan(
    runs: Sequence[BenchmarkRun],
    *,
    available_providers: Sequence[str] | None = None,
) -> BenchmarkComparison:
    """Compare aggregate CPU and Vulkan benchmark times."""

    available = set(available_providers or available_onnxruntime_providers())
    cpu_seconds = sum(run.wall_clock_seconds for run in runs if run.requested_provider == Provider.cpu.value)
    vulkan_seconds = sum(run.wall_clock_seconds for run in runs if run.requested_provider == Provider.vulkan.value)
    cpu_value = cpu_seconds if cpu_seconds > 0 else None
    vulkan_value = vulkan_seconds if vulkan_seconds > 0 else None
    vulkan_available = VULKAN_EXECUTION_PROVIDER in available

    if not vulkan_available:
        return BenchmarkComparison(
            cpu_wall_clock_seconds=cpu_value,
            vulkan_wall_clock_seconds=None,
            vulkan_available=False,
            vulkan_speedup_vs_cpu=None,
            vulkan_faster_than_cpu=None,
            performance_goal_met=None,
            note=f"{VULKAN_EXECUTION_PROVIDER} unavailable; CPU-only benchmark completed",
        )
    if cpu_value is None or vulkan_value is None:
        return BenchmarkComparison(
            cpu_wall_clock_seconds=cpu_value,
            vulkan_wall_clock_seconds=vulkan_value,
            vulkan_available=True,
            vulkan_speedup_vs_cpu=None,
            vulkan_faster_than_cpu=None,
            performance_goal_met=False,
            note="CPU/Vulkan comparison incomplete",
        )

    speedup = cpu_value / vulkan_value if vulkan_value > 0 else float("inf")
    vulkan_faster = vulkan_value < cpu_value
    return BenchmarkComparison(
        cpu_wall_clock_seconds=cpu_value,
        vulkan_wall_clock_seconds=vulkan_value,
        vulkan_available=True,
        vulkan_speedup_vs_cpu=speedup,
        vulkan_faster_than_cpu=vulkan_faster,
        performance_goal_met=vulkan_faster,
        note=(
            "Vulkan meets the project performance goal"
            if vulkan_faster
            else "Vulkan is slower than or equal to CPU; project performance goal is not met"
        ),
    )


def _load_onnx_asr_model(*, model_path: Path, precision: Precision, provider: Provider):
    provider_selection = resolve_onnxruntime_providers(provider)
    providers = list(provider_selection.providers)

    model = load_parakeet_onnx_asr_model(model_path=model_path, precision=precision, providers=providers)
    return model, provider_selection


def run_onnx_cpu_vulkan_smoke_benchmark(
    *,
    input_path: str,
    model_path: Path,
    precision: Precision,
    iterations: int = 3,
    warmup_iterations: int = 1,
    available_providers: Sequence[str] | None = None,
) -> SmokeBenchmarkReport:
    """Run a small CPU vs Vulkan smoke benchmark with model load separated.

    Unlike `run_onnx_benchmark`, this helper requires Vulkan availability and
    measures model load separately from repeated steady-state `recognize` calls.
    It is intended for local developer smoke checks of the first mixed Vulkan
    encoder partition, not for CI gating.
    """

    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if warmup_iterations < 0:
        raise ValueError("warmup iterations must be non-negative")

    available = tuple(available_providers or available_onnxruntime_providers())
    available_set = set(available)
    if CPU_EXECUTION_PROVIDER not in available_set:
        raise RuntimeError(f"{CPU_EXECUTION_PROVIDER} is required but unavailable; available={available}")
    if VULKAN_EXECUTION_PROVIDER not in available_set:
        raise RuntimeError(
            f"{VULKAN_EXECUTION_PROVIDER} is unavailable; install the custom Vulkan-capable ONNX Runtime wheel "
            "and rerun with `uv run --no-sync` to avoid replacing it with the stock wheel"
        )

    info = load_wav_info(Path(input_path))
    runs: list[SmokeBenchmarkRun] = []
    for provider in (Provider.cpu, Provider.vulkan):
        load_started = time.perf_counter()
        model, provider_selection = _load_onnx_asr_model(model_path=model_path, precision=precision, provider=provider)
        model_load_seconds = time.perf_counter() - load_started

        transcript = ""
        for _ in range(warmup_iterations):
            transcript = model.recognize(input_path)

        steady_started = time.perf_counter()
        for _ in range(iterations):
            transcript = model.recognize(input_path)
        steady_total = time.perf_counter() - steady_started
        steady_avg = steady_total / iterations
        runs.append(
            SmokeBenchmarkRun(
                input=input_path,
                provider=provider_selection.primary,
                requested_provider=provider.value,
                precision=precision.value,
                audio_duration_seconds=info.duration_seconds,
                model_load_wall_clock_seconds=model_load_seconds,
                warmup_iterations=warmup_iterations,
                steady_state_iterations=iterations,
                steady_state_total_wall_clock_seconds=steady_total,
                steady_state_avg_wall_clock_seconds=steady_avg,
                steady_state_real_time_factor=steady_avg / info.duration_seconds
                if info.duration_seconds > 0
                else float("inf"),
                transcript_chars=len(transcript),
                fallback_used=provider_selection.fallback_used,
                fallback_reason=provider_selection.fallback_reason,
            )
        )

    comparison_runs = [
        BenchmarkRun(
            input=run.input,
            provider=run.provider,
            requested_provider=run.requested_provider,
            precision=run.precision,
            audio_duration_seconds=run.audio_duration_seconds,
            wall_clock_seconds=run.steady_state_avg_wall_clock_seconds,
            real_time_factor=run.steady_state_real_time_factor,
            transcript_chars=run.transcript_chars,
            fallback_used=run.fallback_used,
            fallback_reason=run.fallback_reason,
        )
        for run in runs
    ]
    return SmokeBenchmarkReport(
        backend="onnx",
        model_path=str(model_path),
        precision=precision.value,
        input=input_path,
        runs=tuple(runs),
        comparison=compare_cpu_vulkan(comparison_runs, available_providers=available),
        environment=collect_environment_metadata(available_providers=available)
        | {"timing_note": "model_load_wall_clock_seconds is separate; comparison uses steady-state average time"},
    )


def format_smoke_benchmark_report(report: SmokeBenchmarkReport) -> str:
    """Format a human-readable CPU vs Vulkan smoke benchmark report."""

    lines = [
        "Parakeet ONNX CPU vs Vulkan smoke benchmark",
        f"backend: {report.backend}",
        f"model_path: {report.model_path}",
        f"precision: {report.precision}",
        f"input: {report.input}",
        f"environment: python={report.environment['python']} platform={report.environment['platform']}",
        "timing: model load is reported separately; comparison uses steady-state average transcription time",
        "runs:",
    ]
    for run in report.runs:
        lines.append(
            "  "
            f"requested={run.requested_provider} provider={run.provider} "
            f"audio_duration={run.audio_duration_seconds:.3f}s "
            f"model_load={run.model_load_wall_clock_seconds:.3f}s "
            f"steady_avg={run.steady_state_avg_wall_clock_seconds:.3f}s "
            f"steady_total={run.steady_state_total_wall_clock_seconds:.3f}s "
            f"rtf={run.steady_state_real_time_factor:.3f} "
            f"iterations={run.steady_state_iterations} warmup={run.warmup_iterations} "
            f"fallback={run.fallback_used}"
        )
    comparison = report.comparison
    lines.extend(
        [
            "comparison:",
            f"  cpu_steady_avg_seconds: {comparison.cpu_wall_clock_seconds}",
            f"  vulkan_steady_avg_seconds: {comparison.vulkan_wall_clock_seconds}",
            f"  vulkan_speedup_vs_cpu: {comparison.vulkan_speedup_vs_cpu}",
            f"  performance_goal_met: {comparison.performance_goal_met}",
            f"  note: {comparison.note}",
        ]
    )
    return "\n".join(lines)


def format_benchmark_report(report: BenchmarkReport) -> str:
    """Format a human-readable benchmark report."""

    lines = [
        "Parakeet ONNX benchmark report",
        f"backend: {report.backend}",
        f"model_path: {report.model_path}",
        f"precision: {report.precision}",
        f"environment: python={report.environment['python']} platform={report.environment['platform']}",
        "timing: wall_clock_seconds includes model load plus transcription",
        "runs:",
    ]
    for run in report.runs:
        lines.append(
            "  "
            f"requested={run.requested_provider} provider={run.provider} input={run.input} "
            f"audio_duration={run.audio_duration_seconds:.3f}s "
            f"wall_clock={run.wall_clock_seconds:.3f}s rtf={run.real_time_factor:.3f} "
            f"fallback={run.fallback_used}"
        )
    comparison = report.comparison
    lines.extend(
        [
            "comparison:",
            f"  cpu_wall_clock_seconds: {comparison.cpu_wall_clock_seconds}",
            f"  vulkan_wall_clock_seconds: {comparison.vulkan_wall_clock_seconds}",
            f"  vulkan_available: {comparison.vulkan_available}",
            f"  vulkan_speedup_vs_cpu: {comparison.vulkan_speedup_vs_cpu}",
            f"  performance_goal_met: {comparison.performance_goal_met}",
            f"  note: {comparison.note}",
        ]
    )
    return "\n".join(lines)
