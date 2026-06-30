"""Opt-in Vulkan path evaluation report helpers."""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.audio import load_wav_info
from parakeet_run.benchmark import _load_onnx_asr_model, collect_environment_metadata
from parakeet_run.config import Precision, Provider
from parakeet_run.providers import CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER, available_onnxruntime_providers
from parakeet_run.tensor_parity import TensorComparison
from parakeet_run.text_metrics import character_error_rate, word_error_rate

VULKAN_EVAL_SCHEMA_VERSION = 2


def _install_direction5_fast_decoding() -> None:
    """Enable a Direction-5-friendly decoder loop for benchmark probes only."""

    try:
        from onnx_asr.asr import _AsrWithTransducerDecoding, log_softmax
    except Exception:
        return

    if getattr(_AsrWithTransducerDecoding, "_parakeet_direction5_fast_decoding", False):
        return

    def _direction5_fast_decoding(
        self: Any,
        encoder_out: np.ndarray,
        encoder_out_lens: np.ndarray,
        /,
        **kwargs: object | None,
    ):
        need_logprobs = bool(kwargs.get("need_logprobs"))
        if self.use_low_precision:  # pragma: no cover - exercised only on specific low-precision flows
            encoder_out_lens = np.minimum(encoder_out_lens, encoder_out.shape[1])

        decode = self._decode
        blank_idx = int(self._blank_idx)
        max_tokens_per_step = int(self._max_tokens_per_step)
        vocab_size = int(self._vocab_size)

        for encodings, encodings_len in zip(encoder_out, encoder_out_lens, strict=True):
            assert encodings_len <= encodings.shape[0]
            prev_state = self._create_state()
            tokens: list[int] = []
            logprobs: list[float] = []

            t = 0
            emitted_tokens = 0
            while t < encodings_len:
                logits, step, state = decode(tokens, prev_state, encodings[t])
                assert logits.shape[-1] <= vocab_size
                token = int(logits.argmax())

                if token != blank_idx:
                    prev_state = state
                    tokens.append(token)
                    emitted_tokens += 1
                    if need_logprobs:
                        logprobs.append(log_softmax(logits)[token])

                if step > 0:
                    t += int(step)
                    emitted_tokens = 0
                elif token == blank_idx or emitted_tokens == max_tokens_per_step:
                    t += 1
                    emitted_tokens = 0

            yield tokens, None, logprobs if need_logprobs else None

    _AsrWithTransducerDecoding._decoding = _direction5_fast_decoding
    _AsrWithTransducerDecoding._parakeet_direction5_fast_decoding = True


@dataclass(frozen=True)
class VulkanEvalRun:
    """One provider's model-load and steady-state transcription result."""

    input: str
    provider: str
    requested_provider: str
    precision: str
    model_load_wall_clock_seconds: float
    warmup_iterations: int
    steady_state_iterations: int
    per_iteration_wall_clock_seconds: tuple[float, ...]
    steady_state_avg_wall_clock_seconds: float
    steady_state_median_wall_clock_seconds: float
    steady_state_avg_real_time_factor: float
    steady_state_median_real_time_factor: float
    transcript: str
    transcript_chars: int
    fallback_used: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class VulkanEvalComparison:
    """CPU vs Vulkan speed comparison for steady-state timing."""

    cpu_avg_wall_clock_seconds: float
    vulkan_avg_wall_clock_seconds: float
    cpu_median_wall_clock_seconds: float
    vulkan_median_wall_clock_seconds: float
    cpu_avg_real_time_factor: float
    vulkan_avg_real_time_factor: float
    cpu_median_real_time_factor: float
    vulkan_median_real_time_factor: float
    vulkan_avg_speedup_vs_cpu: float
    vulkan_median_speedup_vs_cpu: float
    vulkan_faster_than_cpu_by_median: bool
    cpu_rtf_parity_met: bool
    performance_goal_met: bool
    note: str


@dataclass(frozen=True)
class TranscriptComparison:
    """Transcript parity summary for CPU and Vulkan."""

    exact_match: bool
    normalized_wer: float
    normalized_cer: float
    cpu_text: str
    vulkan_text: str


@dataclass(frozen=True)
class NemoComparison:
    """Optional canonical NeMo comparison summary."""

    status: str
    reason: str | None
    nemo_text: str | None
    cpu_exact_match: bool | None
    vulkan_exact_match: bool | None
    cpu_normalized_wer: float | None
    cpu_normalized_cer: float | None
    vulkan_normalized_wer: float | None
    vulkan_normalized_cer: float | None


@dataclass(frozen=True)
class TensorParitySummary:
    """Optional accessible ONNX boundary tensor/logit parity summary."""

    status: str
    reason: str | None
    atol: float
    rtol: float
    all_passed: bool | None
    compared_tensors: int
    failed_tensors: int
    comparisons: tuple[dict[str, Any], ...]
    covered_boundaries: tuple[str, ...]
    unavailable_boundaries: tuple[str, ...]


@dataclass(frozen=True)
class AssignmentProof:
    """Vulkan encoder assignment proof summary."""

    status: str
    reason: str | None
    report: dict[str, Any] | None


@dataclass(frozen=True)
class VulkanEvalReport:
    """Machine-readable Vulkan evaluation report."""

    schema_version: int
    backend: str
    model_path: str
    precision: str
    input: str
    audio_duration_seconds: float
    runs: tuple[VulkanEvalRun, ...]
    comparison: VulkanEvalComparison
    transcript_comparison: TranscriptComparison
    nemo_comparison: NemoComparison
    tensor_parity: TensorParitySummary
    assignment_proof: AssignmentProof
    environment: dict[str, Any]
    generated_at_utc: str
    benchmark_repetitions: int = 1
    repetition_summaries: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_provider_recognize_eval(
    *,
    input_path: Path,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    iterations: int,
    warmup_iterations: int,
    audio_duration_seconds: float,
    optimize_decoding: bool = False,
) -> VulkanEvalRun:
    """Load one ONNX ASR model and measure repeated recognize calls."""

    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    if warmup_iterations < 0:
        raise ValueError("warmup iterations must be non-negative")

    load_started = time.perf_counter()
    model, provider_selection = _load_onnx_asr_model(model_path=model_path, precision=precision, provider=provider)
    model_load_seconds = time.perf_counter() - load_started
    if optimize_decoding:
        _install_direction5_fast_decoding()

    transcript = ""
    input_string = str(input_path)
    for _ in range(warmup_iterations):
        transcript = model.recognize(input_string)

    iteration_times: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter()
        transcript = model.recognize(input_string)
        iteration_times.append(time.perf_counter() - started)

    avg_seconds = sum(iteration_times) / len(iteration_times)
    median_seconds = float(statistics.median(iteration_times))
    return VulkanEvalRun(
        input=input_string,
        provider=provider_selection.primary,
        requested_provider=provider.value,
        precision=precision.value,
        model_load_wall_clock_seconds=model_load_seconds,
        warmup_iterations=warmup_iterations,
        steady_state_iterations=iterations,
        per_iteration_wall_clock_seconds=tuple(iteration_times),
        steady_state_avg_wall_clock_seconds=avg_seconds,
        steady_state_median_wall_clock_seconds=median_seconds,
        steady_state_avg_real_time_factor=avg_seconds / audio_duration_seconds
        if audio_duration_seconds > 0
        else float("inf"),
        steady_state_median_real_time_factor=median_seconds / audio_duration_seconds
        if audio_duration_seconds > 0
        else float("inf"),
        transcript=transcript,
        transcript_chars=len(transcript),
        fallback_used=provider_selection.fallback_used,
        fallback_reason=provider_selection.fallback_reason,
    )


def compare_eval_runs(cpu_run: VulkanEvalRun, vulkan_run: VulkanEvalRun) -> VulkanEvalComparison:
    """Compare CPU and Vulkan steady-state speed."""

    return compare_eval_run_groups((cpu_run,), (vulkan_run,))


def compare_eval_run_groups(
    cpu_runs: tuple[VulkanEvalRun, ...], vulkan_runs: tuple[VulkanEvalRun, ...]
) -> VulkanEvalComparison:
    """Compare CPU and Vulkan steady-state speed across one or more full repetitions."""

    if not cpu_runs or not vulkan_runs:
        raise ValueError("at least one CPU and Vulkan run is required")
    cpu_avg_wall = statistics.fmean(run.steady_state_avg_wall_clock_seconds for run in cpu_runs)
    vulkan_avg_wall = statistics.fmean(run.steady_state_avg_wall_clock_seconds for run in vulkan_runs)
    cpu_median_wall = float(statistics.median(run.steady_state_median_wall_clock_seconds for run in cpu_runs))
    vulkan_median_wall = float(statistics.median(run.steady_state_median_wall_clock_seconds for run in vulkan_runs))
    cpu_avg_rtf = statistics.fmean(run.steady_state_avg_real_time_factor for run in cpu_runs)
    vulkan_avg_rtf = statistics.fmean(run.steady_state_avg_real_time_factor for run in vulkan_runs)
    cpu_median_rtf = float(statistics.median(run.steady_state_median_real_time_factor for run in cpu_runs))
    vulkan_median_rtf = float(statistics.median(run.steady_state_median_real_time_factor for run in vulkan_runs))
    avg_speedup = cpu_avg_wall / vulkan_avg_wall
    median_speedup = cpu_median_wall / vulkan_median_wall
    faster_by_median = vulkan_median_wall < cpu_median_wall
    parity_met = vulkan_median_rtf <= cpu_median_rtf
    return VulkanEvalComparison(
        cpu_avg_wall_clock_seconds=cpu_avg_wall,
        vulkan_avg_wall_clock_seconds=vulkan_avg_wall,
        cpu_median_wall_clock_seconds=cpu_median_wall,
        vulkan_median_wall_clock_seconds=vulkan_median_wall,
        cpu_avg_real_time_factor=cpu_avg_rtf,
        vulkan_avg_real_time_factor=vulkan_avg_rtf,
        cpu_median_real_time_factor=cpu_median_rtf,
        vulkan_median_real_time_factor=vulkan_median_rtf,
        vulkan_avg_speedup_vs_cpu=avg_speedup,
        vulkan_median_speedup_vs_cpu=median_speedup,
        vulkan_faster_than_cpu_by_median=faster_by_median,
        cpu_rtf_parity_met=parity_met,
        performance_goal_met=faster_by_median,
        note=(
            "Vulkan median RTF is at least CPU parity"
            if parity_met
            else "Vulkan median RTF is worse than CPU; CPU RTF parity is not met"
        ),
    )


def compare_transcripts(cpu_text: str, vulkan_text: str) -> TranscriptComparison:
    """Compare CPU and Vulkan transcripts."""

    return TranscriptComparison(
        exact_match=cpu_text == vulkan_text,
        normalized_wer=word_error_rate(cpu_text, vulkan_text),
        normalized_cer=character_error_rate(cpu_text, vulkan_text),
        cpu_text=cpu_text,
        vulkan_text=vulkan_text,
    )


def build_nemo_comparison(
    *, nemo_text: str | None, cpu_text: str, vulkan_text: str, reason: str | None
) -> NemoComparison:
    """Build optional NeMo comparison metadata."""

    if nemo_text is None:
        return NemoComparison(
            status="unavailable",
            reason=reason,
            nemo_text=None,
            cpu_exact_match=None,
            vulkan_exact_match=None,
            cpu_normalized_wer=None,
            cpu_normalized_cer=None,
            vulkan_normalized_wer=None,
            vulkan_normalized_cer=None,
        )
    return NemoComparison(
        status="compared",
        reason=None,
        nemo_text=nemo_text,
        cpu_exact_match=cpu_text == nemo_text,
        vulkan_exact_match=vulkan_text == nemo_text,
        cpu_normalized_wer=word_error_rate(nemo_text, cpu_text),
        cpu_normalized_cer=character_error_rate(nemo_text, cpu_text),
        vulkan_normalized_wer=word_error_rate(nemo_text, vulkan_text),
        vulkan_normalized_cer=character_error_rate(nemo_text, vulkan_text),
    )


def summarize_tensor_parity(
    *,
    comparisons: list[TensorComparison] | None,
    atol: float,
    rtol: float,
    covered_boundaries: tuple[str, ...] = (),
    unavailable_boundaries: tuple[str, ...] = (),
    reason: str | None = None,
) -> TensorParitySummary:
    """Summarize accessible tensor/logit parity comparison results."""

    if comparisons is None:
        return TensorParitySummary(
            status="unavailable",
            reason=reason,
            atol=atol,
            rtol=rtol,
            all_passed=None,
            compared_tensors=0,
            failed_tensors=0,
            comparisons=(),
            covered_boundaries=covered_boundaries,
            unavailable_boundaries=unavailable_boundaries,
        )

    payload = tuple(asdict(comparison) for comparison in comparisons)
    failed = sum(1 for comparison in comparisons if not comparison.passed)
    return TensorParitySummary(
        status="compared",
        reason=None,
        atol=atol,
        rtol=rtol,
        all_passed=failed == 0,
        compared_tensors=len(comparisons),
        failed_tensors=failed,
        comparisons=payload,
        covered_boundaries=covered_boundaries,
        unavailable_boundaries=unavailable_boundaries,
    )


def require_cpu_and_vulkan_available(available_providers: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Return available providers or raise with custom-wheel guidance."""

    available = available_providers or available_onnxruntime_providers()
    available_set = set(available)
    if CPU_EXECUTION_PROVIDER not in available_set:
        raise RuntimeError(f"{CPU_EXECUTION_PROVIDER} is required but unavailable; available={available}")
    if VULKAN_EXECUTION_PROVIDER not in available_set:
        raise RuntimeError(
            f"{VULKAN_EXECUTION_PROVIDER} is unavailable; install the custom Vulkan-capable ONNX Runtime wheel "
            "and rerun with `uv run --no-sync` to avoid replacing it with the stock wheel"
        )
    return tuple(available)


def build_vulkan_eval_report(
    *,
    input_path: Path,
    model_path: Path,
    precision: Precision,
    cpu_run: VulkanEvalRun,
    vulkan_run: VulkanEvalRun,
    assignment_proof: AssignmentProof,
    nemo_comparison: NemoComparison,
    tensor_parity: TensorParitySummary,
    generated_at_utc: str,
    available_providers: tuple[str, ...] | None = None,
    cpu_runs: tuple[VulkanEvalRun, ...] | None = None,
    vulkan_runs: tuple[VulkanEvalRun, ...] | None = None,
) -> VulkanEvalReport:
    """Assemble the final Vulkan evaluation report."""

    cpu_group = cpu_runs or (cpu_run,)
    vulkan_group = vulkan_runs or (vulkan_run,)
    if len(cpu_group) != len(vulkan_group):
        raise ValueError("CPU and Vulkan repetition counts must match")
    repetition_summaries = tuple(
        {
            "repetition": index,
            "cpu_median_real_time_factor": cpu.steady_state_median_real_time_factor,
            "vulkan_median_real_time_factor": vulkan.steady_state_median_real_time_factor,
            "vulkan_median_speedup_vs_cpu": cpu.steady_state_median_wall_clock_seconds
            / vulkan.steady_state_median_wall_clock_seconds,
        }
        for index, (cpu, vulkan) in enumerate(zip(cpu_group, vulkan_group, strict=True), start=1)
    )
    info = load_wav_info(input_path)
    return VulkanEvalReport(
        schema_version=VULKAN_EVAL_SCHEMA_VERSION,
        backend="onnx",
        model_path=str(model_path),
        precision=precision.value,
        input=str(input_path),
        audio_duration_seconds=info.duration_seconds,
        runs=cpu_group + vulkan_group,
        comparison=compare_eval_run_groups(cpu_group, vulkan_group),
        transcript_comparison=compare_transcripts(cpu_group[-1].transcript, vulkan_group[-1].transcript),
        nemo_comparison=nemo_comparison,
        tensor_parity=tensor_parity,
        assignment_proof=assignment_proof,
        environment=collect_environment_metadata(available_providers=available_providers)
        | {"timing_note": "model load is separate; RTF parity uses median steady-state recognize time"},
        generated_at_utc=generated_at_utc,
        benchmark_repetitions=len(cpu_group),
        repetition_summaries=repetition_summaries,
    )


def format_vulkan_eval_report(report: VulkanEvalReport) -> str:
    """Format a concise human-readable Vulkan evaluation summary."""

    lines = [
        "# Vulkan evaluation report",
        "",
        f"backend: {report.backend}",
        f"model_path: {report.model_path}",
        f"precision: {report.precision}",
        f"input: {report.input}",
        f"audio_duration_seconds: {report.audio_duration_seconds:.3f}",
        f"generated_at_utc: {report.generated_at_utc}",
        f"power_source: {report.environment.get('power_source', 'unknown')}",
        f"cpu_scaling_governor: {report.environment.get('cpu_scaling_governor') or 'unknown'}",
        f"platform_profile: {report.environment.get('platform_profile') or 'unknown'}",
        f"benchmark_repetitions: {report.benchmark_repetitions}",
        "",
        "## Provider assignment",
        "",
        f"status: {report.assignment_proof.status}",
    ]
    if report.assignment_proof.reason:
        lines.append(f"reason: {report.assignment_proof.reason}")
    if report.assignment_proof.report:
        assignment = report.assignment_proof.report
        lines.extend(
            [
                f"session_providers: {assignment.get('session_providers')}",
                f"matmul_provider_counts: {assignment.get('matmul_provider_counts')}",
                f"projection_matmul_nodes: {assignment.get('projection_matmul_nodes')}",
                f"projection_consumer_provider_counts: {assignment.get('projection_consumer_provider_counts')}",
            ]
        )

    lines.extend(["", "## Timing", ""])
    if report.repetition_summaries:
        lines.append("repetition_median_rtf:")
        for item in report.repetition_summaries:
            lines.append(
                f"- rep={item['repetition']} cpu={item['cpu_median_real_time_factor']:.3f} "
                f"vulkan={item['vulkan_median_real_time_factor']:.3f} "
                f"speedup={item['vulkan_median_speedup_vs_cpu']:.3f}x"
            )
        lines.append("")
    for run in report.runs:
        lines.append(
            f"- requested={run.requested_provider} provider={run.provider} "
            f"model_load={run.model_load_wall_clock_seconds:.3f}s "
            f"avg={run.steady_state_avg_wall_clock_seconds:.3f}s "
            f"median={run.steady_state_median_wall_clock_seconds:.3f}s "
            f"avg_rtf={run.steady_state_avg_real_time_factor:.3f} "
            f"median_rtf={run.steady_state_median_real_time_factor:.3f}"
        )

    comparison = report.comparison
    lines.extend(
        [
            "",
            "## CPU/Vulkan comparison",
            "",
            f"vulkan_avg_speedup_vs_cpu: {comparison.vulkan_avg_speedup_vs_cpu:.6g}",
            f"vulkan_median_speedup_vs_cpu: {comparison.vulkan_median_speedup_vs_cpu:.6g}",
            f"cpu_rtf_parity_met: {comparison.cpu_rtf_parity_met}",
            f"performance_goal_met: {comparison.performance_goal_met}",
            f"note: {comparison.note}",
            "",
            "## Transcript parity",
            "",
            f"cpu_vs_vulkan_exact_match: {report.transcript_comparison.exact_match}",
            f"cpu_vs_vulkan_normalized_wer: {report.transcript_comparison.normalized_wer:.6f}",
            f"cpu_vs_vulkan_normalized_cer: {report.transcript_comparison.normalized_cer:.6f}",
            "",
            "## NeMo comparison",
            "",
            f"status: {report.nemo_comparison.status}",
        ]
    )
    if report.nemo_comparison.reason:
        lines.append(f"reason: {report.nemo_comparison.reason}")
    if report.nemo_comparison.status == "compared":
        lines.extend(
            [
                f"cpu_exact_match: {report.nemo_comparison.cpu_exact_match}",
                f"vulkan_exact_match: {report.nemo_comparison.vulkan_exact_match}",
                f"cpu_normalized_wer: {report.nemo_comparison.cpu_normalized_wer:.6f}",
                f"vulkan_normalized_wer: {report.nemo_comparison.vulkan_normalized_wer:.6f}",
            ]
        )

    lines.extend(
        [
            "",
            "## Accessible tensor/logit parity",
            "",
            f"status: {report.tensor_parity.status}",
        ]
    )
    if report.tensor_parity.reason:
        lines.append(f"reason: {report.tensor_parity.reason}")
    lines.extend(
        [
            f"all_passed: {report.tensor_parity.all_passed}",
            f"compared_tensors: {report.tensor_parity.compared_tensors}",
            f"failed_tensors: {report.tensor_parity.failed_tensors}",
            f"covered_boundaries: {list(report.tensor_parity.covered_boundaries)}",
            f"unavailable_boundaries: {list(report.tensor_parity.unavailable_boundaries)}",
        ]
    )
    failed_tensor_summaries = [
        comparison for comparison in report.tensor_parity.comparisons if not comparison["passed"]
    ]
    if failed_tensor_summaries:
        lines.append("failed_tensor_summaries:")
        for comparison in failed_tensor_summaries[:5]:
            lines.append(
                "- "
                f"name={comparison['name']} reason={comparison['reason']} "
                f"max_abs_diff={comparison['max_abs_diff']} mean_abs_diff={comparison['mean_abs_diff']} "
                f"worst_index={comparison['worst_index']}"
            )
    return "\n".join(lines) + "\n"
