from __future__ import annotations

import json
import wave
from pathlib import Path

from parakeet_run.providers import CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER
from parakeet_run.tensor_parity import TensorComparison
from parakeet_run.vulkan_eval import (
    AssignmentProof,
    NemoComparison,
    VulkanEvalRun,
    build_nemo_comparison,
    compare_eval_run_groups,
    compare_eval_runs,
    compare_transcripts,
    format_vulkan_eval_report,
    summarize_tensor_parity,
)


def _eval_run(*, requested_provider: str, provider: str, seconds: tuple[float, ...], transcript: str) -> VulkanEvalRun:
    avg = sum(seconds) / len(seconds)
    median = sorted(seconds)[len(seconds) // 2]
    return VulkanEvalRun(
        input="fixture.wav",
        provider=provider,
        requested_provider=requested_provider,
        precision="fp32",
        model_load_wall_clock_seconds=1.0,
        warmup_iterations=1,
        steady_state_iterations=len(seconds),
        per_iteration_wall_clock_seconds=seconds,
        steady_state_avg_wall_clock_seconds=avg,
        steady_state_median_wall_clock_seconds=median,
        steady_state_avg_real_time_factor=avg / 2.0,
        steady_state_median_real_time_factor=median / 2.0,
        transcript=transcript,
        transcript_chars=len(transcript),
        fallback_used=False,
        fallback_reason=None,
    )


def test_eval_comparison_marks_cpu_rtf_parity_failure() -> None:
    cpu = _eval_run(requested_provider="cpu", provider=CPU_EXECUTION_PROVIDER, seconds=(1.0, 1.1, 1.2), transcript="a")
    vulkan = _eval_run(
        requested_provider="vulkan",
        provider=VULKAN_EXECUTION_PROVIDER,
        seconds=(2.0, 2.1, 2.2),
        transcript="a",
    )

    comparison = compare_eval_runs(cpu, vulkan)

    assert comparison.vulkan_median_speedup_vs_cpu == 1.1 / 2.1
    assert comparison.cpu_rtf_parity_met is False
    assert comparison.performance_goal_met is False
    assert "CPU RTF parity is not met" in comparison.note


def test_eval_comparison_aggregates_repetitions() -> None:
    cpu_runs = (
        _eval_run(requested_provider="cpu", provider=CPU_EXECUTION_PROVIDER, seconds=(1.0, 1.1, 1.2), transcript="a"),
        _eval_run(requested_provider="cpu", provider=CPU_EXECUTION_PROVIDER, seconds=(0.8, 0.9, 1.0), transcript="a"),
        _eval_run(requested_provider="cpu", provider=CPU_EXECUTION_PROVIDER, seconds=(1.2, 1.3, 1.4), transcript="a"),
    )
    vulkan_runs = (
        _eval_run(
            requested_provider="vulkan", provider=VULKAN_EXECUTION_PROVIDER, seconds=(0.4, 0.5, 0.6), transcript="a"
        ),
        _eval_run(
            requested_provider="vulkan", provider=VULKAN_EXECUTION_PROVIDER, seconds=(0.5, 0.6, 0.7), transcript="a"
        ),
        _eval_run(
            requested_provider="vulkan", provider=VULKAN_EXECUTION_PROVIDER, seconds=(0.3, 0.4, 0.5), transcript="a"
        ),
    )

    comparison = compare_eval_run_groups(cpu_runs, vulkan_runs)

    assert comparison.cpu_median_wall_clock_seconds == 1.1
    assert comparison.vulkan_median_wall_clock_seconds == 0.5
    assert comparison.vulkan_median_speedup_vs_cpu == 1.1 / 0.5
    assert comparison.cpu_rtf_parity_met is True


def test_eval_transcript_and_nemo_comparisons_are_jsonable() -> None:
    transcript = compare_transcripts("hello world", "hello world")
    unavailable_nemo = build_nemo_comparison(
        nemo_text=None,
        cpu_text="hello world",
        vulkan_text="hello world",
        reason="NeMo unavailable",
    )
    compared_nemo = build_nemo_comparison(
        nemo_text="hello world",
        cpu_text="hello world",
        vulkan_text="hello wurld",
        reason=None,
    )

    assert transcript.exact_match is True
    assert transcript.normalized_wer == 0.0
    assert unavailable_nemo.status == "unavailable"
    assert unavailable_nemo.cpu_exact_match is None
    assert compared_nemo.status == "compared"
    assert compared_nemo.cpu_exact_match is True
    assert compared_nemo.vulkan_exact_match is False
    assert json.dumps(compared_nemo.__dict__)


def test_format_vulkan_eval_report_includes_tensor_failure_summary(tmp_path: Path) -> None:
    from parakeet_run.config import Precision
    from parakeet_run.vulkan_eval import build_vulkan_eval_report

    fixture = tmp_path / "fixture.wav"
    with wave.open(str(fixture), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00")
    cpu = _eval_run(requested_provider="cpu", provider=CPU_EXECUTION_PROVIDER, seconds=(1.0, 1.1, 1.2), transcript="x")
    vulkan = _eval_run(
        requested_provider="vulkan",
        provider=VULKAN_EXECUTION_PROVIDER,
        seconds=(1.0, 1.0, 1.0),
        transcript="x",
    )
    report = build_vulkan_eval_report(
        input_path=fixture,
        model_path=tmp_path / "model",
        precision=Precision.fp32,
        cpu_run=cpu,
        vulkan_run=vulkan,
        assignment_proof=AssignmentProof(
            status="passed",
            reason=None,
            report={
                "session_providers": [VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
                "matmul_provider_counts": {VULKAN_EXECUTION_PROVIDER: 217, CPU_EXECUTION_PROVIDER: 72},
                "projection_matmul_nodes": 217,
                "projection_consumer_provider_counts": {f"Add:{VULKAN_EXECUTION_PROVIDER}": 25},
            },
        ),
        nemo_comparison=NemoComparison(
            status="unavailable",
            reason="NeMo unavailable",
            nemo_text=None,
            cpu_exact_match=None,
            vulkan_exact_match=None,
            cpu_normalized_wer=None,
            cpu_normalized_cer=None,
            vulkan_normalized_wer=None,
            vulkan_normalized_cer=None,
        ),
        tensor_parity=summarize_tensor_parity(
            comparisons=[
                TensorComparison(
                    name="decoder_first_logits",
                    expected_shape=(1, 1),
                    actual_shape=(1, 1),
                    max_abs_diff=0.002,
                    mean_abs_diff=0.001,
                    worst_index=(0, 0),
                    passed=False,
                    reason="values differ beyond atol=0.0001 rtol=0.0001",
                )
            ],
            atol=1e-4,
            rtol=1e-4,
            covered_boundaries=("decoder/joint first-step logits",),
            unavailable_boundaries=("NeMo internal tensors",),
        ),
        generated_at_utc="2026-06-01T00:00:00Z",
        available_providers=(VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER),
    )

    text = format_vulkan_eval_report(report)
    payload = report.to_dict()

    assert "# Vulkan evaluation report" in text
    assert "cpu_rtf_parity_met: True" in text
    assert "matmul_provider_counts" in text
    assert "failed_tensor_summaries" in text
    assert "decoder_first_logits" in text
    assert payload["comparison"]["cpu_rtf_parity_met"] is True
    assert payload["benchmark_repetitions"] == 1
    assert payload["environment"]["power_source"] in {"ac", "battery", "unknown"}
    assert "cpu_scaling_governor" in payload["environment"]
    assert "platform_profile" in payload["environment"]
    assert "power_source:" in text
    assert "cpu_scaling_governor:" in text
    assert "platform_profile:" in text
    assert json.dumps(payload)
