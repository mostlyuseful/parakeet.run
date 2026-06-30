from __future__ import annotations

import json
from pathlib import Path

import pytest

from parakeet_run.benchmark import (
    BenchmarkComparison,
    BenchmarkReport,
    BenchmarkRun,
    SmokeBenchmarkReport,
    SmokeBenchmarkRun,
    benchmark_provider_plan,
    compare_cpu_vulkan,
    format_benchmark_report,
    format_smoke_benchmark_report,
)
from parakeet_run.config import Backend, ModelFamily, OutputFormat, Precision, Provider, Runtime, build_batch_config
from parakeet_run.providers import CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER


def _run(*, requested_provider: str, wall_clock_seconds: float) -> BenchmarkRun:
    provider = VULKAN_EXECUTION_PROVIDER if requested_provider == Provider.vulkan.value else CPU_EXECUTION_PROVIDER
    return BenchmarkRun(
        input="fixture.wav",
        provider=provider,
        requested_provider=requested_provider,
        precision="fp32",
        audio_duration_seconds=2.0,
        wall_clock_seconds=wall_clock_seconds,
        real_time_factor=wall_clock_seconds / 2.0,
        transcript_chars=12,
        fallback_used=False,
        fallback_reason=None,
    )


def test_benchmark_provider_plan_adds_vulkan_when_available() -> None:
    assert benchmark_provider_plan((CPU_EXECUTION_PROVIDER,)) == (Provider.cpu,)
    assert benchmark_provider_plan((VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER)) == (
        Provider.cpu,
        Provider.vulkan,
    )


def test_compare_cpu_vulkan_marks_slower_vulkan_as_goal_failure() -> None:
    comparison = compare_cpu_vulkan(
        [
            _run(requested_provider="cpu", wall_clock_seconds=1.0),
            _run(requested_provider="vulkan", wall_clock_seconds=2.0),
        ],
        available_providers=(VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER),
    )

    assert comparison.vulkan_available is True
    assert comparison.vulkan_speedup_vs_cpu == pytest.approx(0.5)
    assert comparison.vulkan_faster_than_cpu is False
    assert comparison.performance_goal_met is False
    assert "project performance goal is not met" in comparison.note


def test_format_benchmark_report_includes_required_fields() -> None:
    report = BenchmarkReport(
        backend="onnx",
        model_path="/models/parakeet",
        precision="fp32",
        inputs=("fixture.wav",),
        runs=(_run(requested_provider="cpu", wall_clock_seconds=1.0),),
        comparison=BenchmarkComparison(
            cpu_wall_clock_seconds=1.0,
            vulkan_wall_clock_seconds=None,
            vulkan_available=False,
            vulkan_speedup_vs_cpu=None,
            vulkan_faster_than_cpu=None,
            performance_goal_met=None,
            note="Vulkan unavailable",
        ),
        environment={
            "python": "3.12",
            "platform": "test-platform",
            "machine": "x86_64",
            "processor": "test-cpu",
            "onnxruntime_version": "1.test",
            "onnxruntime_available_providers": [CPU_EXECUTION_PROVIDER],
            "timing_note": "wall_clock_seconds currently includes model load plus transcription",
        },
    )

    text = format_benchmark_report(report)
    payload = report.to_dict()

    assert "Parakeet ONNX benchmark report" in text
    assert "audio_duration=2.000s" in text
    assert "wall_clock=1.000s" in text
    assert "rtf=0.500" in text
    assert payload["precision"] == "fp32"
    assert json.dumps(payload)


def test_format_smoke_benchmark_report_separates_model_load_and_steady_state() -> None:
    report = SmokeBenchmarkReport(
        backend="onnx",
        model_path="/models/parakeet",
        precision="fp32",
        input="fixture.wav",
        runs=(
            SmokeBenchmarkRun(
                input="fixture.wav",
                provider=CPU_EXECUTION_PROVIDER,
                requested_provider="cpu",
                precision="fp32",
                audio_duration_seconds=2.0,
                model_load_wall_clock_seconds=3.0,
                warmup_iterations=1,
                steady_state_iterations=2,
                steady_state_total_wall_clock_seconds=1.0,
                steady_state_avg_wall_clock_seconds=0.5,
                steady_state_real_time_factor=0.25,
                transcript_chars=12,
                fallback_used=False,
                fallback_reason=None,
            ),
            SmokeBenchmarkRun(
                input="fixture.wav",
                provider=VULKAN_EXECUTION_PROVIDER,
                requested_provider="vulkan",
                precision="fp32",
                audio_duration_seconds=2.0,
                model_load_wall_clock_seconds=4.0,
                warmup_iterations=1,
                steady_state_iterations=2,
                steady_state_total_wall_clock_seconds=2.0,
                steady_state_avg_wall_clock_seconds=1.0,
                steady_state_real_time_factor=0.5,
                transcript_chars=12,
                fallback_used=False,
                fallback_reason=None,
            ),
        ),
        comparison=BenchmarkComparison(
            cpu_wall_clock_seconds=0.5,
            vulkan_wall_clock_seconds=1.0,
            vulkan_available=True,
            vulkan_speedup_vs_cpu=0.5,
            vulkan_faster_than_cpu=False,
            performance_goal_met=False,
            note="Vulkan is slower than or equal to CPU; project performance goal is not met",
        ),
        environment={"python": "3.12", "platform": "test-platform"},
    )

    text = format_smoke_benchmark_report(report)
    payload = report.to_dict()

    assert "CPU vs Vulkan smoke benchmark" in text
    assert "model_load=3.000s" in text
    assert "steady_avg=0.500s" in text
    assert "cpu_steady_avg_seconds: 0.5" in text
    assert payload["runs"][0]["model_load_wall_clock_seconds"] == 3.0
    assert payload["comparison"]["performance_goal_met"] is False


def test_build_batch_config_rejects_stdin_benchmark() -> None:
    with pytest.raises(ValueError, match="--benchmark requires file paths"):
        build_batch_config(
            input_paths=["-"],
            backend=Backend.onnx,
            model_family=ModelFamily.parakeet,
            model_path=Path("model"),
            runtime=Runtime.auto,
            provider=Provider.auto,
            precision=Precision.fp32,
            batch_size=1,
            output_format=OutputFormat.text,
            out_dir=None,
            benchmark=True,
        )
