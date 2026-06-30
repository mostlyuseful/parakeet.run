from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "profile_nemotron_live_cpu.py"
SPEC = importlib.util.spec_from_file_location("profile_nemotron_live_cpu", TOOL_PATH)
profile_nemotron_live_cpu = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = profile_nemotron_live_cpu
assert SPEC.loader is not None
SPEC.loader.exec_module(profile_nemotron_live_cpu)


def test_speedup_needed_reports_ratio_to_target() -> None:
    assert profile_nemotron_live_cpu.speedup_needed(0.5, 0.25) == pytest.approx(2.0)
    assert profile_nemotron_live_cpu.speedup_needed(0.5, 0.01) == pytest.approx(50.0)


def test_timing_summary_groups_required_buckets() -> None:
    summary = profile_nemotron_live_cpu._timing_summary(
        {
            "feature_update": 1.0,
            "feature_get_buffer": 0.5,
            "encoder_step0_run": 2.0,
            "encoder_steady_run": 3.0,
            "prompt_conditioning": 0.25,
            "decode_impl": 4.0,
            "decoder_joint_run": 3.5,
            "token_rendering": 0.75,
        }
    )

    assert summary == {
        "feature_buffer_logmel": 1.5,
        "encoder_session": 5.0,
        "prompt_conditioning": 0.25,
        "rnnt_decoder_joint_session": 3.5,
        "rnnt_decode_python_overhead": 0.5,
        "token_rendering": 0.75,
    }


def test_markdown_report_includes_targets_and_power_metadata() -> None:
    thread_config = profile_nemotron_live_cpu.ThreadTuningConfig(
        torch_num_threads=2,
        torch_num_interop_threads=1,
        ort_intra_op_num_threads=4,
        ort_inter_op_num_threads=1,
        ort_execution_mode=profile_nemotron_live_cpu.OrtExecutionMode.sequential,
    )
    run = profile_nemotron_live_cpu.ProfileRun(
        input="audio.wav",
        iteration=1,
        provider="cpu",
        audio_duration_seconds=10.0,
        model_load_seconds=0.2,
        processing_wall_seconds=2.5,
        real_time_factor=0.25,
        speedup_needed_for_rtf_0_25=1.0,
        speedup_needed_for_rtf_0_01=25.0,
        transcript="hello",
        transcript_chars=5,
        normalized_reference_match=True,
        wer=0.0,
        cer=0.0,
        chunks=3,
        frames=42,
        emitted_tokens=5,
        timing_seconds={},
        timing_counts={},
        timing_summary_seconds={"encoder_session": 2.0},
        thread_config=thread_config,
    )
    report = profile_nemotron_live_cpu.ProfileReport(
        backend="nemotron-live-cpu-profile",
        model_path="model",
        provider="cpu",
        practical_target_rtf=0.25,
        aspirational_target_rtf=0.01,
        inputs=("audio.wav",),
        runs=(run,),
        summaries=profile_nemotron_live_cpu.summarize_runs((run,)),
        environment={
            "power_source": "ac",
            "cpu_scaling_governor": "performance",
            "platform_profile": "balanced",
            "onnxruntime_version": "test",
        },
        thread_config=thread_config,
        encoder_provider_names=("OpenVINOExecutionProvider", "CPUExecutionProvider"),
        decoder_provider_names=("CPUExecutionProvider",),
    )

    markdown = profile_nemotron_live_cpu.format_markdown_report(report)

    assert "Practical target RTF" in markdown
    assert "speedup needed for RTF ≤ 0.25" in markdown
    assert "power_source" in markdown
    assert "torch_num_threads" in markdown
    assert "ort_intra_op_num_threads" in markdown
    assert "OpenVINOExecutionProvider" in markdown
    assert "encoder_session" in markdown
