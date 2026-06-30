from __future__ import annotations

import importlib.util
import os
import sys
import wave
from pathlib import Path

import pytest

from parakeet_run.errors import ModelInputError
from parakeet_run.nemotron_model import validate_nemotron_runtime_dir

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "check_live_dictation_performance_goal.py"
SPEC = importlib.util.spec_from_file_location("check_live_dictation_performance_goal", TOOL_PATH)
check_live_dictation_performance_goal = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = check_live_dictation_performance_goal
assert SPEC.loader is not None
SPEC.loader.exec_module(check_live_dictation_performance_goal)


def _write_pcm_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 160)


def _run(
    *,
    name: str = "librispeech_dummy_1272-128104-0000.wav",
    first_partial: float | None = 1.5,
    rtf: float = 0.5,
    max_lag: float = 0.1,
    reference_match: bool | None = True,
    wer: float | None = 0.0,
    cer: float | None = 0.0,
):
    return check_live_dictation_performance_goal.LiveDictationGoalRun(
        audio_path=f"/fixtures/{name}",
        audio_duration_seconds=5.0,
        provider="cpu",
        precision="fp32",
        paced=True,
        feed_chunk_ms=100.0,
        feed_chunk_bytes=3200,
        feed_chunks=50,
        model_chunks=16,
        model_load_seconds=0.25,
        config={"session": "NemotronCacheAwareStreamingSession", "runtime_chunk_size_seconds": 0.32},
        delta_events=1 if first_partial is not None else 0,
        first_delta_wall_seconds=first_partial,
        first_nonempty_delta_wall_seconds=first_partial,
        first_nonempty_delta_audio_clock_seconds=1.0 if first_partial is not None else None,
        first_visible_delay_from_audio_clock_seconds=(first_partial - 1.0 if first_partial is not None else None),
        completed_wall_seconds=5.5,
        finalize_started_wall_seconds=5.4,
        finalize_finished_wall_seconds=5.5,
        processing_wall_seconds=rtf * 5.0,
        processing_realtime_factor=rtf,
        max_realtime_lag_seconds=max_lag,
        final_realtime_lag_seconds=0.5,
        late_feed_chunks=0,
        process_cpu_seconds=1.0,
        process_cpu_to_wall_ratio=0.2,
        max_rss_mb=512.0,
        transcript="hello",
        transcript_chars=5,
        normalized_reference_match=reference_match,
        wer=wer,
        cer=cer,
        events=(),
        feed_observations=(),
        model_chunk_observations=(),
    )


def test_wav_data_layout_maps_chunks_to_audio_clock(tmp_path: Path) -> None:
    wav_path = tmp_path / "audio.wav"
    _write_pcm_wav(wav_path)

    layout = check_live_dictation_performance_goal.wav_data_layout(wav_path)

    assert layout.data_offset >= 44
    assert layout.data_bytes == 320
    assert layout.byte_rate == 32_000
    assert check_live_dictation_performance_goal.chunk_bytes_for_audio_ms(layout, 10.0) == 320
    assert (
        check_live_dictation_performance_goal.audio_payload_bytes_for_file_chunk(
            offset=0,
            chunk_size=layout.data_offset + 20,
            layout=layout,
        )
        == 20
    )


def test_goal_failures_accepts_battery_powersave_passing_run() -> None:
    failures = check_live_dictation_performance_goal.goal_failures(
        runs=(_run(),),
        environment={"power_source": "battery", "cpu_scaling_governor": "powersave", "platform_profile": "low-power"},
        require_battery_powersave=True,
    )

    assert failures == ()


def test_goal_failures_accepts_low_wer_short_quality_drift() -> None:
    failures = check_live_dictation_performance_goal.goal_failures(
        runs=(_run(reference_match=False, wer=0.05, cer=0.01),),
        environment={"power_source": "battery", "cpu_scaling_governor": "powersave", "platform_profile": "low-power"},
        require_battery_powersave=True,
    )

    assert failures == ()


def test_goal_failures_require_latency_rtf_power_and_short_quality() -> None:
    failures = check_live_dictation_performance_goal.goal_failures(
        runs=(
            _run(first_partial=None, rtf=0.8, max_lag=2.5, reference_match=False, wer=0.2),
            _run(name="librispeech_dummy_1272-128104-0004.wav", first_partial=2.2, reference_match=False),
        ),
        environment={"power_source": "ac", "cpu_scaling_governor": "performance", "platform_profile": "balanced"},
        require_battery_powersave=True,
    )

    assert any("power_source must be battery" in failure for failure in failures)
    assert any("power mode must be powersave" in failure for failure in failures)
    assert any("no non-empty transcript.delta" in failure for failure in failures)
    assert any("processing RTF 0.800 exceeds 0.750" in failure for failure in failures)
    assert any("max realtime lag 2.500s exceeds 2.000s" in failure for failure in failures)
    assert any("short-fixture WER 0.200 exceeds allowed 0.100" in failure for failure in failures)
    assert any("first non-empty partial latency 2.200s exceeds 2.000s" in failure for failure in failures)


def test_markdown_report_includes_user_facing_targets() -> None:
    report = check_live_dictation_performance_goal.LiveDictationGoalReport(
        backend="nemotron-cache-aware-live-dictation-goal",
        scenario="test scenario",
        model_path="model",
        targets=check_live_dictation_performance_goal.target_dict(),
        runs=(_run(),),
        environment={
            "power_source": "battery",
            "cpu_scaling_governor": "powersave",
            "platform_profile": "low-power",
            "onnxruntime_version": "test",
            "onnxruntime_available_providers": ["CPUExecutionProvider"],
            "python": "3.12",
            "platform": "Linux",
        },
        failures=(),
    )

    markdown = check_live_dictation_performance_goal.format_markdown_report(report)

    assert "first non-empty partial latency" in markdown
    assert "sustained processing RTF" in markdown
    assert "battery" in markdown
    assert "powersave" in markdown
    assert "canonical short fixture WER" in markdown
    assert "Ref match" in markdown


def _local_performance_model_path() -> Path:
    env_value = os.environ.get("NEMOTRON_TEST_RUNTIME_PATH")
    if env_value:
        return Path(env_value)
    quantized_runtime = Path(".tmp/nemotron-quant-dynamic-encoder-both-fresh")
    if quantized_runtime.is_dir():
        return quantized_runtime
    return Path(".tmp/nemotron-dual-export-fresh")


def _set_default_live_performance_env() -> None:
    os.environ.setdefault("PARAKEET_NEMOTRON_TORCH_NUM_THREADS", "1")
    os.environ.setdefault("PARAKEET_NEMOTRON_TORCH_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("PARAKEET_NEMOTRON_ORT_INTRA_OP_THREADS", "4")
    os.environ.setdefault("PARAKEET_NEMOTRON_ORT_INTER_OP_THREADS", "1")
    os.environ.setdefault("PARAKEET_NEMOTRON_ORT_EXECUTION_MODE", "sequential")
    os.environ.setdefault("PARAKEET_NEMOTRON_ORT_GRAPH_OPTIMIZATION", "all")


@pytest.mark.live_performance
def test_nemotron_live_dictation_battery_powersave_goal() -> None:
    model_path = _local_performance_model_path()
    if not model_path.is_dir():
        pytest.skip("set NEMOTRON_TEST_RUNTIME_PATH to a Nemotron runtime directory to run the performance gate")
    try:
        validate_nemotron_runtime_dir(model_path)
    except ModelInputError as exc:
        pytest.skip(f"invalid Nemotron runtime directory for live dictation performance gate: {exc}")

    _set_default_live_performance_env()
    report = check_live_dictation_performance_goal.run_live_dictation_goal(
        check_live_dictation_performance_goal.LiveDictationGoalConfig(
            model_path=model_path,
            audio_paths=check_live_dictation_performance_goal.DEFAULT_AUDIO_PATHS,
            require_battery_powersave=True,
        )
    )

    assert not report.failures, check_live_dictation_performance_goal.format_markdown_report(report)
