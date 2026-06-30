from __future__ import annotations

import importlib.util
import sys
import wave
from pathlib import Path

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "calibrate_nemotron_dictation_ux.py"
SPEC = importlib.util.spec_from_file_location("calibrate_nemotron_dictation_ux", TOOL_PATH)
calibrate_nemotron_dictation_ux = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = calibrate_nemotron_dictation_ux
assert SPEC.loader is not None
SPEC.loader.exec_module(calibrate_nemotron_dictation_ux)


def _write_pcm_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 160)


def test_wav_data_layout_maps_file_chunks_to_audio_clock(tmp_path: Path) -> None:
    wav_path = tmp_path / "audio.wav"
    _write_pcm_wav(wav_path)

    layout = calibrate_nemotron_dictation_ux.wav_data_layout(wav_path)

    assert layout.data_offset >= 44
    assert layout.data_bytes == 320
    assert layout.byte_rate == 32_000
    assert calibrate_nemotron_dictation_ux.chunk_bytes_for_audio_ms(layout, 10.0) == 320
    assert (
        calibrate_nemotron_dictation_ux.audio_payload_bytes_for_file_chunk(
            offset=0,
            chunk_size=layout.data_offset + 20,
            layout=layout,
        )
        == 20
    )


def test_markdown_report_includes_ux_metrics_and_power_metadata() -> None:
    event = calibrate_nemotron_dictation_ux.DictationEventObservation(
        event="transcript.delta",
        wall_seconds=0.5,
        audio_clock_seconds=0.25,
        text_chars=5,
        final=False,
    )
    run = calibrate_nemotron_dictation_ux.DictationUxRun(
        input="audio.wav",
        mode="exact-cpu",
        exactness="exact",
        audio_duration_seconds=1.0,
        paced=True,
        chunk_ms=250.0,
        chunk_bytes=8000,
        feed_chunks=4,
        delta_events=1,
        first_delta_wall_seconds=0.5,
        first_nonempty_delta_wall_seconds=0.5,
        completed_wall_seconds=1.1,
        processing_wall_seconds=0.4,
        realtime_factor_processing=0.4,
        speedup_needed_for_rtf_0_25=1.6,
        max_realtime_lag_seconds=0.1,
        final_realtime_lag_seconds=0.1,
        late_feed_chunks=0,
        process_cpu_seconds=0.3,
        process_cpu_to_wall_ratio=0.27,
        max_rss_mb=512.0,
        loadavg_start=(1.0, 2.0, 3.0),
        loadavg_end=(1.1, 2.1, 3.1),
        transcript="hello",
        transcript_chars=5,
        normalized_reference_match=True,
        wer=0.0,
        cer=0.0,
        events=(event,),
    )
    report = calibrate_nemotron_dictation_ux.DictationUxReport(
        backend="nemotron-direct-dictation-ux",
        scenario="test scenario",
        model_path="model",
        practical_target_rtf=0.25,
        runs=(run,),
        summaries=calibrate_nemotron_dictation_ux.summarize_runs((run,)),
        environment={
            "power_source": "ac",
            "cpu_scaling_governor": "performance",
            "platform_profile": "balanced",
            "onnxruntime_version": "test",
            "nemotron_torch_num_threads_env": None,
            "nemotron_torch_num_interop_threads_env": None,
            "python": "3.12",
            "platform": "Linux",
        },
    )

    markdown = calibrate_nemotron_dictation_ux.format_markdown_report(report)

    assert "first non-empty delta" in markdown.lower()
    assert "Max lag" in markdown
    assert "power_source" in markdown
    assert "exact-cpu" in markdown
    assert "hello" in markdown
