from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

import parakeet_run.cli_live_compare_presets as cli_compare
import parakeet_run.live_preset_compare as compare_module
from parakeet_run.config import ModelFamily, Preset
from parakeet_run.live_preset_compare import (
    PresetComparisonResult,
    build_server_command,
    compare_presets,
    resolve_model_family_for_path,
)
from parakeet_run.live_server_client import LiveServerBenchmarkResult, LiveServerBenchmarkSummary

runner = CliRunner()


def test_build_server_command_enables_preset_bound_server() -> None:
    command = build_server_command(
        model_path=Path("model"),
        model_family=ModelFamily.nemotron_streaming,
        preset=Preset.live_best,
        host="127.0.0.1",
        port=8765,
        warmup=True,
        enable_overlapping_window_streaming=True,
        log_level="warning",
    )

    assert command[:3] == [compare_module.sys.executable, "-m", "parakeet_run._server_entry"]
    assert "--preset" in command
    assert "live-best" in command
    assert "--model-family" in command
    assert "nemotron-streaming" in command
    assert "--warmup" in command
    assert "--enable-overlapping-window-streaming" in command


def test_compare_presets_orchestrates_one_server_per_preset(tmp_path: Path, monkeypatch) -> None:
    starts: list[str] = []
    stops: list[str] = []
    benchmark_calls: list[tuple[str, str, int]] = []
    progress_messages: list[str] = []
    port_iter = iter([9001, 9002])

    class FakeManagedPresetServer:
        def __init__(
            self,
            *,
            model_path,
            model_family,
            preset,
            host,
            port,
            warmup,
            enable_overlapping_window_streaming,
            log_dir,
            log_level,
        ):
            del model_path, host, warmup, enable_overlapping_window_streaming, log_dir, log_level
            assert model_family is ModelFamily.nemotron_streaming
            self.preset = preset
            self.port = port
            self.log_path = tmp_path / f"{preset.value}.log"
            self.server_url = f"http://127.0.0.1:{port}"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            stops.append(self.preset.value)

        def start(self, *, startup_timeout_s: float = 180.0, poll_interval_s: float = 0.2) -> float:
            del startup_timeout_s, poll_interval_s
            starts.append(self.preset.value)
            return 123.0

    def fake_benchmark_live_file(*, client, audio_path: Path, chunk_ms: int, paced: bool, run_index: int):
        benchmark_calls.append((client.server_url, audio_path.name, run_index))
        return LiveServerBenchmarkResult(
            fixture=str(audio_path),
            run_index=run_index,
            ws_url=f"ws://{client.server_url.removeprefix('http://')}/ws/live-transcriptions",
            status="ok",
            status_detail=None,
            audio_seconds=1.0,
            chunk_ms=chunk_ms,
            paced=paced,
            connect_ms=3.0,
            ttft_ms=100.0 + run_index,
            final_latency_ms=200.0 + run_index,
            last_block_to_final_ms=50.0 + run_index,
            last_chunk_sent_to_final_ms=50.0 + run_index,
            end_signal_to_final_ms=25.0 + run_index,
            event_count=2,
            delta_count=1,
            completed_text_chars=5,
            final_text="hello",
        )

    monkeypatch.setattr(compare_module, "ManagedPresetServer", FakeManagedPresetServer)
    monkeypatch.setattr(compare_module, "find_available_port", lambda host: next(port_iter))
    monkeypatch.setattr(compare_module, "benchmark_live_file", fake_benchmark_live_file)
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "nemotron-runtime-manifest.json").write_text("{}", encoding="utf-8")

    results = compare_presets(
        model_path=model_path,
        presets=[Preset.live_safe, Preset.live_best],
        fixtures=[tmp_path / "a.wav"],
        runs=2,
        progress_callback=progress_messages.append,
    )

    assert starts == ["live-safe", "live-best"]
    assert stops == ["live-safe", "live-best"]
    assert [item.preset for item in results] == ["live-safe", "live-best"]
    assert len(results[0].results) == 2
    assert any("starting preset=live-safe" in item for item in progress_messages)
    assert any("ready preset=live-best" in item for item in progress_messages)
    assert any("[4/4] done preset=live-best" in item for item in progress_messages)
    assert benchmark_calls == [
        ("http://127.0.0.1:9001", "a.wav", 1),
        ("http://127.0.0.1:9001", "a.wav", 2),
        ("http://127.0.0.1:9002", "a.wav", 1),
        ("http://127.0.0.1:9002", "a.wav", 2),
    ]


def test_resolve_model_family_for_path_detects_nemotron_manifest(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "nemotron-runtime-manifest.json").write_text("{}", encoding="utf-8")

    assert resolve_model_family_for_path(model_path) is ModelFamily.nemotron_streaming


def test_live_compare_cli_prints_summary_and_json(tmp_path: Path, monkeypatch) -> None:
    output_json = tmp_path / "compare.json"
    fixture = tmp_path / "fixture.wav"
    fixture.write_bytes(b"RIFF")
    model_path = tmp_path / "model"
    model_path.mkdir()

    fake_result = PresetComparisonResult(
        preset="live-best",
        server_url="http://127.0.0.1:9001",
        startup_ms=500.0,
        status="ok",
        status_detail=None,
        log_path=str(tmp_path / "live-best.log"),
        results=[],
        summaries=[
            LiveServerBenchmarkSummary(
                fixture=str(fixture),
                runs=3,
                ok_runs=3,
                error_runs=0,
                ttft_ms_p50=100.0,
                ttft_ms_p95=120.0,
                ttft_ms_min=90.0,
                ttft_ms_max=130.0,
                final_latency_ms_p50=800.0,
                final_latency_ms_p95=900.0,
                final_latency_ms_min=780.0,
                final_latency_ms_max=910.0,
                last_block_to_final_ms_p50=200.0,
                last_block_to_final_ms_p95=250.0,
                last_block_to_final_ms_min=180.0,
                last_block_to_final_ms_max=260.0,
                last_chunk_sent_to_final_ms_p50=200.0,
                last_chunk_sent_to_final_ms_p95=250.0,
                last_chunk_sent_to_final_ms_min=180.0,
                last_chunk_sent_to_final_ms_max=260.0,
                end_signal_to_final_ms_p50=100.0,
                end_signal_to_final_ms_p95=120.0,
                end_signal_to_final_ms_min=90.0,
                end_signal_to_final_ms_max=130.0,
            )
        ],
    )

    observed: dict[str, object] = {}

    def fake_compare_presets(**kwargs):
        progress_callback = kwargs.pop("progress_callback")
        progress_callback("[1/1] starting preset=live-best host=127.0.0.1 port=9001")
        progress_callback("[1/1] ready preset=live-best startup_ms=500.0")
        observed.update(kwargs)
        return [fake_result]

    monkeypatch.setattr(cli_compare, "compare_presets", fake_compare_presets)
    monkeypatch.setattr(cli_compare, "detect_power_status", lambda: {"power_source": "ac"})
    monkeypatch.setattr(
        cli_compare,
        "detect_system_power_context",
        lambda: {"cpu_scaling_governor": "performance", "platform_profile": "performance"},
    )

    result = runner.invoke(
        cli_compare.app,
        [
            "--model-path",
            str(model_path),
            "--preset",
            "live-best",
            "--fixture",
            str(fixture),
            "--runs",
            "3",
            "--output-json",
            str(output_json),
        ],
    )

    assert result.exit_code == 0
    assert "starting preset=live-best" in result.stderr
    assert "ready preset=live-best" in result.stderr
    assert "Preset" in result.output
    assert "Startup ms" in result.output
    assert "Last chunk→final p50" in result.output
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["presets"] == ["live-best"]
    assert payload["comparisons"][0]["startup_ms"] == 500.0
    assert payload["comparisons"][0]["summaries"][0]["end_signal_to_final_ms_p50"] == 100.0
