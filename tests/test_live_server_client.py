from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

import parakeet_run.cli_live_benchmark as cli_live_benchmark
import parakeet_run.live_server_client as live_client_module
from parakeet_run.live_server_client import (
    LiveServerBenchmarkResult,
    LiveServerClient,
    LiveServerEvent,
    LiveServerSessionTrace,
    benchmark_live_file,
    summarize_live_benchmark_results,
)

runner = CliRunner()


def _write_wav(path: Path, *, duration_seconds: float = 0.2, sample_rate: int = 16_000) -> None:
    frame_count = int(duration_seconds * sample_rate)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frame_count)


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent_messages: list[bytes | str] = []
        self._recv_queue: list[str] = []
        self._audio_send_count = 0

    def send(self, message: bytes | str) -> None:
        self.sent_messages.append(message)
        if isinstance(message, bytes):
            self._audio_send_count += 1
            if self._audio_send_count == 1:
                self._recv_queue.append(
                    json.dumps({"event": "transcript.delta", "text": "bonjour", "final": False, "partial": True})
                )
        elif message == "end":
            self._recv_queue.append(
                json.dumps({"event": "transcript.completed", "text": "bonjour final", "final": True})
            )

    def recv(self, timeout: float | None = None):
        del timeout
        if self._recv_queue:
            return self._recv_queue.pop(0)
        raise TimeoutError


class _FakeConnectContext:
    def __init__(self, websocket: _FakeWebSocket, *, observed: dict[str, object], url: str) -> None:
        self.websocket = websocket
        observed["url"] = url

    def __enter__(self) -> _FakeWebSocket:
        return self.websocket

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_live_server_client_converts_http_base_url_to_websocket_url() -> None:
    client = LiveServerClient(server_url="http://127.0.0.1:9000")

    assert client.websocket_url() == "ws://127.0.0.1:9000/ws/live-transcriptions"
    assert client.websocket_url(query={"mode": "mic"}) == "ws://127.0.0.1:9000/ws/live-transcriptions?mode=mic"


def test_live_server_client_stream_file_collects_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio_path = tmp_path / "sample.wav"
    _write_wav(audio_path, duration_seconds=0.2)
    observed: dict[str, object] = {}
    websocket = _FakeWebSocket()

    def fake_connect(url: str, open_timeout: float, max_size=None):
        observed["open_timeout"] = open_timeout
        observed["max_size"] = max_size
        return _FakeConnectContext(websocket, observed=observed, url=url)

    monkeypatch.setattr(live_client_module, "connect", fake_connect)
    client = LiveServerClient(server_url="http://localhost:8000", receive_poll_timeout_s=0.001)

    trace = client.stream_file(audio_path=audio_path, chunk_ms=100, paced=False)

    assert observed["url"] == "ws://localhost:8000/ws/live-transcriptions"
    assert trace.chunk_count == 2
    assert trace.bytes_sent == sum(len(item) for item in websocket.sent_messages if isinstance(item, bytes))
    assert [item.event for item in trace.events] == ["transcript.delta", "transcript.completed"]
    assert trace.events[-1].text == "bonjour final"
    assert trace.last_chunk_sent_ms is not None
    assert trace.end_signal_sent_ms is not None
    assert websocket.sent_messages[-1] == "end"


def test_benchmark_live_file_computes_ttft_and_last_block_latency() -> None:
    client = LiveServerClient(server_url="http://localhost:8000")
    trace = LiveServerSessionTrace(
        audio_path="fixture.wav",
        ws_url="ws://localhost:8000/ws/live-transcriptions",
        audio_seconds=1.0,
        chunk_ms=100,
        paced=True,
        connect_ms=12.5,
        bytes_sent=1234,
        chunk_count=3,
        last_chunk_sent_ms=640.0,
        end_signal_sent_ms=645.0,
        events=[
            LiveServerEvent(event="transcript.delta", received_ms=180.0, text="hello", partial=True),
            LiveServerEvent(event="transcript.completed", received_ms=910.0, text="hello world", final=True),
        ],
    )
    client.stream_file = lambda **kwargs: trace  # type: ignore[method-assign]

    result = benchmark_live_file(client=client, audio_path=Path("fixture.wav"), chunk_ms=100, paced=True)

    assert result.status == "ok"
    assert result.connect_ms == 12.5
    assert result.ttft_ms == 180.0
    assert result.final_latency_ms == 910.0
    assert result.last_block_to_final_ms == 270.0
    assert result.last_chunk_sent_to_final_ms == 270.0
    assert result.end_signal_to_final_ms == 265.0
    assert result.delta_count == 1
    assert result.completed_text_chars == len("hello world")


def test_summarize_live_benchmark_results_computes_percentiles() -> None:
    summaries = summarize_live_benchmark_results(
        [
            LiveServerBenchmarkResult(
                fixture="fixture.wav",
                run_index=1,
                ws_url="ws://localhost:8000/ws/live-transcriptions",
                status="ok",
                status_detail=None,
                audio_seconds=1.0,
                chunk_ms=100,
                paced=True,
                connect_ms=10.0,
                ttft_ms=100.0,
                final_latency_ms=800.0,
                last_block_to_final_ms=200.0,
                last_chunk_sent_to_final_ms=200.0,
                end_signal_to_final_ms=150.0,
                event_count=2,
                delta_count=1,
                completed_text_chars=10,
                final_text="a",
            ),
            LiveServerBenchmarkResult(
                fixture="fixture.wav",
                run_index=2,
                ws_url="ws://localhost:8000/ws/live-transcriptions",
                status="ok",
                status_detail=None,
                audio_seconds=1.0,
                chunk_ms=100,
                paced=True,
                connect_ms=11.0,
                ttft_ms=200.0,
                final_latency_ms=900.0,
                last_block_to_final_ms=300.0,
                last_chunk_sent_to_final_ms=300.0,
                end_signal_to_final_ms=250.0,
                event_count=2,
                delta_count=1,
                completed_text_chars=10,
                final_text="b",
            ),
            LiveServerBenchmarkResult(
                fixture="fixture.wav",
                run_index=3,
                ws_url="ws://localhost:8000/ws/live-transcriptions",
                status="error",
                status_detail="boom",
                audio_seconds=0.0,
                chunk_ms=100,
                paced=True,
                connect_ms=None,
                ttft_ms=None,
                final_latency_ms=None,
                last_block_to_final_ms=None,
                last_chunk_sent_to_final_ms=None,
                end_signal_to_final_ms=None,
                event_count=0,
                delta_count=0,
                completed_text_chars=0,
                final_text=None,
            ),
        ]
    )

    assert len(summaries) == 1
    summary = summaries[0]
    assert summary.runs == 3
    assert summary.ok_runs == 2
    assert summary.error_runs == 1
    assert summary.ttft_ms_p50 == 150.0
    assert summary.ttft_ms_p95 == 195.0
    assert summary.final_latency_ms_p50 == 850.0
    assert summary.last_block_to_final_ms_p50 == 250.0
    assert summary.last_chunk_sent_to_final_ms_p50 == 250.0
    assert summary.end_signal_to_final_ms_p50 == 200.0


def test_live_benchmark_cli_prints_table_and_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio_path = tmp_path / "fixture.wav"
    audio_path.write_bytes(b"RIFF")
    output_json = tmp_path / "report.json"

    def fake_benchmark_live_file(*, client, audio_path: Path, chunk_ms: int, paced: bool, run_index: int):
        del client
        return LiveServerBenchmarkResult(
            fixture=str(audio_path),
            run_index=run_index,
            ws_url="ws://localhost:8000/ws/live-transcriptions",
            status="ok",
            status_detail=None,
            audio_seconds=1.0,
            chunk_ms=chunk_ms,
            paced=paced,
            connect_ms=10.0,
            ttft_ms=111.0 + run_index,
            final_latency_ms=777.0 + run_index,
            last_block_to_final_ms=222.0 + run_index,
            last_chunk_sent_to_final_ms=222.0 + run_index,
            end_signal_to_final_ms=111.0 + run_index,
            event_count=2,
            delta_count=1,
            completed_text_chars=12,
            final_text="hello world",
        )

    monkeypatch.setattr(cli_live_benchmark, "benchmark_live_file", fake_benchmark_live_file)
    monkeypatch.setattr(cli_live_benchmark, "detect_power_status", lambda: {"power_source": "ac"})
    monkeypatch.setattr(
        cli_live_benchmark,
        "detect_system_power_context",
        lambda: {"cpu_scaling_governor": "performance", "platform_profile": "performance"},
    )

    result = runner.invoke(
        cli_live_benchmark.app,
        [
            "--fixture",
            str(audio_path),
            "--server",
            "http://localhost:8000",
            "--output-json",
            str(output_json),
            "--runs",
            "2",
        ],
    )

    assert result.exit_code == 0
    assert "Fixture" in result.output
    assert "Run" in result.output
    assert "TTFT p50" in result.output
    assert "Last chunk→final ms" in result.output
    assert "End signal→final p95" in result.output
    payload = json.loads(output_json.read_text(encoding="utf-8"))
    assert payload["server"] == "http://localhost:8000"
    assert payload["runs"] == 2
    assert len(payload["results"]) == 2
    assert payload["results"][0]["run_index"] == 1
    assert payload["results"][1]["run_index"] == 2
    assert payload["results"][0]["end_signal_to_final_ms"] == 112.0
    assert payload["summaries"][0]["ttft_ms_p50"] == 112.5
    assert payload["summaries"][0]["end_signal_to_final_ms_p50"] == 112.5
