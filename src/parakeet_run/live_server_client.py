"""Reusable client and benchmark helpers for parakeet-server live WebSocket streaming."""

from __future__ import annotations

import json
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import ParseResult, urlencode, urlparse, urlunparse


@dataclass(frozen=True)
class LiveServerEvent:
    event: str
    received_ms: float
    text: str | None = None
    final: bool = False
    partial: bool | None = None
    detail: str | None = None
    raw_payload: dict[str, Any] | None = None


@dataclass(frozen=True)
class LiveServerSessionTrace:
    audio_path: str
    ws_url: str
    audio_seconds: float
    chunk_ms: int
    paced: bool
    connect_ms: float
    bytes_sent: int
    chunk_count: int
    last_chunk_sent_ms: float | None
    end_signal_sent_ms: float | None
    events: list[LiveServerEvent]

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_path": self.audio_path,
            "ws_url": self.ws_url,
            "audio_seconds": self.audio_seconds,
            "chunk_ms": self.chunk_ms,
            "paced": self.paced,
            "connect_ms": self.connect_ms,
            "bytes_sent": self.bytes_sent,
            "chunk_count": self.chunk_count,
            "last_chunk_sent_ms": self.last_chunk_sent_ms,
            "end_signal_sent_ms": self.end_signal_sent_ms,
            "events": [asdict(item) for item in self.events],
        }


@dataclass(frozen=True)
class LiveServerBenchmarkResult:
    fixture: str
    run_index: int
    ws_url: str
    status: str
    status_detail: str | None
    audio_seconds: float
    chunk_ms: int
    paced: bool
    connect_ms: float | None
    ttft_ms: float | None
    final_latency_ms: float | None
    last_block_to_final_ms: float | None
    last_chunk_sent_to_final_ms: float | None
    end_signal_to_final_ms: float | None
    event_count: int
    delta_count: int
    completed_text_chars: int
    final_text: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LiveServerBenchmarkSummary:
    fixture: str
    runs: int
    ok_runs: int
    error_runs: int
    ttft_ms_p50: float | None
    ttft_ms_p95: float | None
    ttft_ms_min: float | None
    ttft_ms_max: float | None
    final_latency_ms_p50: float | None
    final_latency_ms_p95: float | None
    final_latency_ms_min: float | None
    final_latency_ms_max: float | None
    last_block_to_final_ms_p50: float | None
    last_block_to_final_ms_p95: float | None
    last_block_to_final_ms_min: float | None
    last_block_to_final_ms_max: float | None
    last_chunk_sent_to_final_ms_p50: float | None
    last_chunk_sent_to_final_ms_p95: float | None
    last_chunk_sent_to_final_ms_min: float | None
    last_chunk_sent_to_final_ms_max: float | None
    end_signal_to_final_ms_p50: float | None
    end_signal_to_final_ms_p95: float | None
    end_signal_to_final_ms_min: float | None
    end_signal_to_final_ms_max: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


connect = None


class LiveServerClientError(RuntimeError):
    """Raised when the live server sends an error event or an invalid response."""


class LiveServerClient:
    """Small synchronous client for ``/ws/live-transcriptions``."""

    def __init__(
        self,
        *,
        server_url: str,
        websocket_path: str = "/ws/live-transcriptions",
        open_timeout_s: float = 15.0,
        receive_poll_timeout_s: float = 0.05,
        receive_final_timeout_s: float = 120.0,
    ) -> None:
        self.server_url = server_url
        self.websocket_path = websocket_path
        self.open_timeout_s = open_timeout_s
        self.receive_poll_timeout_s = receive_poll_timeout_s
        self.receive_final_timeout_s = receive_final_timeout_s

    def websocket_url(self, *, query: dict[str, str] | None = None) -> str:
        parsed = urlparse(self.server_url)
        scheme = parsed.scheme.lower()
        if scheme in {"ws", "wss"}:
            base = parsed
        elif scheme == "http":
            base = parsed._replace(scheme="ws")
        elif scheme == "https":
            base = parsed._replace(scheme="wss")
        elif scheme == "":
            base = ParseResult(scheme="ws", netloc=parsed.path, path="", params="", query="", fragment="")
        else:
            raise ValueError(f"unsupported server URL scheme: {parsed.scheme}")
        path = self.websocket_path if self.websocket_path.startswith("/") else f"/{self.websocket_path}"
        full_query = urlencode(query or {})
        return urlunparse(base._replace(path=path, query=full_query, params="", fragment=""))

    def stream_file(
        self,
        *,
        audio_path: Path,
        chunk_ms: int = 100,
        paced: bool = True,
        mode: str | None = None,
    ) -> LiveServerSessionTrace:
        wav_bytes, audio_seconds, sample_rate, channels, sample_width = load_wav_bytes(audio_path)
        chunks = chunk_stream_bytes(
            wav_bytes,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            chunk_ms=chunk_ms,
        )
        ws_url = self.websocket_url(query={"mode": mode} if mode else None)
        session_started = time.perf_counter()
        connect_started = session_started
        events: list[LiveServerEvent] = []
        bytes_sent = 0
        last_chunk_sent_at: float | None = None
        end_signal_sent_at: float | None = None
        from parakeet_run.optional_deps import require_websockets_sync_client

        connector = connect or require_websockets_sync_client(purpose="Live server WebSocket benchmarking")
        with connector(ws_url, open_timeout=self.open_timeout_s, max_size=None) as websocket:
            connected_at = time.perf_counter()
            logical_elapsed = 0.0
            for index, (chunk, payload_seconds) in enumerate(chunks, start=1):
                if paced and index > 1:
                    logical_elapsed += chunks[index - 2][1]
                    target = connected_at + logical_elapsed
                    self._drain_events_until(
                        websocket,
                        target_time=target,
                        session_started=session_started,
                        events=events,
                    )
                websocket.send(chunk)
                bytes_sent += len(chunk)
                last_chunk_sent_at = time.perf_counter()
                self._drain_available_events(websocket, session_started=session_started, events=events)
                if payload_seconds <= 0:
                    continue
            websocket.send("end")
            end_signal_sent_at = time.perf_counter()
            self._receive_until_final(websocket, session_started=session_started, events=events)
        return LiveServerSessionTrace(
            audio_path=str(audio_path),
            ws_url=ws_url,
            audio_seconds=audio_seconds,
            chunk_ms=chunk_ms,
            paced=paced,
            connect_ms=1000.0 * (connected_at - connect_started),
            bytes_sent=bytes_sent,
            chunk_count=len(chunks),
            last_chunk_sent_ms=(
                1000.0 * (last_chunk_sent_at - session_started) if last_chunk_sent_at is not None else None
            ),
            end_signal_sent_ms=(
                1000.0 * (end_signal_sent_at - session_started) if end_signal_sent_at is not None else None
            ),
            events=events,
        )

    def _drain_events_until(
        self, websocket, *, target_time: float, session_started: float, events: list[LiveServerEvent]
    ) -> None:
        while True:
            remaining = target_time - time.perf_counter()
            if remaining <= 0:
                return
            timeout = min(self.receive_poll_timeout_s, remaining)
            event = self._recv_event(websocket, timeout=timeout, session_started=session_started)
            if event is None:
                continue
            events.append(event)

    def _drain_available_events(self, websocket, *, session_started: float, events: list[LiveServerEvent]) -> None:
        while True:
            event = self._recv_event(websocket, timeout=0.0, session_started=session_started)
            if event is None:
                return
            events.append(event)

    def _receive_until_final(self, websocket, *, session_started: float, events: list[LiveServerEvent]) -> None:
        while True:
            event = self._recv_event(
                websocket,
                timeout=self.receive_final_timeout_s,
                session_started=session_started,
            )
            if event is None:
                raise TimeoutError("timed out waiting for final transcript event")
            events.append(event)
            if event.final:
                return

    def _recv_event(self, websocket, *, timeout: float, session_started: float) -> LiveServerEvent | None:
        try:
            message = websocket.recv(timeout=timeout)
        except TimeoutError:
            return None
        if isinstance(message, bytes):
            raise LiveServerClientError("expected text JSON event from live server, got binary frame")
        payload = json.loads(message)
        event = LiveServerEvent(
            event=str(payload.get("event", "")),
            received_ms=1000.0 * (time.perf_counter() - session_started),
            text=(str(payload["text"]) if payload.get("text") is not None else None),
            final=bool(payload.get("final", False)),
            partial=(bool(payload["partial"]) if payload.get("partial") is not None else None),
            detail=(str(payload["detail"]) if payload.get("detail") is not None else None),
            raw_payload=payload,
        )
        if event.event == "transcript.error":
            raise LiveServerClientError(event.detail or "live server returned transcript.error")
        return event


def load_wav_bytes(path: Path) -> tuple[bytes, float, int, int, int]:
    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.getnframes()
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
    return path.read_bytes(), frames / float(sample_rate), sample_rate, channels, sample_width


def chunk_stream_bytes(
    wav_bytes: bytes,
    *,
    sample_rate: int,
    channels: int,
    sample_width: int,
    chunk_ms: int,
) -> list[tuple[bytes, float]]:
    if len(wav_bytes) < 44:
        raise ValueError("expected a PCM WAV with at least a 44-byte header")
    header = wav_bytes[:44]
    payload = wav_bytes[44:]
    block_align = channels * sample_width
    chunk_bytes = max(block_align, int(round(sample_rate * block_align * (chunk_ms / 1000.0))))
    chunk_bytes -= chunk_bytes % block_align
    if chunk_bytes <= 0:
        chunk_bytes = block_align
    chunks: list[tuple[bytes, float]] = []
    offset = 0
    first = True
    while offset < len(payload):
        piece = payload[offset : offset + chunk_bytes]
        payload_seconds = len(piece) / float(sample_rate * block_align)
        chunks.append(((header + piece) if first else piece, payload_seconds))
        first = False
        offset += len(piece)
    if not chunks:
        chunks.append((header, 0.0))
    return chunks


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize_live_benchmark_results(results: list[LiveServerBenchmarkResult]) -> list[LiveServerBenchmarkSummary]:
    grouped: dict[str, list[LiveServerBenchmarkResult]] = {}
    for item in results:
        grouped.setdefault(item.fixture, []).append(item)
    summaries: list[LiveServerBenchmarkSummary] = []
    for fixture, fixture_results in grouped.items():
        ttft_values = [item.ttft_ms for item in fixture_results if item.ttft_ms is not None]
        final_values = [item.final_latency_ms for item in fixture_results if item.final_latency_ms is not None]
        last_block_values = [
            item.last_block_to_final_ms for item in fixture_results if item.last_block_to_final_ms is not None
        ]
        last_chunk_values = [
            item.last_chunk_sent_to_final_ms for item in fixture_results if item.last_chunk_sent_to_final_ms is not None
        ]
        end_signal_values = [
            item.end_signal_to_final_ms for item in fixture_results if item.end_signal_to_final_ms is not None
        ]
        ok_runs = sum(1 for item in fixture_results if item.status == "ok")
        summaries.append(
            LiveServerBenchmarkSummary(
                fixture=fixture,
                runs=len(fixture_results),
                ok_runs=ok_runs,
                error_runs=len(fixture_results) - ok_runs,
                ttft_ms_p50=_percentile(ttft_values, 0.50),
                ttft_ms_p95=_percentile(ttft_values, 0.95),
                ttft_ms_min=min(ttft_values) if ttft_values else None,
                ttft_ms_max=max(ttft_values) if ttft_values else None,
                final_latency_ms_p50=_percentile(final_values, 0.50),
                final_latency_ms_p95=_percentile(final_values, 0.95),
                final_latency_ms_min=min(final_values) if final_values else None,
                final_latency_ms_max=max(final_values) if final_values else None,
                last_block_to_final_ms_p50=_percentile(last_block_values, 0.50),
                last_block_to_final_ms_p95=_percentile(last_block_values, 0.95),
                last_block_to_final_ms_min=min(last_block_values) if last_block_values else None,
                last_block_to_final_ms_max=max(last_block_values) if last_block_values else None,
                last_chunk_sent_to_final_ms_p50=_percentile(last_chunk_values, 0.50),
                last_chunk_sent_to_final_ms_p95=_percentile(last_chunk_values, 0.95),
                last_chunk_sent_to_final_ms_min=min(last_chunk_values) if last_chunk_values else None,
                last_chunk_sent_to_final_ms_max=max(last_chunk_values) if last_chunk_values else None,
                end_signal_to_final_ms_p50=_percentile(end_signal_values, 0.50),
                end_signal_to_final_ms_p95=_percentile(end_signal_values, 0.95),
                end_signal_to_final_ms_min=min(end_signal_values) if end_signal_values else None,
                end_signal_to_final_ms_max=max(end_signal_values) if end_signal_values else None,
            )
        )
    return sorted(summaries, key=lambda item: item.fixture)


def benchmark_live_file(
    *,
    client: LiveServerClient,
    audio_path: Path,
    chunk_ms: int = 100,
    paced: bool = True,
    mode: str | None = None,
    run_index: int = 1,
) -> LiveServerBenchmarkResult:
    try:
        trace = client.stream_file(audio_path=audio_path, chunk_ms=chunk_ms, paced=paced, mode=mode)
    except Exception as exc:
        return LiveServerBenchmarkResult(
            fixture=str(audio_path),
            run_index=run_index,
            ws_url=client.websocket_url(query={"mode": mode} if mode else None),
            status="error",
            status_detail=str(exc),
            audio_seconds=0.0,
            chunk_ms=chunk_ms,
            paced=paced,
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
        )

    first_event = trace.events[0] if trace.events else None
    final_event = next((item for item in reversed(trace.events) if item.final), None)
    delta_count = sum(1 for item in trace.events if item.event == "transcript.delta")
    final_text = final_event.text if final_event is not None else None
    final_latency_ms = final_event.received_ms if final_event is not None else None
    last_block_to_final_ms = None
    last_chunk_sent_to_final_ms = None
    end_signal_to_final_ms = None
    if final_event is not None and trace.last_chunk_sent_ms is not None:
        last_block_to_final_ms = final_event.received_ms - trace.last_chunk_sent_ms
        last_chunk_sent_to_final_ms = last_block_to_final_ms
    if final_event is not None and trace.end_signal_sent_ms is not None:
        end_signal_to_final_ms = final_event.received_ms - trace.end_signal_sent_ms
    status = "ok" if final_event is not None else "incomplete"
    status_detail = None if final_event is not None else "final transcript event not received"
    return LiveServerBenchmarkResult(
        fixture=trace.audio_path,
        run_index=run_index,
        ws_url=trace.ws_url,
        status=status,
        status_detail=status_detail,
        audio_seconds=trace.audio_seconds,
        chunk_ms=trace.chunk_ms,
        paced=trace.paced,
        connect_ms=trace.connect_ms,
        ttft_ms=(first_event.received_ms if first_event is not None else None),
        final_latency_ms=final_latency_ms,
        last_block_to_final_ms=last_block_to_final_ms,
        last_chunk_sent_to_final_ms=last_chunk_sent_to_final_ms,
        end_signal_to_final_ms=end_signal_to_final_ms,
        event_count=len(trace.events),
        delta_count=delta_count,
        completed_text_chars=len(final_text) if final_text is not None else 0,
        final_text=final_text,
    )
