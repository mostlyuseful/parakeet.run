"""Server transport handlers and related helpers."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from parakeet_run.audio import load_wav_info
from parakeet_run.batching import BatchQueueFullError, BatchTranscriptionQueue, Transcriber
from parakeet_run.config import ModelFamily
from parakeet_run.errors import AudioInputError, ParakeetRunError
from parakeet_run.onnx_backend import OnnxTranscription
from parakeet_run.server_config import ServerConfig
from parakeet_run.streaming import (
    LiveStreamingSession,
    OverlappingWindowStreamConfig,
    _WavStreamInspector,
    build_live_streaming_session,
)
from parakeet_run.vad import (
    BackendVadConfig,
    SileroVadStream,
    StreamingPcm16Preprocessor,
    get_silero_vad_model,
    trim_frame_history,
)

LOGGER = logging.getLogger("parakeet_run.server")
UPLOAD_CHUNK_BYTES = 1024 * 1024
STREAM_UPLOAD_MAX_BYTES = 512 * 1024 * 1024


async def _safe_close_websocket(websocket: WebSocket, *, code: int = 1000) -> None:
    try:
        await websocket.close(code=code)
    except (RuntimeError, AttributeError):
        # Starlette/uvicorn may already have observed a disconnect, or the underlying
        # websockets protocol may be half-initialized if the browser aborts during setup.
        pass


class BodyOnlyStreamingResponse(StreamingResponse):
    """StreamingResponse variant that avoids a concurrent receive() disconnect watcher."""

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[override]
        await self.stream_response(send)
        if self.background is not None:
            await self.background()


def resolve_websocket_streaming_config(
    config: ServerConfig,
    *,
    mode: str | None,
) -> OverlappingWindowStreamConfig:
    if mode != "mic":
        return config.overlapping_window_streaming
    return config.live_mic.apply_to_streaming(config.overlapping_window_streaming)


def make_streaming_wav_header(*, sample_rate: int = 16_000, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    block_align = channels * bits_per_sample // 8
    byte_rate = sample_rate * block_align
    header = bytearray(44)
    header[0:4] = b"RIFF"
    header[4:8] = (0xFFFFFFFF).to_bytes(4, "little")
    header[8:12] = b"WAVE"
    header[12:16] = b"fmt "
    header[16:20] = (16).to_bytes(4, "little")
    header[20:22] = (1).to_bytes(2, "little")
    header[22:24] = channels.to_bytes(2, "little")
    header[24:28] = sample_rate.to_bytes(4, "little")
    header[28:32] = byte_rate.to_bytes(4, "little")
    header[32:34] = block_align.to_bytes(2, "little")
    header[34:36] = bits_per_sample.to_bytes(2, "little")
    header[36:40] = b"data"
    header[40:44] = (0xFFFFFFFF).to_bytes(4, "little")
    return bytes(header)


def new_backend_vad_stream(config: BackendVadConfig) -> SileroVadStream:
    return SileroVadStream(model=get_silero_vad_model(), config=config)


def sse_event(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


def _log_websocket_transcript_payload(payload: dict[str, object], *, mode: str) -> None:
    if not LOGGER.isEnabledFor(logging.DEBUG):
        return
    event = payload.get("event")
    if event not in {"transcript.delta", "transcript.completed"}:
        return
    text = payload.get("text")
    if not isinstance(text, str):
        return
    LOGGER.debug(
        "ws send transcript event=%s mode=%s final=%s partial=%s chars=%s text=%r",
        event,
        mode,
        payload.get("final"),
        payload.get("partial"),
        len(text),
        text,
    )


async def save_upload_to_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "upload.wav").suffix or ".wav"
    temp = tempfile.NamedTemporaryFile(prefix="parakeet-upload-", suffix=suffix, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                temp.write(chunk)
        return temp_path
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _is_nemotron_pcm16_mono_16khz(path: Path) -> bool:
    try:
        info = load_wav_info(path)
    except AudioInputError:
        return False
    return info.sample_rate == 16_000 and info.channels == 1 and info.sample_width_bytes == 2


def normalize_upload_for_model_family(*, input_path: Path, model_family: ModelFamily) -> Path:
    """Return a runtime-compatible upload path, converting Nemotron uploads when needed."""

    if model_family is not ModelFamily.nemotron_streaming or _is_nemotron_pcm16_mono_16khz(input_path):
        return input_path

    temp = tempfile.NamedTemporaryFile(prefix="parakeet-upload-normalized-", suffix=".wav", delete=False)
    normalized_path = Path(temp.name)
    temp.close()
    try:
        subprocess.check_call(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(input_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-sample_fmt",
                "s16",
                "-f",
                "wav",
                str(normalized_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return normalized_path
    except FileNotFoundError as exc:
        normalized_path.unlink(missing_ok=True)
        raise AudioInputError("ffmpeg is required to normalize Nemotron uploads to 16-bit mono 16kHz WAV") from exc
    except subprocess.CalledProcessError as exc:
        normalized_path.unlink(missing_ok=True)
        raise AudioInputError("failed to normalize uploaded audio with ffmpeg for Nemotron runtime") from exc


async def save_request_stream_to_temp(
    request: Request,
    *,
    suffix: str = ".wav",
    max_bytes: int = STREAM_UPLOAD_MAX_BYTES,
) -> tuple[Path, int, int]:
    temp = tempfile.NamedTemporaryFile(prefix="parakeet-stream-", suffix=suffix, delete=False)
    temp_path = Path(temp.name)
    byte_count = 0
    chunk_count = 0
    try:
        with temp:
            async for chunk in request.stream():
                if not chunk:
                    continue
                byte_count += len(chunk)
                if byte_count > max_bytes:
                    raise AudioInputError(
                        f"streaming request exceeded maximum size of {max_bytes} bytes; "
                        "split long streams into smaller requests"
                    )
                chunk_count += 1
                temp.write(chunk)
        if byte_count == 0:
            raise AudioInputError("empty streaming request body; send a WAV byte stream")
        return temp_path, byte_count, chunk_count
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


async def build_coarse_streaming_response(
    *,
    request: Request,
    config: ServerConfig,
    transcriber: Transcriber,
) -> StreamingResponse:
    started = time.perf_counter()
    temp_path: Path | None = None
    try:
        temp_path, byte_count, chunk_count = await save_request_stream_to_temp(request)
        transcription = await run_in_threadpool(
            transcriber,
            input_path=str(temp_path),
            model_path=config.model_path,
            precision=config.precision,
            provider=config.provider,
        )
    except (ParakeetRunError, RuntimeError, ValueError) as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    LOGGER.info(
        "stream transcribed elapsed_ms=%.2f stream_bytes=%s stream_chunks=%s model_path=%s precision=%s "
        "requested_provider=%s execution_provider=%s fallback_used=%s fallback_reason=%s mode=%s",
        elapsed_ms,
        byte_count,
        chunk_count,
        transcription.model_path,
        transcription.precision.value,
        transcription.requested_provider.value,
        transcription.provider,
        transcription.fallback_used,
        transcription.fallback_reason,
        "coarse-eof",
    )

    async def events() -> AsyncIterator[str]:
        try:
            yield sse_event(
                "transcript.delta",
                {
                    "text": transcription.text,
                    "final": False,
                    "partial": False,
                    "note": "stateful partial decoding is unavailable; emitting a coarse final-text delta",
                },
            )
            yield sse_event("transcript.completed", {"text": transcription.text, "final": True})
        except asyncio.CancelledError:
            LOGGER.info("streaming transcription client disconnected")
            raise
        finally:
            temp_path.unlink(missing_ok=True)

    return StreamingResponse(events(), media_type="text/event-stream")


async def build_overlapping_window_streaming_response(
    *,
    request: Request,
    config: ServerConfig,
    transcriber: Transcriber,
) -> StreamingResponse:
    session = build_live_streaming_session(
        config=config,
        transcriber=transcriber,
        streaming_config=config.overlapping_window_streaming,
    )
    started = time.perf_counter()
    queue: asyncio.Queue[str | BaseException | object] = asyncio.Queue()
    sentinel = object()

    async def produce_events() -> None:
        final_transcription: OnnxTranscription | None = None
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                for event in await run_in_threadpool(session.feed, chunk):
                    await queue.put(sse_event(event.event, event.to_payload()))
            if session.stats.byte_count == 0:
                raise AudioInputError("empty streaming request body; send a WAV byte stream")
            completed = await run_in_threadpool(session.finalize)
            await queue.put(sse_event(completed.event, completed.to_payload()))
            final_transcription = OnnxTranscription(
                input=str(session.path),
                text=completed.text,
                model_path=config.model_path,
                precision=config.precision,
                provider="streaming-session",
                requested_provider=config.provider,
                available_providers=(),
                fallback_used=False,
                fallback_reason=None,
            )
        except asyncio.CancelledError:
            raise
        except (ParakeetRunError, RuntimeError, ValueError, AudioInputError) as exc:
            await queue.put(exc)
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            LOGGER.info(
                "stream transcribed elapsed_ms=%.2f stream_bytes=%s stream_chunks=%s model_path=%s precision=%s "
                "requested_provider=%s execution_provider=%s fallback_used=%s fallback_reason=%s mode=%s",
                elapsed_ms,
                session.stats.byte_count,
                session.stats.chunk_count,
                config.model_path,
                config.precision.value,
                config.provider.value,
                final_transcription.provider if final_transcription is not None else "streaming-session",
                final_transcription.fallback_used if final_transcription is not None else False,
                final_transcription.fallback_reason if final_transcription is not None else None,
                "overlapping-window",
            )
            session.close()
            await queue.put(sentinel)

    producer_task = asyncio.create_task(produce_events())

    async def events() -> AsyncIterator[str]:
        try:
            while True:
                item = await queue.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    yield sse_event("transcript.error", {"detail": str(item), "final": True})
                    break
                yield item
        except asyncio.CancelledError:
            LOGGER.info("streaming transcription client disconnected")
            producer_task.cancel()
            raise
        finally:
            await asyncio.gather(producer_task, return_exceptions=True)

    return BodyOnlyStreamingResponse(events(), media_type="text/event-stream")


class _BackendVadMicWebSocketRuntime:
    def __init__(self, *, websocket: WebSocket, config: ServerConfig, transcriber: Transcriber) -> None:
        self.websocket = websocket
        self.config = config
        self.transcriber = transcriber
        self.inspector = _WavStreamInspector()
        self.header_bytes = bytearray()
        self.payload_started = False
        self.payload_byte_count = 0
        self.stream_byte_count = 0
        self.stream_chunk_count = 0
        self.pre_roll_frames: list[bytes] = []
        self.streaming_config = resolve_websocket_streaming_config(config, mode=websocket.query_params.get("mode"))
        self.current_session: LiveStreamingSession | None = None
        self.final_transcription: OnnxTranscription | None = None
        self.started = time.perf_counter()
        self.backend_vad: SileroVadStream | None = None
        self.pcm_preprocessor = StreamingPcm16Preprocessor()

    async def initialize(self) -> None:
        self.backend_vad = await run_in_threadpool(new_backend_vad_stream, self.config.backend_vad)

    async def emit_session_events(self, chunk: bytes) -> None:
        if self.current_session is None or not chunk:
            return
        for event in await run_in_threadpool(self.current_session.feed, chunk):
            payload = {"event": event.event, **event.to_payload()}
            _log_websocket_transcript_payload(payload, mode="overlapping-window-websocket-mic-backend-vad")
            await self.websocket.send_json(payload)

    async def finalize_session(self) -> None:
        if self.current_session is None or self.backend_vad is None:
            return
        pending_bytes = self.backend_vad.pending_pcm_bytes
        if pending_bytes:
            await self.emit_session_events(pending_bytes)
        completed = await run_in_threadpool(self.current_session.finalize)
        self.final_transcription = OnnxTranscription(
            input=str(self.current_session.path),
            text=completed.text,
            model_path=self.config.model_path,
            precision=self.config.precision,
            provider="streaming-session",
            requested_provider=self.config.provider,
            available_providers=(),
            fallback_used=False,
            fallback_reason=None,
        )
        payload = {"event": completed.event, **completed.to_payload()}
        _log_websocket_transcript_payload(payload, mode="overlapping-window-websocket-mic-backend-vad")
        await self.websocket.send_json(payload)
        self.current_session.close()
        self.current_session = None

    async def handle_binary_chunk(self, binary_chunk: bytes) -> None:
        if self.backend_vad is None:
            raise RuntimeError("backend VAD microphone runtime was not initialized")
        if not binary_chunk:
            return
        payload_chunk = self._extract_payload_chunk(binary_chunk)
        if payload_chunk is None:
            return
        self.payload_byte_count += len(payload_chunk)
        preprocessed_chunk = self.pcm_preprocessor.process_pcm16le(payload_chunk)
        if not preprocessed_chunk:
            return
        for frame in self.backend_vad.feed_pcm16le(preprocessed_chunk):
            await self._handle_vad_frame(frame.frame_bytes, frame.speech_started, frame.speech_ended)

    async def _handle_vad_frame(self, frame_bytes: bytes, speech_started: bool, speech_ended: bool) -> None:
        if self.current_session is None:
            self.pre_roll_frames.append(frame_bytes)
            self.pre_roll_frames = trim_frame_history(
                self.pre_roll_frames,
                max_frames=self.config.backend_vad.pre_roll_frames,
            )
            if not speech_started:
                return
            self.current_session = build_live_streaming_session(
                config=self.config,
                transcriber=self.transcriber,
                streaming_config=self.streaming_config,
            )
            await self.emit_session_events(make_streaming_wav_header(sample_rate=self.config.backend_vad.sample_rate))
            await self.emit_session_events(b"".join(self.pre_roll_frames))
            self.pre_roll_frames = []
            return
        await self.emit_session_events(frame_bytes)
        if speech_ended:
            await self.finalize_session()
            self.pre_roll_frames = []

    def _extract_payload_chunk(self, binary_chunk: bytes) -> bytes | None:
        self.stream_byte_count += len(binary_chunk)
        self.stream_chunk_count += 1
        self.inspector.append(binary_chunk)
        if self.payload_started:
            return binary_chunk
        self.header_bytes.extend(binary_chunk)
        if (
            not self.inspector.ready
            or self.inspector.data_offset is None
            or len(self.header_bytes) < self.inspector.data_offset
        ):
            return None
        self._validate_mic_wav_header()
        payload_chunk = bytes(self.header_bytes[self.inspector.data_offset :])
        self.header_bytes.clear()
        self.payload_started = True
        return payload_chunk

    def _validate_mic_wav_header(self) -> None:
        if self.inspector.sample_rate != self.config.backend_vad.sample_rate:
            raise AudioInputError(
                f"backend VAD microphone streaming requires {self.config.backend_vad.sample_rate}Hz WAV input"
            )
        if self.inspector.channels != 1 or self.inspector.sample_width_bytes != 2:
            raise AudioInputError("backend VAD microphone streaming requires 16-bit mono PCM WAV input")

    async def close(self) -> None:
        elapsed_ms = (time.perf_counter() - self.started) * 1000.0
        LOGGER.info(
            "ws stream transcribed elapsed_ms=%.2f stream_bytes=%s stream_chunks=%s model_path=%s precision=%s "
            "requested_provider=%s execution_provider=%s fallback_used=%s fallback_reason=%s mode=%s",
            elapsed_ms,
            self.stream_byte_count,
            self.stream_chunk_count,
            self.config.model_path,
            self.config.precision.value,
            self.config.provider.value,
            self.final_transcription.provider if self.final_transcription is not None else "streaming-session",
            self.final_transcription.fallback_used if self.final_transcription is not None else False,
            self.final_transcription.fallback_reason if self.final_transcription is not None else None,
            "overlapping-window-websocket-mic-backend-vad",
        )
        if self.current_session is not None:
            self.current_session.close()
        await _safe_close_websocket(self.websocket, code=1000)


def _websocket_live_streaming_available(config: ServerConfig) -> bool:
    return config.overlapping_window_streaming.enabled or config.model_family is ModelFamily.nemotron_streaming


async def run_backend_vad_microphone_websocket(
    *,
    websocket: WebSocket,
    config: ServerConfig,
    transcriber: Transcriber,
) -> None:
    await websocket.accept()
    if not _websocket_live_streaming_available(config):
        await websocket.send_json(
            {
                "event": "transcript.error",
                "detail": "live WebSocket streaming is disabled on this server",
                "final": True,
            }
        )
        await _safe_close_websocket(websocket, code=1000)
        return
    if not config.backend_vad.enabled:
        await websocket.send_json(
            {
                "event": "transcript.error",
                "detail": "backend VAD microphone streaming is disabled on this server",
                "final": True,
            }
        )
        await _safe_close_websocket(websocket, code=1000)
        return

    runtime = _BackendVadMicWebSocketRuntime(websocket=websocket, config=config, transcriber=transcriber)
    await runtime.initialize()
    try:
        while True:
            message = await websocket.receive()
            message_type = message["type"]
            if message_type == "websocket.disconnect":
                break
            if message_type != "websocket.receive":
                continue
            binary_chunk = message.get("bytes")
            text_message = message.get("text")
            if binary_chunk is not None:
                await runtime.handle_binary_chunk(binary_chunk)
                continue
            if text_message is None:
                continue
            if text_message == "end":
                if runtime.payload_byte_count == 0:
                    raise AudioInputError("empty streaming request body; send a WAV byte stream")
                await runtime.finalize_session()
                break
            await websocket.send_json(
                {"event": "transcript.error", "detail": f"unsupported control message: {text_message}", "final": True}
            )
            break
    except WebSocketDisconnect:
        pass
    except (ParakeetRunError, RuntimeError, ValueError, AudioInputError) as exc:
        try:
            await websocket.send_json({"event": "transcript.error", "detail": str(exc), "final": True})
        except RuntimeError:
            pass
    finally:
        await runtime.close()


async def run_overlapping_window_websocket(
    *,
    websocket: WebSocket,
    config: ServerConfig,
    transcriber: Transcriber,
) -> None:
    if websocket.query_params.get("mode") == "mic" and websocket.query_params.get("vad") == "backend":
        await run_backend_vad_microphone_websocket(websocket=websocket, config=config, transcriber=transcriber)
        return

    await websocket.accept()
    if not _websocket_live_streaming_available(config):
        await websocket.send_json(
            {
                "event": "transcript.error",
                "detail": "live WebSocket streaming is disabled on this server",
                "final": True,
            }
        )
        await _safe_close_websocket(websocket, code=1000)
        return

    started = time.perf_counter()
    session: LiveStreamingSession | None = None
    final_transcription: OnnxTranscription | None = None
    try:
        session = await run_in_threadpool(
            build_live_streaming_session,
            config=config,
            transcriber=transcriber,
            streaming_config=resolve_websocket_streaming_config(config, mode=websocket.query_params.get("mode")),
        )
        while True:
            message = await websocket.receive()
            message_type = message["type"]
            if message_type == "websocket.disconnect":
                break
            if message_type != "websocket.receive":
                continue
            binary_chunk = message.get("bytes")
            text_message = message.get("text")
            if binary_chunk is not None:
                for event in await run_in_threadpool(session.feed, binary_chunk):
                    payload = {"event": event.event, **event.to_payload()}
                    _log_websocket_transcript_payload(payload, mode="overlapping-window-websocket")
                    await websocket.send_json(payload)
                continue
            if text_message is None:
                continue
            if text_message == "end":
                if session.stats.byte_count == 0:
                    raise AudioInputError("empty streaming request body; send a WAV byte stream")
                completed = await run_in_threadpool(session.finalize)
                final_transcription = OnnxTranscription(
                    input=str(session.path),
                    text=completed.text,
                    model_path=config.model_path,
                    precision=config.precision,
                    provider="streaming-session",
                    requested_provider=config.provider,
                    available_providers=(),
                    fallback_used=False,
                    fallback_reason=None,
                )
                payload = {"event": completed.event, **completed.to_payload()}
                _log_websocket_transcript_payload(payload, mode="overlapping-window-websocket")
                await websocket.send_json(payload)
                break
            await websocket.send_json(
                {"event": "transcript.error", "detail": f"unsupported control message: {text_message}", "final": True}
            )
            break
    except WebSocketDisconnect:
        pass
    except (ParakeetRunError, RuntimeError, ValueError, AudioInputError) as exc:
        try:
            await websocket.send_json({"event": "transcript.error", "detail": str(exc), "final": True})
        except RuntimeError:
            pass
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        LOGGER.info(
            "ws stream transcribed elapsed_ms=%.2f stream_bytes=%s stream_chunks=%s model_path=%s precision=%s "
            "requested_provider=%s execution_provider=%s fallback_used=%s fallback_reason=%s mode=%s",
            elapsed_ms,
            session.stats.byte_count if session is not None else 0,
            session.stats.chunk_count if session is not None else 0,
            config.model_path,
            config.precision.value,
            config.provider.value,
            final_transcription.provider if final_transcription is not None else "streaming-session",
            final_transcription.fallback_used if final_transcription is not None else False,
            final_transcription.fallback_reason if final_transcription is not None else None,
            "overlapping-window-websocket",
        )
        if session is not None:
            session.close()
        await _safe_close_websocket(websocket, code=1000)


async def handle_transcription_upload(
    *,
    file: UploadFile,
    config: ServerConfig,
    batch_queue: BatchTranscriptionQueue,
) -> dict[str, str]:
    started = time.perf_counter()
    temp_path = await save_upload_to_temp(file)
    runtime_input_path = temp_path
    normalized_upload = False
    try:
        runtime_input_path = normalize_upload_for_model_family(
            input_path=temp_path,
            model_family=config.model_family,
        )
        normalized_upload = runtime_input_path != temp_path
        transcription = await batch_queue.submit(
            input_path=str(runtime_input_path),
            model_path=config.model_path,
            precision=config.precision,
            provider=config.provider,
        )
    except BatchQueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (ParakeetRunError, RuntimeError, ValueError, AudioInputError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if runtime_input_path != temp_path:
            runtime_input_path.unlink(missing_ok=True)
        temp_path.unlink(missing_ok=True)
        await file.close()

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    LOGGER.info(
        "transcribed request filename=%s elapsed_ms=%.2f model_path=%s precision=%s "
        "requested_provider=%s execution_provider=%s fallback_used=%s fallback_reason=%s "
        "batch_queue_window_ms=%s max_batch_size=%s normalized_upload=%s",
        file.filename,
        elapsed_ms,
        transcription.model_path,
        transcription.precision.value,
        transcription.requested_provider.value,
        transcription.provider,
        transcription.fallback_used,
        transcription.fallback_reason,
        config.batch_queue_window_ms,
        config.max_batch_size,
        normalized_upload,
    )
    return {"text": transcription.text}
