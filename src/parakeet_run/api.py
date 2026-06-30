"""HTTP API for local Parakeet transcription."""

from __future__ import annotations

import inspect
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile, WebSocket
from fastapi.responses import HTMLResponse, StreamingResponse

from parakeet_run.batching import BatchObserver, BatchTranscriptionQueue, Transcriber
from parakeet_run.config import ModelFamily, Precision, Provider, ResolvedRuntimeConfig, Runtime
from parakeet_run.errors import ParakeetRunError
from parakeet_run.onnx_backend import (
    CachedOnnxModelRuntime,
    OnnxTranscription,
    load_onnx_model_runtime,
    transcribe_file,
    transcribe_with_runtime,
)
from parakeet_run.server_config import ServerConfig
from parakeet_run.server_handlers import (
    build_coarse_streaming_response,
    build_overlapping_window_streaming_response,
    handle_transcription_upload,
    run_overlapping_window_websocket,
)
from parakeet_run.web_ui import render_web_ui

LOGGER = logging.getLogger("parakeet_run.server")


def _accepts_runtime_kwargs(callable_obj) -> bool:
    try:
        params = inspect.signature(callable_obj).parameters
        return any(name in params for name in ("runtime", "runtime_config")) or any(
            param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
    except (TypeError, ValueError):
        return False


def _add_runtime_load_kwargs(load_kwargs: dict[str, object], config: ServerConfig) -> None:
    load_kwargs["runtime"] = config.runtime
    if config.runtime_config is not None:
        load_kwargs["runtime_config"] = config.runtime_config


def _add_runtime_transcriber_kwargs(kwargs: dict[str, object], config: ServerConfig) -> None:
    kwargs["runtime"] = config.runtime
    kwargs["model_family"] = config.model_family
    if config.runtime_config is not None:
        kwargs["runtime_config"] = config.runtime_config


def _default_transcriber(
    *,
    input_path: str,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    runtime: Runtime = Runtime.auto,
    model_family: ModelFamily = ModelFamily.parakeet,
    runtime_config: ResolvedRuntimeConfig | None = None,
) -> OnnxTranscription:
    return transcribe_file(
        input_path=input_path,
        model_path=model_path,
        precision=precision,
        provider=provider,
        model_family=model_family,
        runtime=runtime,
        runtime_config=runtime_config,
    )


def create_app(
    config: ServerConfig,
    *,
    transcriber: Transcriber = _default_transcriber,
    batch_observer: BatchObserver | None = None,
) -> FastAPI:
    """Create the local transcription FastAPI app."""

    config.validate()

    runtime_cache: dict[tuple[str, str, str, str], CachedOnnxModelRuntime] = {}
    runtime_cache_lock = threading.Lock()
    load_runtime_accepts_runtime = _accepts_runtime_kwargs(load_onnx_model_runtime)
    custom_transcriber_accepts_runtime = transcriber is not _default_transcriber and _accepts_runtime_kwargs(
        transcriber
    )

    def get_cached_runtime(*, model_path: Path, precision: Precision, provider: Provider) -> CachedOnnxModelRuntime:
        cache_key = (
            str(model_path.resolve()),
            config.model_family.value,
            config.runtime.value,
            precision.value,
            provider.value,
        )
        cached = runtime_cache.get(cache_key)
        if cached is None:
            with runtime_cache_lock:
                cached = runtime_cache.get(cache_key)
                if cached is None:
                    load_kwargs = {
                        "model_path": model_path,
                        "precision": precision,
                        "provider": provider,
                        "model_family": config.model_family,
                    }
                    if load_runtime_accepts_runtime:
                        _add_runtime_load_kwargs(load_kwargs, config)
                    load_result = load_onnx_model_runtime(**load_kwargs)
                    cached = CachedOnnxModelRuntime(runtime=load_result.runtime, lock=threading.Lock())
                    runtime_cache[cache_key] = cached
                    LOGGER.info(
                        "loaded server ONNX runtime cache_key=%s cache_hit=%s load_seconds=%.3f",
                        cache_key,
                        False,
                        load_result.load_seconds,
                    )
                else:
                    LOGGER.info("reused server ONNX runtime cache_key=%s cache_hit=%s", cache_key, True)
        else:
            LOGGER.info("reused server ONNX runtime cache_key=%s cache_hit=%s", cache_key, True)
        return cached

    def cached_transcriber(
        *, input_path: str, model_path: Path, precision: Precision, provider: Provider
    ) -> OnnxTranscription:
        if transcriber is not _default_transcriber:
            kwargs = {
                "input_path": input_path,
                "model_path": model_path,
                "precision": precision,
                "provider": provider,
            }
            if custom_transcriber_accepts_runtime:
                _add_runtime_transcriber_kwargs(kwargs, config)
            return transcriber(**kwargs)

        cached = get_cached_runtime(model_path=model_path, precision=precision, provider=provider)
        cache_key = (
            str(model_path.resolve()),
            config.model_family.value,
            config.runtime.value,
            precision.value,
            provider.value,
        )
        with cached.lock:
            try:
                return transcribe_with_runtime(input_path=input_path, runtime=cached.runtime)
            except (RuntimeError, ParakeetRunError):
                with runtime_cache_lock:
                    runtime_cache.pop(cache_key, None)
                raise

    batch_queue = BatchTranscriptionQueue(
        transcriber=cached_transcriber,
        queue_window_ms=config.batch_queue_window_ms,
        max_batch_size=config.max_batch_size,
        max_queue_size=config.max_queue_size,
        batch_observer=batch_observer,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        LOGGER.info(
            "starting parakeet server model_family=%s model_path=%s runtime=%s provider=%s precision=%s "
            "batch_queue_window_ms=%s max_batch_size=%s max_queue_size=%s "
            "overlapping_window_streaming_enabled=%s left_context_secs=%s chunk_secs=%s right_context_secs=%s "
            "backend_vad_enabled=%s backend_vad_threshold=%s backend_vad_hangover_ms=%s backend_vad_preroll_ms=%s "
            "warmup_runtime=%s",
            config.model_family.value,
            config.model_path,
            config.runtime.value,
            config.provider.value,
            config.precision.value,
            config.batch_queue_window_ms,
            config.max_batch_size,
            config.max_queue_size,
            config.overlapping_window_streaming.enabled,
            config.overlapping_window_streaming.left_context_secs,
            config.overlapping_window_streaming.chunk_secs,
            config.overlapping_window_streaming.right_context_secs,
            config.backend_vad.enabled,
            config.backend_vad.threshold,
            config.backend_vad.min_silence_duration_ms,
            config.backend_vad.speech_pad_ms,
            config.warmup_runtime,
        )
        if config.warmup_runtime:
            if config.model_family is ModelFamily.nemotron_streaming and config.runtime is Runtime.nemotron_no_ort:
                from parakeet_run.nemotron_no_ort_backend import warm_shared_no_ort_streaming_prototype

                LOGGER.info("warming shared Nemotron no-ORT live prototype at startup")
                warm_shared_no_ort_streaming_prototype(
                    model_path=config.model_path,
                    runtime_config=config.runtime_config,
                )
            elif transcriber is _default_transcriber:
                LOGGER.info("warming server ONNX runtime cache at startup")
                get_cached_runtime(model_path=config.model_path, precision=config.precision, provider=config.provider)
            else:
                LOGGER.warning("server runtime warmup requested but skipped because a custom transcriber is installed")
        await batch_queue.start()
        try:
            yield
        finally:
            await batch_queue.stop()

    app = FastAPI(title="parakeet-run", version="0.1.0", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def web_ui() -> HTMLResponse:
        return HTMLResponse(
            render_web_ui(
                provider=config.provider.value,
                precision=config.precision.value,
                model_family=config.model_family.value,
                model_path=str(config.model_path),
                streaming_enabled=str(config.overlapping_window_streaming.enabled).lower(),
                mutable_tail_tokens=str(config.overlapping_window_streaming.mutable_tail_tokens),
                backend_vad_enabled=str(config.backend_vad.enabled).lower(),
                backend_vad_threshold=str(config.backend_vad.threshold),
                mic_left_context_secs=str(config.live_mic.left_context_secs),
                mic_chunk_secs=str(config.live_mic.chunk_secs),
                mic_right_context_secs=str(config.live_mic.right_context_secs),
                mic_vad_preroll_ms=str(config.live_mic.vad_preroll_ms),
                mic_vad_hangover_ms=str(config.live_mic.vad_silence_hangover_ms),
                mic_vad_rms_threshold=str(config.live_mic.vad_rms_threshold),
            )
        )

    @app.post("/v1/audio/transcriptions/stream")
    async def stream_transcriptions(request: Request) -> StreamingResponse:
        if not config.overlapping_window_streaming.enabled:
            return await build_coarse_streaming_response(
                request=request,
                config=config,
                transcriber=cached_transcriber,
            )
        return await build_overlapping_window_streaming_response(
            request=request,
            config=config,
            transcriber=cached_transcriber,
        )

    @app.websocket("/ws/live-transcriptions")
    async def live_transcriptions_ws(websocket: WebSocket) -> None:
        await run_overlapping_window_websocket(websocket=websocket, config=config, transcriber=cached_transcriber)

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(file: UploadFile = File(...)) -> dict[str, str]:
        return await handle_transcription_upload(file=file, config=config, batch_queue=batch_queue)

    return app
