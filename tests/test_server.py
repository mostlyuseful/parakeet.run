from __future__ import annotations

import asyncio
import io
import logging
import re
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import parakeet_run.server_handlers as server_handlers_module
from parakeet_run.api import ServerConfig, create_app
from parakeet_run.audio import load_wav_info
from parakeet_run.batching import BatchQueueFullError, BatchTranscriptionQueue
from parakeet_run.cli_server import app as server_app
from parakeet_run.config import ModelFamily, Precision, Provider, Runtime
from parakeet_run.onnx_backend import OnnxModelRuntimeLoadResult, OnnxTranscription
from parakeet_run.server_config import LiveMicConfig
from parakeet_run.server_handlers import resolve_websocket_streaming_config
from parakeet_run.streaming import (
    OverlappingWindowStreamConfig,
    OverlappingWindowStreamingSession,
    merge_overlapping_transcript,
)
from parakeet_run.vad import VadFrameResult

runner = CliRunner()


def _fake_transcriber(
    *, input_path: str, model_path: Path, precision: Precision, provider: Provider
) -> OnnxTranscription:
    assert Path(input_path).is_file()
    return OnnxTranscription(
        input=input_path,
        text="hello from server",
        model_path=model_path,
        precision=precision,
        provider="CPUExecutionProvider",
        requested_provider=provider,
        available_providers=("CPUExecutionProvider",),
        fallback_used=False,
        fallback_reason=None,
    )


def _wav_bytes(*, duration_seconds: float = 2.0, sample_rate: int = 16_000) -> bytes:
    frame_count = int(sample_rate * duration_seconds)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"\x00\x00" * frame_count)
    return buffer.getvalue()


def _streaming_wav_bytes(*, duration_seconds: float = 2.0, sample_rate: int = 16_000) -> bytes:
    wav_bytes = bytearray(_wav_bytes(duration_seconds=duration_seconds, sample_rate=sample_rate))
    wav_bytes[4:8] = (0xFFFFFFFF).to_bytes(4, "little")
    wav_bytes[40:44] = (0xFFFFFFFF).to_bytes(4, "little")
    return bytes(wav_bytes)


@pytest.mark.anyio
async def test_safe_websocket_close_ignores_aborted_protocol_attribute_error() -> None:
    class AbortedWebSocket:
        async def close(self, *, code: int = 1000) -> None:
            assert code == 1000
            raise AttributeError("'WebSocketProtocol' object has no attribute 'transfer_data_task'")

    await server_handlers_module._safe_close_websocket(AbortedWebSocket(), code=1000)  # type: ignore[arg-type]


def test_server_help_includes_localhost_default_and_options() -> None:
    result = runner.invoke(server_app, ["--help"])

    assert result.exit_code == 0
    assert "Run the local transcription HTTP server" in result.output
    assert "Prefer --preset for normal usage" in result.output
    assert "--host" in result.output
    assert "127.0.0.1" in result.output
    assert "--port" in result.output
    assert "--model-path" in result.output
    assert "PARAKEET_MODEL_PA" in result.output
    assert "--batch-queue-wind" in result.output
    assert "--max-batch-size" in result.output
    assert "--max-queue-size" in result.output
    assert "--warmup" in result.output
    assert "enable-overlappi" in result.output


def test_live_mic_config_explicitly_overrides_streaming_window(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    config = ServerConfig(
        model_path=model_path,
        provider=Provider.cpu,
        precision=Precision.fp32,
        overlapping_window_streaming=OverlappingWindowStreamConfig(
            enabled=True,
            left_context_secs=10.0,
            chunk_secs=2.0,
            right_context_secs=2.0,
            mutable_tail_tokens=7,
        ),
        live_mic=LiveMicConfig(
            left_context_secs=6.0,
            chunk_secs=0.5,
            right_context_secs=0.5,
            vad_preroll_ms=250,
            vad_silence_hangover_ms=600,
            vad_rms_threshold=0.015,
        ),
    )

    streaming_config = resolve_websocket_streaming_config(config, mode="mic")

    assert streaming_config.enabled is True
    assert streaming_config.left_context_secs == 6.0
    assert streaming_config.chunk_secs == 0.5
    assert streaming_config.right_context_secs == 0.5
    assert streaming_config.mutable_tail_tokens == 7


def test_websocket_transcript_debug_log_includes_full_text(caplog: pytest.LogCaptureFixture) -> None:
    full_text = "I have a few start of term notices I wish to announce. The first years, please note."

    with caplog.at_level(logging.DEBUG, logger="parakeet_run.server"):
        server_handlers_module._log_websocket_transcript_payload(
            {
                "event": "transcript.delta",
                "text": full_text,
                "final": False,
                "partial": True,
            },
            mode="overlapping-window-websocket",
        )

    assert full_text in caplog.text
    assert "I have a fe..." not in caplog.text


def test_root_web_ui_serves_self_contained_live_transcription_page(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=True),
        ),
        transcriber=_fake_transcriber,
    )

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "parakeet-run live transcription demo" in response.text
    assert "Transcribe uploaded file" in response.text
    assert "Stream file live" in response.text
    assert "Start mic streaming" in response.text
    assert "incoming chunks" in response.text.lower()
    assert "model_family=parakeet" in response.text
    assert "provider=cpu" in response.text
    assert "precision=fp32" in response.text
    assert "mutable_tail_tokens=12" in response.text
    assert "mic_live_preset=6.0/0.5/0.5" in response.text
    assert "backend_vad=true" in response.text
    assert "backend_vad_threshold=0.5" in response.text
    assert "vad_preroll_ms=250" in response.text
    assert "vad_hangover_ms=600" in response.text
    assert "mutable-tail" in response.text
    assert "parts.join('\\n')" in response.text
    assert "mode=mic" in response.text
    assert "MediaRecorder" not in response.text


def test_root_web_ui_marks_nemotron_as_cache_aware_live_compatible(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=False),
        ),
        transcriber=_fake_transcriber,
    )

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "model_family=nemotron-streaming" in response.text
    assert (
        "Nemotron mode: upload, file streaming, and live mic use the cache-aware Nemotron live session" in response.text
    )
    assert "overlapping-window mode is not required" in response.text
    assert (
        "liveWebSocketSupported = overlappingWindowStreamingEnabled || modelFamily === 'nemotron-streaming'"
        in response.text
    )
    assert "decodeFileTo16kMonoPcmBytes" in response.text
    assert "Decoding and normalizing file to 16 kHz mono for Nemotron live streaming" in response.text
    assert "file normalized WAV header — 16 kHz mono PCM" in response.text
    assert "fileStreamInProgress" in response.text
    assert "A file stream is already in progress." in response.text
    assert "WebSocket closed before opening" in response.text


def test_server_caches_default_onnx_runtime_between_requests(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    load_calls: list[tuple[Path, Precision, Provider, ModelFamily]] = []

    runtime = SimpleNamespace(recognize=lambda input_path: "cached")

    def fake_load_runtime(
        *, model_path: Path, precision: Precision, provider: Provider, model_family: ModelFamily = ModelFamily.parakeet
    ) -> OnnxModelRuntimeLoadResult:
        load_calls.append((model_path, precision, provider, model_family))
        return OnnxModelRuntimeLoadResult(
            runtime=SimpleNamespace(
                model=runtime,
                model_path=model_path,
                precision=precision,
                provider="CPUExecutionProvider",
                requested_provider=provider,
                available_providers=("CPUExecutionProvider",),
                fallback_used=False,
                fallback_reason=None,
            ),
            load_seconds=0.123,
        )

    monkeypatch.setattr("parakeet_run.api.load_onnx_model_runtime", fake_load_runtime)
    app = create_app(ServerConfig(model_path=model_path, provider=Provider.cpu, precision=Precision.fp32))

    with TestClient(app) as client:
        first = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"RIFF fake wav bytes", "audio/wav")})
        second = client.post("/v1/audio/transcriptions", files={"file": ("b.wav", b"RIFF fake wav bytes", "audio/wav")})

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == {"text": "cached"}
    assert second.json() == {"text": "cached"}
    assert load_calls == [(model_path, Precision.fp32, Provider.cpu, ModelFamily.parakeet)]


def test_server_warmup_loads_default_runtime_during_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    load_calls: list[tuple[Path, Precision, Provider, ModelFamily]] = []

    def fake_load_runtime(
        *, model_path: Path, precision: Precision, provider: Provider, model_family: ModelFamily = ModelFamily.parakeet
    ) -> OnnxModelRuntimeLoadResult:
        load_calls.append((model_path, precision, provider, model_family))
        return OnnxModelRuntimeLoadResult(
            runtime=SimpleNamespace(
                model=SimpleNamespace(recognize=lambda input_path: "warm"),
                model_path=model_path,
                precision=precision,
                provider="CPUExecutionProvider",
                requested_provider=provider,
                available_providers=("CPUExecutionProvider",),
                fallback_used=False,
                fallback_reason=None,
            ),
            load_seconds=0.123,
        )

    monkeypatch.setattr("parakeet_run.api.load_onnx_model_runtime", fake_load_runtime)
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
            warmup_runtime=True,
        )
    )

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert load_calls == [(model_path, Precision.fp32, Provider.cpu, ModelFamily.nemotron_streaming)]


def test_server_evicts_cached_runtime_after_runtime_failure(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    load_count = 0
    runtime_sequence: list[SimpleNamespace] = []

    def fake_load_runtime(
        *, model_path: Path, precision: Precision, provider: Provider, model_family: ModelFamily = ModelFamily.parakeet
    ) -> OnnxModelRuntimeLoadResult:
        nonlocal load_count
        load_count += 1
        if load_count == 1:
            runtime = SimpleNamespace(recognize=lambda input_path: (_ for _ in ()).throw(RuntimeError("boom")))
        else:
            runtime = SimpleNamespace(recognize=lambda input_path: "recovered")
        runtime_sequence.append(runtime)
        return OnnxModelRuntimeLoadResult(
            runtime=SimpleNamespace(
                model=runtime,
                model_path=model_path,
                precision=precision,
                provider="CPUExecutionProvider",
                requested_provider=provider,
                available_providers=("CPUExecutionProvider",),
                fallback_used=False,
                fallback_reason=None,
            ),
            load_seconds=0.123,
        )

    monkeypatch.setattr("parakeet_run.api.load_onnx_model_runtime", fake_load_runtime)
    app = create_app(ServerConfig(model_path=model_path, provider=Provider.cpu, precision=Precision.fp32))

    with TestClient(app) as client:
        first = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"RIFF fake wav bytes", "audio/wav")})
        second = client.post("/v1/audio/transcriptions", files={"file": ("b.wav", b"RIFF fake wav bytes", "audio/wav")})

    assert first.status_code == 400
    assert second.status_code == 200
    assert second.json() == {"text": "recovered"}
    assert load_count == 2


def test_server_passes_nemotron_model_family_into_runtime_loader(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "nemotron-runtime"
    model_path.mkdir()
    observed: list[ModelFamily] = []

    runtime = SimpleNamespace(recognize=lambda input_path: "nemotron cached")

    def fake_load_runtime(
        *, model_path: Path, precision: Precision, provider: Provider, model_family: ModelFamily = ModelFamily.parakeet
    ) -> OnnxModelRuntimeLoadResult:
        observed.append(model_family)
        return OnnxModelRuntimeLoadResult(
            runtime=SimpleNamespace(
                model=runtime,
                model_path=model_path,
                precision=precision,
                provider="CPUExecutionProvider",
                requested_provider=provider,
                available_providers=("CPUExecutionProvider",),
                fallback_used=False,
                fallback_reason=None,
            ),
            load_seconds=0.123,
        )

    monkeypatch.setattr("parakeet_run.api.load_onnx_model_runtime", fake_load_runtime)
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
        )
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", _wav_bytes(duration_seconds=0.1, sample_rate=16_000), "audio/wav")},
        )

    assert response.status_code == 200
    assert response.json() == {"text": "nemotron cached"}
    assert observed == [ModelFamily.nemotron_streaming]


def test_nemotron_upload_is_normalized_to_pcm16_mono_16khz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    observed: dict[str, object] = {}

    def fake_check_call(command: list[str], stdout=None, stderr=None) -> int:
        observed["command"] = command
        output_path = Path(command[-1])
        output_path.write_bytes(_wav_bytes(duration_seconds=0.1, sample_rate=16_000))
        return 0

    def transcriber(
        *, input_path: str, model_path: Path, precision: Precision, provider: Provider
    ) -> OnnxTranscription:
        del precision, provider
        path = Path(input_path)
        info = load_wav_info(path)
        observed["runtime_input"] = path
        observed["runtime_info"] = info
        return OnnxTranscription(
            input=input_path,
            text="normalized nemotron upload",
            model_path=model_path,
            precision=Precision.fp32,
            provider="CPUExecutionProvider",
            requested_provider=Provider.cpu,
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    monkeypatch.setattr(server_handlers_module.subprocess, "check_call", fake_check_call)
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
        ),
        transcriber=transcriber,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", _wav_bytes(duration_seconds=0.1, sample_rate=8_000), "audio/wav")},
        )

    assert response.status_code == 200
    assert response.json() == {"text": "normalized nemotron upload"}
    assert observed["command"] == [
        "ffmpeg",
        "-y",
        "-i",
        str(observed["command"][3]),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-sample_fmt",
        "s16",
        "-f",
        "wav",
        str(observed["runtime_input"]),
    ]
    info = observed["runtime_info"]
    assert info.sample_rate == 16_000
    assert info.channels == 1
    assert info.sample_width_bytes == 2
    assert not Path(observed["runtime_input"]).exists()


def test_nemotron_upload_normalization_reports_missing_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    def fake_check_call(command: list[str], stdout=None, stderr=None) -> int:
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(server_handlers_module.subprocess, "check_call", fake_check_call)
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
        ),
        transcriber=_fake_transcriber,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", _wav_bytes(duration_seconds=0.1, sample_rate=8_000), "audio/wav")},
        )

    assert response.status_code == 400
    assert "ffmpeg is required to normalize Nemotron uploads" in response.json()["detail"]


def test_batch_transcription_endpoint_accepts_multipart_upload(tmp_path: Path, caplog) -> None:
    caplog.set_level(logging.INFO, logger="parakeet_run.server")
    model_path = tmp_path / "model"
    model_path.mkdir()
    app = create_app(
        ServerConfig(model_path=model_path, provider=Provider.cpu, precision=Precision.fp32),
        transcriber=_fake_transcriber,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            files={"file": ("sample.wav", b"RIFF fake wav bytes", "audio/wav")},
        )

    assert response.status_code == 200
    assert response.json() == {"text": "hello from server"}
    assert "starting parakeet server" in caplog.text
    assert "transcribed request filename=sample.wav" in caplog.text
    assert "precision=fp32" in caplog.text
    assert "requested_provider=cpu" in caplog.text
    assert "execution_provider=CPUExecutionProvider" in caplog.text
    assert "batch_queue_window_ms=0" in caplog.text


def test_server_cli_rejects_standalone_vulkan_runtime_until_parity_ready(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    result = runner.invoke(server_app, ["--model-path", str(model_path), "--runtime", "standalone-vulkan-exact"])

    assert result.exit_code != 0
    assert "standalone-vulkan-exact is not server-exposed yet" in result.output


def test_server_cli_invokes_uvicorn_with_resolved_config(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    captured = {}

    def fake_run(api, *, host: str, port: int, log_level: str) -> None:
        captured["api"] = api
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level

    monkeypatch.setattr("parakeet_run.cli_server.uvicorn.run", fake_run)

    result = runner.invoke(
        server_app,
        ["--model-path", str(model_path), "--runtime", "cpu", "--precision", "fp32"],
    )

    assert result.exit_code == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8765
    assert captured["log_level"] == "info"
    assert "starting parakeet-server" in result.output
    assert "preset=auto" in result.output
    assert "runtime=cpu" in result.output
    assert "provider=cpu" in result.output
    assert "batch_queue_window_ms=0" in result.output


def test_server_cli_live_safe_preset_resolves_cpu(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    monkeypatch.setattr("parakeet_run.cli_server.uvicorn.run", lambda *args, **kwargs: None)

    result = runner.invoke(server_app, ["--model-path", str(model_path), "--preset", "live-safe"])

    assert result.exit_code == 0
    assert "preset=live-safe" in result.output
    assert "runtime=cpu" in result.output
    assert "provider=cpu" in result.output


def test_server_cli_explicit_nemotron_preset_overrides_model_family(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    monkeypatch.setattr(
        "parakeet_run.config.probe_nemotron_runtime_support",
        lambda **kwargs: type(
            "Probe",
            (),
            {
                "items": (),
                "no_ort_cpu_available": True,
                "no_ort_vulkan_available": False,
                "first_failure_detail": staticmethod(lambda include_vulkan: "missing vulkan"),
            },
        )(),
    )
    monkeypatch.setattr("parakeet_run.cli_server.validate_model_family_selection", lambda **kwargs: None)
    monkeypatch.setattr("parakeet_run.cli_server.uvicorn.run", lambda *args, **kwargs: None)

    result = runner.invoke(server_app, ["--model-path", str(model_path), "--preset", "nemotron-no-ort-cpu"])

    assert result.exit_code == 0
    assert "preset=nemotron-no-ort-cpu" in result.output
    assert "model_family=nemotron-streaming" in result.output
    assert "runtime=nemotron-no-ort" in result.output
    assert "provider=cpu" in result.output


def test_server_cli_rejects_preset_runtime_conflict(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    result = runner.invoke(
        server_app,
        ["--model-path", str(model_path), "--preset", "live-safe", "--runtime", "ort-vulkan"],
    )

    assert result.exit_code != 0
    assert "--preset live-safe conflicts with --runtime ort-vulkan" in result.output


def test_server_warmup_uses_shared_no_ort_streaming_prototype(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    observed: dict[str, object] = {}

    def fake_warm(*, model_path: Path, runtime_config=None) -> None:
        observed["model_path"] = model_path
        observed["runtime_config"] = runtime_config

    monkeypatch.setattr(
        "parakeet_run.nemotron_no_ort_backend.warm_shared_no_ort_streaming_prototype",
        fake_warm,
    )
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            runtime=Runtime.nemotron_no_ort,
            provider=Provider.cpu,
            precision=Precision.fp32,
            warmup_runtime=True,
        ),
        transcriber=_fake_transcriber,
    )

    with TestClient(app):
        pass

    assert observed["model_path"] == model_path


def test_batch_endpoint_groups_concurrent_requests(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    observed_batch_sizes: list[int] = []

    def observer(batch_size: int) -> None:
        observed_batch_sizes.append(batch_size)

    def slow_transcriber(
        *, input_path: str, model_path: Path, precision: Precision, provider: Provider
    ) -> OnnxTranscription:
        time.sleep(0.01)
        return OnnxTranscription(
            input=input_path,
            text="grouped response",
            model_path=model_path,
            precision=precision,
            provider="CPUExecutionProvider",
            requested_provider=provider,
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            batch_queue_window_ms=100,
            max_batch_size=4,
            max_queue_size=8,
        ),
        transcriber=slow_transcriber,
        batch_observer=observer,
    )

    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(
                    client.post,
                    "/v1/audio/transcriptions",
                    files={"file": (f"sample-{index}.wav", b"RIFF fake wav bytes", "audio/wav")},
                )
                for index in range(3)
            ]
            responses = [future.result() for future in futures]

    assert [response.status_code for response in responses] == [200, 200, 200]
    assert [response.json() for response in responses] == [{"text": "grouped response"}] * 3
    assert any(batch_size > 1 for batch_size in observed_batch_sizes)


@pytest.mark.anyio
async def test_batch_queue_applies_backpressure_and_preserves_individual_results(tmp_path: Path) -> None:
    def slow_transcriber(
        *, input_path: str, model_path: Path, precision: Precision, provider: Provider
    ) -> OnnxTranscription:
        time.sleep(0.1)
        return OnnxTranscription(
            input=input_path,
            text=Path(input_path).name,
            model_path=model_path,
            precision=precision,
            provider="CPUExecutionProvider",
            requested_provider=provider,
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    queue = BatchTranscriptionQueue(
        transcriber=slow_transcriber,
        queue_window_ms=0,
        max_batch_size=1,
        max_queue_size=1,
    )
    await queue.start()
    try:
        first = asyncio.create_task(
            queue.submit(
                input_path="first.wav",
                model_path=tmp_path,
                precision=Precision.fp32,
                provider=Provider.cpu,
            )
        )
        await asyncio.sleep(0.01)
        second = asyncio.create_task(
            queue.submit(
                input_path="second.wav",
                model_path=tmp_path,
                precision=Precision.fp32,
                provider=Provider.cpu,
            )
        )
        await asyncio.sleep(0.01)
        with pytest.raises(BatchQueueFullError):
            await queue.submit(
                input_path="third.wav",
                model_path=tmp_path,
                precision=Precision.fp32,
                provider=Provider.cpu,
            )

        first_result = await first
        second_result = await second
    finally:
        await queue.stop()

    assert first_result.text == "first.wav"
    assert second_result.text == "second.wav"


def test_overlapping_window_finalize_rewrites_streaming_wav_header_sizes(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    def validating_transcriber(
        *, input_path: str, model_path: Path, precision: Precision, provider: Provider
    ) -> OnnxTranscription:
        path = Path(input_path)
        raw_bytes = path.read_bytes()
        assert int.from_bytes(raw_bytes[4:8], "little") == len(raw_bytes) - 8
        assert int.from_bytes(raw_bytes[40:44], "little") == len(raw_bytes) - 44
        assert load_wav_info(path).duration_seconds == pytest.approx(1.0, abs=0.01)
        return OnnxTranscription(
            input=input_path,
            text="mic final",
            model_path=model_path,
            precision=precision,
            provider="CPUExecutionProvider",
            requested_provider=provider,
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    session = OverlappingWindowStreamingSession(
        model_path=model_path,
        precision=Precision.fp32,
        provider=Provider.cpu,
        transcriber=validating_transcriber,
        config=OverlappingWindowStreamConfig(enabled=True),
    )
    try:
        session.feed(_streaming_wav_bytes(duration_seconds=1.0))
        completed = session.finalize()
    finally:
        session.close()

    assert completed.text == "mic final"


def test_merge_overlapping_transcript_reuses_suffix_prefix_overlap() -> None:
    assert merge_overlapping_transcript("hello there", "there general") == "hello there general"


def test_merge_overlapping_transcript_uses_normalized_overlap_on_mutable_tail() -> None:
    assert (
        merge_overlapping_transcript("hello there,", "There general", mutable_tail_tokens=12) == "hello there, general"
    )


def test_merge_overlapping_transcript_replaces_mutable_tail_when_overlap_fails() -> None:
    assert (
        merge_overlapping_transcript("alpha beta gamma delta", "gamma revised output", mutable_tail_tokens=2)
        == "alpha beta gamma revised output"
    )


def test_streaming_sse_endpoint_emits_delta_and_completed_events(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    captured_paths: list[Path] = []

    def stream_transcriber(
        *, input_path: str, model_path: Path, precision: Precision, provider: Provider
    ) -> OnnxTranscription:
        path = Path(input_path)
        assert path.is_file()
        captured_paths.append(path)
        return OnnxTranscription(
            input=input_path,
            text="streamed transcript",
            model_path=model_path,
            precision=precision,
            provider="CPUExecutionProvider",
            requested_provider=provider,
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    app = create_app(
        ServerConfig(model_path=model_path, provider=Provider.cpu, precision=Precision.fp32),
        transcriber=stream_transcriber,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions/stream",
            content=b"RIFF fake streaming wav bytes",
            headers={"accept": "text/event-stream", "content-type": "audio/wav"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: transcript.delta" in response.text
    assert 'data: {"text":"streamed transcript","final":false' in response.text
    assert "event: transcript.completed" in response.text
    assert 'data: {"text":"streamed transcript","final":true}' in response.text
    assert captured_paths
    assert not captured_paths[0].exists()


class _FakeNemotronLiveSession:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._stats = SimpleNamespace(byte_count=0, chunk_count=0)
        self.closed = False
        self._emitted = False

    @property
    def stats(self):
        return self._stats

    def feed(self, chunk: bytes):
        self._stats.byte_count += len(chunk)
        self._stats.chunk_count += 1
        if self._emitted or not chunk:
            return []
        self._emitted = True
        from parakeet_run.streaming_events import make_transcript_delta_event

        return [make_transcript_delta_event("nemotron partial")]

    def finalize(self):
        from parakeet_run.streaming_events import make_transcript_completed_event

        return make_transcript_completed_event("nemotron final")

    def close(self) -> None:
        self.closed = True
        self.path.unlink(missing_ok=True)


def _overlapping_window_transcriber(
    *, input_path: str, model_path: Path, precision: Precision, provider: Provider
) -> OnnxTranscription:
    path = Path(input_path)
    text = ""
    if "parakeet-window-" in path.name:
        match = re.search(r"parakeet-window-(\d+)-(\d+)-", path.name)
        assert match is not None
        start_ms = int(match.group(1))
        end_ms = int(match.group(2))
        window_map = {
            (0, 1000): "bonjour",
            (500, 1500): "bonjour le monde",
            (1000, 2000): "monde entier",
        }
        text = window_map[(start_ms, end_ms)]
    else:
        assert load_wav_info(path).duration_seconds == pytest.approx(2.0, abs=0.01)
        text = "bonjour le monde entier final"
    return OnnxTranscription(
        input=input_path,
        text=text,
        model_path=model_path,
        precision=precision,
        provider="CPUExecutionProvider",
        requested_provider=provider,
        available_providers=("CPUExecutionProvider",),
        fallback_used=False,
        fallback_reason=None,
    )


@pytest.mark.anyio
async def test_overlapping_window_streaming_emits_multiple_provisional_deltas_and_authoritative_completion(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(
                enabled=True,
                left_context_secs=0.5,
                chunk_secs=0.5,
                right_context_secs=0.5,
            ),
        ),
        transcriber=_overlapping_window_transcriber,
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/v1/audio/transcriptions/stream",
            content=_wav_bytes(duration_seconds=2.0),
            headers={"accept": "text/event-stream", "content-type": "audio/wav"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.count("event: transcript.delta") == 3
    assert 'data: {"text":"bonjour","final":false,"partial":true' in response.text
    assert 'data: {"text":"bonjour le monde","final":false,"partial":true' in response.text
    assert 'data: {"text":"bonjour le monde entier","final":false,"partial":true' in response.text
    assert "event: transcript.completed" in response.text
    assert 'data: {"text":"bonjour le monde entier final","final":true}' in response.text


def test_overlapping_window_websocket_emits_delta_and_completed_events(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(
                enabled=True,
                left_context_secs=0.5,
                chunk_secs=0.5,
                right_context_secs=0.5,
            ),
        ),
        transcriber=_overlapping_window_transcriber,
    )

    wav_bytes = _wav_bytes(duration_seconds=2.0)
    first_chunk_size = 44 + int(1.1 * 16_000 * 2)
    with TestClient(app) as client, client.websocket_connect("/ws/live-transcriptions") as websocket:
        websocket.send_bytes(wav_bytes[:first_chunk_size])
        first = websocket.receive_json()
        assert first["event"] == "transcript.delta"
        assert first["text"] == "bonjour"
        websocket.send_bytes(wav_bytes[first_chunk_size:])
        second = websocket.receive_json()
        assert second["event"] == "transcript.delta"
        assert second["text"] == "bonjour le monde"
        third = websocket.receive_json()
        assert third["event"] == "transcript.delta"
        assert third["text"] == "bonjour le monde entier"
        websocket.send_text("end")
        completed = websocket.receive_json()
        assert completed == {"event": "transcript.completed", "text": "bonjour le monde entier final", "final": True}


def test_overlapping_window_websocket_uses_lower_latency_mic_preset(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=True),
        ),
        transcriber=_overlapping_window_transcriber,
    )

    wav_bytes = _wav_bytes(duration_seconds=2.0)
    first_chunk_size = 44 + int(1.1 * 16_000 * 2)
    with TestClient(app) as client, client.websocket_connect("/ws/live-transcriptions?mode=mic") as websocket:
        websocket.send_bytes(wav_bytes[:first_chunk_size])
        first = websocket.receive_json()

    assert first["event"] == "transcript.delta"
    assert first["text"] == "bonjour"


def test_nemotron_streaming_sse_preserves_event_contract_via_live_session_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    sessions: list[_FakeNemotronLiveSession] = []

    def fake_build_live_streaming_session(
        *, config: ServerConfig, transcriber, suffix: str = ".wav", streaming_config=None
    ):
        del config, transcriber, suffix, streaming_config
        session = _FakeNemotronLiveSession(tmp_path / f"nemotron-live-{len(sessions)}.wav")
        session.path.write_bytes(b"RIFF")
        sessions.append(session)
        return session

    monkeypatch.setattr(server_handlers_module, "build_live_streaming_session", fake_build_live_streaming_session)
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=True),
        ),
        transcriber=_fake_transcriber,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions/stream",
            content=_wav_bytes(duration_seconds=0.5),
            headers={"accept": "text/event-stream", "content-type": "audio/wav"},
        )

    assert response.status_code == 200
    assert "event: transcript.delta" in response.text
    assert 'data: {"text":"nemotron partial","final":false,"partial":true' in response.text
    assert "event: transcript.completed" in response.text
    assert 'data: {"text":"nemotron final","final":true}' in response.text
    assert sessions and sessions[0].closed is True


def test_nemotron_streaming_websocket_preserves_event_contract_via_live_session_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    sessions: list[_FakeNemotronLiveSession] = []

    def fake_build_live_streaming_session(
        *, config: ServerConfig, transcriber, suffix: str = ".wav", streaming_config=None
    ):
        del config, transcriber, suffix, streaming_config
        session = _FakeNemotronLiveSession(tmp_path / f"nemotron-live-ws-{len(sessions)}.wav")
        session.path.write_bytes(b"RIFF")
        sessions.append(session)
        return session

    monkeypatch.setattr(server_handlers_module, "build_live_streaming_session", fake_build_live_streaming_session)
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=False),
        ),
        transcriber=_fake_transcriber,
    )

    with TestClient(app) as client, client.websocket_connect("/ws/live-transcriptions") as websocket:
        websocket.send_bytes(_wav_bytes(duration_seconds=0.5))
        first = websocket.receive_json()
        assert first["event"] == "transcript.delta"
        assert first["text"] == "nemotron partial"
        assert first["final"] is False
        assert first["partial"] is True
        websocket.send_text("end")
        completed = websocket.receive_json()
        assert completed == {"event": "transcript.completed", "text": "nemotron final", "final": True}

    assert sessions and sessions[0].closed is True


class _FakeBackendVadStream:
    def __init__(self) -> None:
        self._buffer = bytearray()
        self._started = False
        self.feed_chunks: list[bytes] = []

    @property
    def pending_pcm_bytes(self) -> bytes:
        return bytes(self._buffer)

    def feed_pcm16le(self, chunk: bytes) -> list[VadFrameResult]:
        self.feed_chunks.append(chunk)
        self._buffer.extend(chunk)
        frame_bytes = 512 * 2
        results: list[VadFrameResult] = []
        while len(self._buffer) >= frame_bytes:
            frame = bytes(self._buffer[:frame_bytes])
            del self._buffer[:frame_bytes]
            started = not self._started
            self._started = True
            results.append(
                VadFrameResult(
                    frame_bytes=frame,
                    speech_probability=0.9,
                    speech_started=started,
                    speech_ended=False,
                    triggered=True,
                )
            )
        return results


def test_overlapping_window_websocket_backend_vad_mode_emits_delta_and_completed_events(
    tmp_path: Path, monkeypatch
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    def backend_transcriber(
        *, input_path: str, model_path: Path, precision: Precision, provider: Provider
    ) -> OnnxTranscription:
        path = Path(input_path)
        if "parakeet-window-" in path.name:
            match = re.search(r"parakeet-window-(\d+)-(\d+)-", path.name)
            assert match is not None
            window = (int(match.group(1)), int(match.group(2)))
            return OnnxTranscription(
                input=input_path,
                text={(0, 1000): "backend", (500, 1500): "backend live"}[window],
                model_path=model_path,
                precision=precision,
                provider="CPUExecutionProvider",
                requested_provider=provider,
                available_providers=("CPUExecutionProvider",),
                fallback_used=False,
                fallback_reason=None,
            )
        return OnnxTranscription(
            input=input_path,
            text="backend live final",
            model_path=model_path,
            precision=precision,
            provider="CPUExecutionProvider",
            requested_provider=provider,
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    monkeypatch.setattr("parakeet_run.server_handlers.new_backend_vad_stream", lambda config: _FakeBackendVadStream())
    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=True),
        ),
        transcriber=backend_transcriber,
    )

    wav_bytes = _streaming_wav_bytes(duration_seconds=1.2)
    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/live-transcriptions?mode=mic&vad=backend") as websocket,
    ):
        websocket.send_bytes(wav_bytes)
        first = websocket.receive_json()
        assert first["event"] == "transcript.delta"
        assert first["text"] == "backend"
        websocket.send_text("end")
        completed = websocket.receive_json()

    assert completed == {"event": "transcript.completed", "text": "backend live final", "final": True}


def test_backend_vad_mic_websocket_preprocesses_pcm_before_vad(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    stream = _FakeBackendVadStream()
    sessions: list[_FakeNemotronLiveSession] = []

    def fake_build_live_streaming_session(
        *, config: ServerConfig, transcriber, suffix: str = ".wav", streaming_config=None
    ):
        del config, transcriber, suffix, streaming_config
        session = _FakeNemotronLiveSession(tmp_path / f"preprocessed-live-mic-{len(sessions)}.wav")
        session.path.write_bytes(b"RIFF")
        sessions.append(session)
        return session

    samples = np.full(16_000, 1000, dtype=np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(samples.tobytes())
    wav_bytes = bytearray(buffer.getvalue())
    wav_bytes[4:8] = (0xFFFFFFFF).to_bytes(4, "little")
    wav_bytes[40:44] = (0xFFFFFFFF).to_bytes(4, "little")

    monkeypatch.setattr(server_handlers_module, "build_live_streaming_session", fake_build_live_streaming_session)
    monkeypatch.setattr("parakeet_run.server_handlers.new_backend_vad_stream", lambda config: stream)
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=False),
        ),
        transcriber=_fake_transcriber,
    )

    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/live-transcriptions?mode=mic&vad=backend") as websocket,
    ):
        websocket.send_bytes(bytes(wav_bytes))
        first = websocket.receive_json()
        assert first["event"] == "transcript.delta"
        websocket.send_text("end")
        websocket.receive_json()

    assert stream.feed_chunks
    assert b"".join(stream.feed_chunks) != samples.tobytes()
    assert np.max(np.abs(np.frombuffer(b"".join(stream.feed_chunks), dtype="<i2"))) == 0
    assert sessions and sessions[0].closed is True


def test_nemotron_backend_vad_mic_websocket_works_without_overlapping_window_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    sessions: list[_FakeNemotronLiveSession] = []

    def fake_build_live_streaming_session(
        *, config: ServerConfig, transcriber, suffix: str = ".wav", streaming_config=None
    ):
        del config, transcriber, suffix, streaming_config
        session = _FakeNemotronLiveSession(tmp_path / f"nemotron-live-mic-{len(sessions)}.wav")
        session.path.write_bytes(b"RIFF")
        sessions.append(session)
        return session

    monkeypatch.setattr(server_handlers_module, "build_live_streaming_session", fake_build_live_streaming_session)
    monkeypatch.setattr("parakeet_run.server_handlers.new_backend_vad_stream", lambda config: _FakeBackendVadStream())
    app = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=ModelFamily.nemotron_streaming,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=False),
        ),
        transcriber=_fake_transcriber,
    )

    with (
        TestClient(app) as client,
        client.websocket_connect("/ws/live-transcriptions?mode=mic&vad=backend") as websocket,
    ):
        websocket.send_bytes(_streaming_wav_bytes(duration_seconds=0.2))
        first = websocket.receive_json()
        assert first["event"] == "transcript.delta"
        assert first["text"] == "nemotron partial"
        websocket.send_text("end")
        completed = websocket.receive_json()

    assert completed == {"event": "transcript.completed", "text": "nemotron final", "final": True}
    assert sessions and sessions[0].closed is True


def test_overlapping_window_websocket_reports_invalid_non_wav_stream_as_error(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=True),
        ),
        transcriber=_overlapping_window_transcriber,
    )

    with TestClient(app) as client, client.websocket_connect("/ws/live-transcriptions") as websocket:
        websocket.send_bytes(b"[object ReadableStream]")
        error = websocket.receive_json()
        assert error["event"] == "transcript.error"
        assert "expected a PCM WAV byte stream" in error["detail"]


def test_overlapping_window_streaming_reports_invalid_non_wav_stream_as_sse_error(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=True),
        ),
        transcriber=_overlapping_window_transcriber,
    )

    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions/stream",
            content=b"[object ReadableStream]",
            headers={"accept": "text/event-stream", "content-type": "audio/wav"},
        )

    assert response.status_code == 200
    assert "event: transcript.error" in response.text
    assert "expected a PCM WAV byte stream" in response.text


@pytest.mark.anyio
async def test_overlapping_window_streaming_can_emit_before_request_body_finishes(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()

    app = create_app(
        ServerConfig(
            model_path=model_path,
            provider=Provider.cpu,
            precision=Precision.fp32,
            overlapping_window_streaming=OverlappingWindowStreamConfig(
                enabled=True,
                left_context_secs=0.5,
                chunk_secs=0.5,
                right_context_secs=0.5,
            ),
        ),
        transcriber=_overlapping_window_transcriber,
    )

    wav_bytes = _wav_bytes(duration_seconds=2.0)
    first_chunk_size = 44 + int(1.1 * 16_000 * 2)
    request_messages: asyncio.Queue[dict[str, object]] = asyncio.Queue()
    sent_body = ""
    first_delta_sent = asyncio.Event()
    app_done = asyncio.Event()

    async def receive() -> dict[str, object]:
        return await request_messages.get()

    async def send(message: dict[str, object]) -> None:
        nonlocal sent_body
        if message["type"] == "http.response.body":
            body = message.get("body", b"")
            if isinstance(body, bytes):
                sent_body += body.decode()
            else:
                sent_body += str(body)
            if "event: transcript.delta" in sent_body:
                first_delta_sent.set()
            if not message.get("more_body", False):
                app_done.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/audio/transcriptions/stream",
        "raw_path": b"/v1/audio/transcriptions/stream",
        "query_string": b"",
        "headers": [
            (b"accept", b"text/event-stream"),
            (b"content-type", b"audio/wav"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    app_task = asyncio.create_task(app(scope, receive, send))
    await request_messages.put({"type": "http.request", "body": wav_bytes[:first_chunk_size], "more_body": True})
    await asyncio.wait_for(first_delta_sent.wait(), timeout=2.0)
    assert 'data: {"text":"bonjour","final":false,"partial":true' in sent_body
    assert 'data: {"text":"bonjour le monde entier final","final":true}' not in sent_body

    await request_messages.put({"type": "http.request", "body": wav_bytes[first_chunk_size:], "more_body": False})
    await asyncio.wait_for(app_done.wait(), timeout=2.0)
    await asyncio.wait_for(app_task, timeout=2.0)

    assert 'data: {"text":"bonjour le monde entier final","final":true}' in sent_body
