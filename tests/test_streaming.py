from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import parakeet_run.streaming as streaming_module
from parakeet_run.config import ModelFamily, Precision, Provider, Runtime
from parakeet_run.errors import AudioInputError
from parakeet_run.onnx_backend import OnnxModelRuntime, OnnxTranscription, transcribe_file
from parakeet_run.server_config import ServerConfig
from parakeet_run.streaming import OverlappingWindowStreamConfig, build_live_streaming_session
from parakeet_run.streaming_events import (
    OVERLAPPING_WINDOW_PARTIAL_NOTE,
    make_transcript_completed_event,
    make_transcript_delta_event,
)


def test_make_transcript_delta_event_preserves_partial_payload_contract() -> None:
    event = make_transcript_delta_event("bonjour le monde")

    assert event.event == "transcript.delta"
    assert event.to_payload() == {
        "text": "bonjour le monde",
        "final": False,
        "partial": True,
        "note": OVERLAPPING_WINDOW_PARTIAL_NOTE,
    }


def test_make_transcript_completed_event_preserves_final_payload_contract() -> None:
    event = make_transcript_completed_event("bonjour le monde final")

    assert event.event == "transcript.completed"
    assert event.to_payload() == {"text": "bonjour le monde final", "final": True}


def test_build_live_streaming_session_routes_nemotron_to_cache_aware_standalone_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}
    expected_session = object()

    def fake_nemotron_session(*, model_path: Path, precision: Precision, provider: Provider, suffix: str = ".wav"):
        observed.update(
            {
                "model_path": model_path,
                "precision": precision,
                "provider": provider,
                "suffix": suffix,
            }
        )
        return expected_session

    monkeypatch.setattr(streaming_module, "NemotronCacheAwareStreamingSession", fake_nemotron_session)
    config = ServerConfig(
        model_path=tmp_path / "nemotron-runtime",
        model_family=ModelFamily.nemotron_streaming,
        provider=Provider.cpu,
        precision=Precision.fp32,
    )

    session = build_live_streaming_session(
        config=config,
        transcriber=lambda **kwargs: pytest.fail("Nemotron live path must not use the overlapping-window transcriber"),
    )

    assert session is expected_session
    assert observed == {
        "model_path": config.model_path,
        "precision": Precision.fp32,
        "provider": Provider.cpu,
        "suffix": ".wav",
    }


def test_build_live_streaming_session_routes_nemotron_no_ort_to_dedicated_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}
    expected_session = object()

    def fake_no_ort_session(*, model_path: Path, suffix: str = ".wav", reuse_cached_prototype: bool = False):
        observed.update(
            {
                "model_path": model_path,
                "suffix": suffix,
                "reuse_cached_prototype": reuse_cached_prototype,
            }
        )
        return expected_session

    monkeypatch.setattr("parakeet_run.nemotron_no_ort_backend.NemotronNoOrtStreamingSession", fake_no_ort_session)
    config = ServerConfig(
        model_path=tmp_path / "nemotron-runtime",
        model_family=ModelFamily.nemotron_streaming,
        runtime=Runtime.nemotron_no_ort,
        provider=Provider.cpu,
        precision=Precision.fp32,
    )

    session = build_live_streaming_session(
        config=config,
        transcriber=lambda **kwargs: pytest.fail(
            "Nemotron no-ORT live path must not use the overlapping-window transcriber"
        ),
    )

    assert session is expected_session
    assert observed == {
        "model_path": config.model_path,
        "suffix": ".wav",
        "reuse_cached_prototype": True,
    }


def test_nemotron_live_session_rejects_wrong_rate_stream_before_empty_transcript() -> None:
    session = streaming_module.NemotronCacheAwareStreamingSession.__new__(
        streaming_module.NemotronCacheAwareStreamingSession
    )
    session._runtime = SimpleNamespace(_sample_rate=16000)
    session._inspector = SimpleNamespace(sample_rate=48000, channels=1, sample_width_bytes=2)

    with pytest.raises(AudioInputError, match="requires 16000Hz WAV input; got 48000Hz"):
        session._validate_stream_audio_contract()


def test_nemotron_live_session_accepts_16khz_mono_pcm_stream_contract() -> None:
    session = streaming_module.NemotronCacheAwareStreamingSession.__new__(
        streaming_module.NemotronCacheAwareStreamingSession
    )
    session._runtime = SimpleNamespace(_sample_rate=16000)
    session._inspector = SimpleNamespace(sample_rate=16000, channels=1, sample_width_bytes=2)

    session._validate_stream_audio_contract()


def test_nemotron_live_session_uses_family_aware_provider_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}

    def fake_resolve(provider: Provider, *, model_family: ModelFamily):
        observed["provider"] = provider
        observed["model_family"] = model_family
        return type("Selection", (), {"providers": ("CPUExecutionProvider",)})()

    def fake_load_model(*, model_path: Path, encoder_providers: list[str], decoder_providers: list[str] | None = None):
        observed["model_path"] = model_path
        observed["encoder_providers"] = tuple(encoder_providers)
        observed["decoder_providers"] = tuple(decoder_providers or ())
        return type(
            "Runtime",
            (),
            {
                "_model": type("M", (), {"_create_state": staticmethod(lambda: object()), "_blank_idx": 0})(),
                "_new_decoder_step_inputs": staticmethod(lambda: object()),
                "_streaming_feature_buffer": type("FB", (), {"chunk_size_samples": 160, "feature_buffer_frames": 70})(),
                "_encoder_inputs": {
                    "cache_last_channel": type("I", (), {"shape": [1, 24, 4, 1024]})(),
                    "cache_last_time": type("I", (), {"shape": [1, 24, 1024, 3]})(),
                },
                "_streaming": type("S", (), {"last_channel_cache_size": 4, "pre_encode_cache_size": (0, 0, 4)})(),
            },
        )()

    monkeypatch.setattr(
        "parakeet_run.providers.resolve_onnxruntime_providers_for_model_family",
        fake_resolve,
    )
    monkeypatch.setattr("parakeet_run.nemotron_onnx_backend.load_nemotron_onnx_asr_model", fake_load_model)

    session = streaming_module.NemotronCacheAwareStreamingSession(
        model_path=tmp_path / "nemotron-runtime",
        precision=Precision.fp32,
        provider=Provider.auto,
    )
    try:
        assert observed == {
            "provider": Provider.auto,
            "model_family": ModelFamily.nemotron_streaming,
            "model_path": tmp_path / "nemotron-runtime",
            "encoder_providers": ("CPUExecutionProvider",),
            "decoder_providers": ("CPUExecutionProvider",),
        }
    finally:
        session.close()


def test_nemotron_live_session_forwards_explicit_session_options_and_provider_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}
    encoder_options = object()
    decoder_options = object()

    def fake_resolve(provider: Provider, *, model_family: ModelFamily):
        raise AssertionError(f"raw provider names should bypass provider resolution: {provider=} {model_family=}")

    def fake_load_model(
        *,
        model_path: Path,
        encoder_providers: list[str],
        decoder_providers: list[str] | None = None,
        encoder_session_options: object | None = None,
        decoder_session_options: object | None = None,
    ):
        observed["model_path"] = model_path
        observed["encoder_providers"] = tuple(encoder_providers)
        observed["decoder_providers"] = tuple(decoder_providers or ())
        observed["encoder_session_options"] = encoder_session_options
        observed["decoder_session_options"] = decoder_session_options
        return type(
            "Runtime",
            (),
            {
                "_model": type("M", (), {"_create_state": staticmethod(lambda: object()), "_blank_idx": 0})(),
                "_new_decoder_step_inputs": staticmethod(lambda: object()),
                "_streaming_feature_buffer": type("FB", (), {"chunk_size_samples": 160, "feature_buffer_frames": 70})(),
                "_encoder_inputs": {
                    "cache_last_channel": type("I", (), {"shape": [1, 24, 4, 1024]})(),
                    "cache_last_time": type("I", (), {"shape": [1, 24, 1024, 3]})(),
                },
                "_streaming": type("S", (), {"last_channel_cache_size": 4, "pre_encode_cache_size": (0, 0, 4)})(),
            },
        )()

    monkeypatch.setattr(
        "parakeet_run.providers.resolve_onnxruntime_providers_for_model_family",
        fake_resolve,
    )
    monkeypatch.setattr("parakeet_run.nemotron_onnx_backend.load_nemotron_onnx_asr_model", fake_load_model)

    session = streaming_module.NemotronCacheAwareStreamingSession(
        model_path=tmp_path / "nemotron-runtime",
        precision=Precision.fp32,
        provider=Provider.cpu,
        encoder_session_options=encoder_options,
        decoder_session_options=decoder_options,
        encoder_provider_names=("OpenVINOExecutionProvider", "CPUExecutionProvider"),
        decoder_provider_names=("CPUExecutionProvider",),
    )
    try:
        assert observed["encoder_providers"] == ("OpenVINOExecutionProvider", "CPUExecutionProvider")
        assert observed["decoder_providers"] == ("CPUExecutionProvider",)
        assert observed["encoder_session_options"] is encoder_options
        assert observed["decoder_session_options"] is decoder_options
    finally:
        session.close()


def test_nemotron_no_ort_streaming_session_reuses_cached_prototype_sequentially(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import parakeet_run.nemotron_no_ort_backend as no_ort_backend

    calls: list[Path] = []

    class FakeDirectEncoder:
        def reset(self) -> None:
            return None

    class FakeFeatureBuffer:
        chunk_size_samples = 160

    class FakePrototype:
        def __init__(self) -> None:
            self.direct_encoder = FakeDirectEncoder()
            self.decoder_state_shape = (
                np.zeros((2, 1, 4), dtype=np.float32),
                np.zeros((2, 1, 4), dtype=np.float32),
            )
            self.decoder_joint_mode = "ort"
            self.feature_buffer = FakeFeatureBuffer()
            self.sample_rate = 16000

        def reset_streaming_state(self) -> None:
            self.feature_buffer = FakeFeatureBuffer()
            self.direct_encoder.reset()

    def fake_build(*, model_path: Path, runtime_config=None):
        calls.append(model_path)
        return FakePrototype()

    monkeypatch.setattr(no_ort_backend, "_build_no_ort_live_prototype", fake_build)
    no_ort_backend._SHARED_STREAMING_PROTOTYPES.clear()

    session1 = no_ort_backend.NemotronNoOrtStreamingSession(
        model_path=tmp_path / "runtime",
        reuse_cached_prototype=True,
    )
    session1.close()
    session2 = no_ort_backend.NemotronNoOrtStreamingSession(
        model_path=tmp_path / "runtime",
        reuse_cached_prototype=True,
    )
    session2.close()

    assert calls == [tmp_path / "runtime"]


def test_nemotron_live_session_uses_vulkan_encoder_and_cpu_decoder_when_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}

    def fake_resolve(provider: Provider, *, model_family: ModelFamily):
        observed["provider"] = provider
        observed["model_family"] = model_family
        return type("Selection", (), {"providers": ("VulkanExecutionProvider",)})()

    def fake_load_model(*, model_path: Path, encoder_providers: list[str], decoder_providers: list[str] | None = None):
        observed["model_path"] = model_path
        observed["encoder_providers"] = tuple(encoder_providers)
        observed["decoder_providers"] = tuple(decoder_providers or ())
        return type(
            "Runtime",
            (),
            {
                "_model": type("M", (), {"_create_state": staticmethod(lambda: object()), "_blank_idx": 0})(),
                "_new_decoder_step_inputs": staticmethod(lambda: object()),
                "_streaming_feature_buffer": type("FB", (), {"chunk_size_samples": 160, "feature_buffer_frames": 70})(),
                "_encoder_inputs": {
                    "cache_last_channel": type("I", (), {"shape": [1, 24, 4, 1024]})(),
                    "cache_last_time": type("I", (), {"shape": [1, 24, 1024, 3]})(),
                },
                "_streaming": type("S", (), {"last_channel_cache_size": 4, "pre_encode_cache_size": (0, 0, 4)})(),
            },
        )()

    monkeypatch.setattr(
        "parakeet_run.providers.resolve_onnxruntime_providers_for_model_family",
        fake_resolve,
    )
    monkeypatch.setattr("parakeet_run.nemotron_onnx_backend.load_nemotron_onnx_asr_model", fake_load_model)

    session = streaming_module.NemotronCacheAwareStreamingSession(
        model_path=tmp_path / "nemotron-runtime",
        precision=Precision.fp32,
        provider=Provider.vulkan,
    )
    try:
        assert observed == {
            "provider": Provider.vulkan,
            "model_family": ModelFamily.nemotron_streaming,
            "model_path": tmp_path / "nemotron-runtime",
            "encoder_providers": ("VulkanExecutionProvider",),
            "decoder_providers": ("CPUExecutionProvider",),
        }
    finally:
        session.close()


def test_overlapping_window_streaming_defaults_match_throughput_tuned_contract() -> None:
    config = OverlappingWindowStreamConfig()

    assert config.left_context_secs == 0.0
    assert config.chunk_secs == 4.5
    assert config.right_context_secs == 0.25
    assert config.mutable_tail_tokens == 12


def test_overlapping_window_streaming_session_caches_default_onnx_runtime_per_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {"load_calls": 0, "transcribe_paths": []}
    runtime = OnnxModelRuntime(
        model=object(),
        model_path=tmp_path / "model",
        precision=Precision.fp32,
        provider="VulkanExecutionProvider",
        requested_provider=Provider.vulkan,
        available_providers=("VulkanExecutionProvider", "CPUExecutionProvider"),
        fallback_used=False,
        fallback_reason=None,
    )

    def fake_load_runtime(
        *, model_path: Path, precision: Precision, provider: Provider, model_family=ModelFamily.parakeet
    ):
        observed["load_calls"] = int(observed["load_calls"]) + 1
        observed["load_args"] = (model_path, precision, provider, model_family)
        return SimpleNamespace(runtime=runtime)

    def fake_transcribe_with_runtime(*, input_path: str, runtime: OnnxModelRuntime):
        observed["transcribe_paths"].append(input_path)
        observed["runtime"] = runtime
        return OnnxTranscription(
            input=input_path,
            text=f"text:{Path(input_path).name}",
            model_path=runtime.model_path,
            precision=runtime.precision,
            provider=runtime.provider,
            requested_provider=runtime.requested_provider,
            available_providers=runtime.available_providers,
            fallback_used=runtime.fallback_used,
            fallback_reason=runtime.fallback_reason,
        )

    monkeypatch.setattr("parakeet_run.onnx_backend.load_onnx_model_runtime", fake_load_runtime)
    monkeypatch.setattr("parakeet_run.onnx_backend.transcribe_with_runtime", fake_transcribe_with_runtime)

    session = streaming_module.OverlappingWindowStreamingSession(
        model_path=tmp_path / "model",
        precision=Precision.fp32,
        provider=Provider.vulkan,
        transcriber=transcribe_file,
        config=OverlappingWindowStreamConfig(),
    )
    try:
        first = session._transcribe_path("/tmp/one.wav")
        second = session._transcribe_path("/tmp/two.wav")
    finally:
        session.close()

    assert observed["load_calls"] == 1
    assert observed["load_args"] == (
        tmp_path / "model",
        Precision.fp32,
        Provider.vulkan,
        ModelFamily.parakeet,
    )
    assert observed["runtime"] is runtime
    assert observed["transcribe_paths"] == ["/tmp/one.wav", "/tmp/two.wav"]
    assert first.text == "text:one.wav"
    assert second.text == "text:two.wav"


def test_build_live_streaming_session_routes_parakeet_to_overlapping_window_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed: dict[str, object] = {}
    expected_session = object()
    transcriber = object()
    streaming_config = OverlappingWindowStreamConfig(enabled=True, left_context_secs=3.0, chunk_secs=1.0)

    def fake_overlapping_session(
        *,
        model_path: Path,
        precision: Precision,
        provider: Provider,
        transcriber,
        config: OverlappingWindowStreamConfig,
        suffix: str = ".wav",
    ):
        observed.update(
            {
                "model_path": model_path,
                "precision": precision,
                "provider": provider,
                "transcriber": transcriber,
                "config": config,
                "suffix": suffix,
            }
        )
        return expected_session

    monkeypatch.setattr(streaming_module, "OverlappingWindowStreamingSession", fake_overlapping_session)
    config = ServerConfig(
        model_path=tmp_path / "parakeet-runtime",
        model_family=ModelFamily.parakeet,
        provider=Provider.cpu,
        precision=Precision.fp32,
        overlapping_window_streaming=streaming_config,
    )

    session = build_live_streaming_session(config=config, transcriber=transcriber)

    assert session is expected_session
    assert observed == {
        "model_path": config.model_path,
        "precision": Precision.fp32,
        "provider": Provider.cpu,
        "transcriber": transcriber,
        "config": streaming_config,
        "suffix": ".wav",
    }
