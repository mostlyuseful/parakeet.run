"""Nemotron no-ORT runtime adapters for server integration."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from parakeet_run.config import Precision, Provider, ResolvedRuntimeConfig, applied_runtime_env
from parakeet_run.nemotron_no_ort_live import (
    DirectCppNoOrtEncoderLivePrototype,
    decode_step_native_argmax,
    decode_step_native_full_logits,
    decode_step_ort,
    decode_tokens,
)
from parakeet_run.onnx_backend import OnnxTranscription
from parakeet_run.streaming_events import (
    StreamingTranscriptEvent,
    make_transcript_completed_event,
    make_transcript_delta_event,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_ARTIFACT_DIR = REPO_ROOT / ".tmp/nemotron-cpp-int4-graph-plan/artifact"
_DEFAULT_EXTENSION_BUILD_DIR = REPO_ROOT / ".tmp/nemotron-int4-mixed-release-extension-build"
_DEFAULT_WEIGHT_MODE = "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant"
_DEFAULT_DECODER_JOINT_ARTIFACT_DIR = REPO_ROOT / ".tmp/nemotron-decoder-joint/artifact"
_DEFAULT_DECODER_JOINT_RETURN_MODE = "argmax"


@dataclass
class _SharedStreamingPrototype:
    prototype: DirectCppNoOrtEncoderLivePrototype
    lock: threading.Lock


_SHARED_STREAMING_PROTOTYPES: dict[tuple[str, tuple[tuple[str, str], ...]], _SharedStreamingPrototype] = {}
_SHARED_STREAMING_PROTOTYPES_LOCK = threading.Lock()


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


def _build_no_ort_live_prototype(
    *, model_path: Path, runtime_config: ResolvedRuntimeConfig | None = None
) -> DirectCppNoOrtEncoderLivePrototype:
    with applied_runtime_env(runtime_config):
        return DirectCppNoOrtEncoderLivePrototype(
            model_path=model_path,
            artifact_path=_env_path("PARAKEET_NEMOTRON_NO_ORT_ARTIFACT_DIR", _DEFAULT_ARTIFACT_DIR),
            extension_build_dir=_env_path("PARAKEET_NEMOTRON_NO_ORT_EXTENSION_BUILD_DIR", _DEFAULT_EXTENSION_BUILD_DIR),
            weight_mode=_env_str("PARAKEET_NEMOTRON_NO_ORT_WEIGHT_MODE", _DEFAULT_WEIGHT_MODE),
            native_decoder_joint_artifact_dir=_env_path(
                "PARAKEET_NEMOTRON_NO_ORT_DECODER_JOINT_ARTIFACT_DIR", _DEFAULT_DECODER_JOINT_ARTIFACT_DIR
            ),
            native_decoder_joint_return_mode=_env_str(
                "PARAKEET_NEMOTRON_NO_ORT_DECODER_JOINT_RETURN_MODE", _DEFAULT_DECODER_JOINT_RETURN_MODE
            ),
            runtime_config=runtime_config,
        )


def _shared_streaming_prototype_key(
    *, model_path: Path, runtime_config: ResolvedRuntimeConfig | None = None
) -> tuple[str, tuple[tuple[str, str], ...]]:
    env_items = tuple(sorted((runtime_config.env_overrides() if runtime_config is not None else {}).items()))
    return str(model_path.resolve()), env_items


def get_shared_no_ort_streaming_prototype(
    *, model_path: Path, runtime_config: ResolvedRuntimeConfig | None = None
) -> _SharedStreamingPrototype:
    key = _shared_streaming_prototype_key(model_path=model_path, runtime_config=runtime_config)
    shared = _SHARED_STREAMING_PROTOTYPES.get(key)
    if shared is None:
        with _SHARED_STREAMING_PROTOTYPES_LOCK:
            shared = _SHARED_STREAMING_PROTOTYPES.get(key)
            if shared is None:
                shared = _SharedStreamingPrototype(
                    prototype=_build_no_ort_live_prototype(model_path=model_path, runtime_config=runtime_config),
                    lock=threading.Lock(),
                )
                _SHARED_STREAMING_PROTOTYPES[key] = shared
    return shared


def warm_shared_no_ort_streaming_prototype(
    *, model_path: Path, runtime_config: ResolvedRuntimeConfig | None = None
) -> None:
    get_shared_no_ort_streaming_prototype(
        model_path=model_path,
        runtime_config=runtime_config,
    )


class NemotronNoOrtBatchAdapter:
    """Thin path-based ASR adapter for the draft no-ORT Nemotron runtime."""

    def __init__(self, *, model_path: Path, runtime_config: ResolvedRuntimeConfig | None = None) -> None:
        self._prototype = _build_no_ort_live_prototype(model_path=model_path, runtime_config=runtime_config)

    def recognize(self, input_path: str) -> str:
        result = self._prototype.recognize(Path(input_path))
        return str(result["transcript"])


class NemotronNoOrtStreamingSession:
    """Draft live streaming session backed by the direct C++ no-ORT prototype."""

    def __init__(
        self,
        *,
        model_path: Path,
        suffix: str = ".wav",
        runtime_config: ResolvedRuntimeConfig | None = None,
        reuse_cached_prototype: bool = False,
    ) -> None:
        import tempfile

        from parakeet_run.nemotron_onnx_backend import _NemotronDecoderStepInputs
        from parakeet_run.streaming import StreamingSessionStats, _WavStreamInspector

        self._StreamingSessionStats = StreamingSessionStats
        self._WavStreamInspector = _WavStreamInspector
        self._shared_prototype_lock: threading.Lock | None = None
        if reuse_cached_prototype:
            shared = get_shared_no_ort_streaming_prototype(model_path=model_path, runtime_config=runtime_config)
            if shared.lock.acquire(blocking=False):
                self._shared_prototype_lock = shared.lock
                self._prototype = shared.prototype
            else:
                self._prototype = _build_no_ort_live_prototype(model_path=model_path, runtime_config=runtime_config)
        else:
            self._prototype = _build_no_ort_live_prototype(model_path=model_path, runtime_config=runtime_config)
        self._prototype.reset_streaming_state()
        self._temp_file = tempfile.NamedTemporaryFile(
            prefix="parakeet-nemotron-no-ort-stream-", suffix=suffix, delete=False
        )
        self.path = Path(self._temp_file.name)
        self._byte_count = 0
        self._chunk_count = 0
        self._inspector = _WavStreamInspector()
        self._header_bytes = bytearray()
        self._payload_started = False
        self._byte_remainder = bytearray()
        self._pending_samples = np.array([], dtype=np.float32)
        self._running_text = ""
        self._frame_offset = 0
        self._tokens: list[int] = []
        self._timestamps: list[int] = []
        self._state = (
            np.array(self._prototype.decoder_state_shape[0], copy=True),
            np.array(self._prototype.decoder_state_shape[1], copy=True),
        )
        self._decoder_inputs = _NemotronDecoderStepInputs() if self._prototype.decoder_joint_mode == "ort" else None
        self._feature_buffer = self._prototype.feature_buffer
        self._chunk_size_samples = self._feature_buffer.chunk_size_samples
        self._last_model_chunk_observations: list[dict[str, object]] = []

    @property
    def stats(self):
        return self._StreamingSessionStats(byte_count=self._byte_count, chunk_count=self._chunk_count)

    @property
    def model_chunk_observations(self) -> list[dict[str, object]]:
        return list(self._last_model_chunk_observations)

    def feed(self, chunk: bytes) -> list[StreamingTranscriptEvent]:
        if not chunk:
            return []
        self._temp_file.write(chunk)
        self._temp_file.flush()
        self._byte_count += len(chunk)
        self._chunk_count += 1
        self._inspector.append(chunk)
        payload_chunk = self._extract_payload_chunk(chunk)
        if payload_chunk is not None:
            self._append_payload_chunk(payload_chunk)
        return self._drain_available_deltas(final=False)

    def finalize(self) -> StreamingTranscriptEvent:
        self._temp_file.flush()
        self._finalize_wav_header()
        if self._byte_remainder:
            raise ValueError("stream ended with an incomplete 16-bit PCM frame")
        self._drain_available_deltas(final=True)
        return make_transcript_completed_event(self._running_text)

    def close(self) -> None:
        try:
            self._temp_file.close()
        finally:
            self.path.unlink(missing_ok=True)
            if self._shared_prototype_lock is not None:
                self._shared_prototype_lock.release()
                self._shared_prototype_lock = None

    def _extract_payload_chunk(self, chunk: bytes) -> bytes | None:
        if self._payload_started:
            return chunk
        self._header_bytes.extend(chunk)
        if (
            not self._inspector.ready
            or self._inspector.data_offset is None
            or len(self._header_bytes) < self._inspector.data_offset
        ):
            return None
        self._validate_stream_audio_contract()
        payload_chunk = bytes(self._header_bytes[self._inspector.data_offset :])
        self._header_bytes.clear()
        self._payload_started = True
        return payload_chunk

    def _validate_stream_audio_contract(self) -> None:
        if self._inspector.sample_rate != self._prototype.sample_rate:
            raise ValueError(
                f"Nemotron no-ORT live streaming requires {self._prototype.sample_rate}Hz WAV input; "
                f"got {self._inspector.sample_rate}Hz"
            )
        if self._inspector.channels != 1 or self._inspector.sample_width_bytes != 2:
            raise ValueError("Nemotron no-ORT live streaming requires 16-bit mono PCM WAV input")

    def _append_payload_chunk(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._byte_remainder.extend(chunk)
        complete_bytes = len(self._byte_remainder) - (len(self._byte_remainder) % 2)
        if complete_bytes <= 0:
            return
        pcm_bytes = bytes(self._byte_remainder[:complete_bytes])
        del self._byte_remainder[:complete_bytes]
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            return
        self._pending_samples = np.concatenate((self._pending_samples, audio))

    def _drain_available_deltas(self, *, final: bool) -> list[StreamingTranscriptEvent]:
        events: list[StreamingTranscriptEvent] = []
        while self._pending_samples.size >= self._chunk_size_samples or (final and self._pending_samples.size > 0):
            chunk_started = time.perf_counter()
            if self._pending_samples.size >= self._chunk_size_samples:
                audio_chunk = self._pending_samples[: self._chunk_size_samples]
                self._pending_samples = self._pending_samples[self._chunk_size_samples :]
            else:
                pad_width = self._chunk_size_samples - self._pending_samples.size
                audio_chunk = np.pad(self._pending_samples, (0, pad_width))
                self._pending_samples = np.array([], dtype=np.float32)
            feature_started = time.perf_counter()
            self._feature_buffer.update(audio_chunk)
            features = self._feature_buffer.get_feature_buffer()
            feature_seconds = time.perf_counter() - feature_started
            encoded_result = self._prototype.run_direct_encoder(features=features)
            encoded = encoded_result["outputs"]
            encoded_lengths = encoded_result["encoded_lengths"]
            prompt_started = time.perf_counter()
            prompt_encoded = self._prototype.apply_prompt_conditioning_to_valid_frames(
                encoded.transpose(0, 2, 1),
                encoded_lengths,
            )
            prompt_seconds = time.perf_counter() - prompt_started
            tokens_before_chunk = len(self._tokens)
            decoder_joint_calls = 0
            decoder_joint_wall_seconds = 0.0
            for local_t in range(int(encoded_lengths[0])):
                if self._prototype.decoder_joint_step is not None:
                    self._prototype.decoder_joint_step.clear_enc_proj_cache()
                emitted = 0
                while True:
                    decoder_started = time.perf_counter()
                    if self._prototype.decoder_joint_mode == "native":
                        if self._prototype.native_decoder_joint_return_mode == "argmax":
                            token, _top_logit, next_state = decode_step_native_argmax(
                                self._prototype.decoder_joint_step,
                                blank_idx=self._prototype.blank_idx,
                                prev_tokens=self._tokens,
                                prev_state=self._state,
                                encoder_out=prompt_encoded[0, local_t],
                            )
                        else:
                            logits, next_state = decode_step_native_full_logits(
                                self._prototype.decoder_joint_step,
                                blank_idx=self._prototype.blank_idx,
                                prev_tokens=self._tokens,
                                prev_state=self._state,
                                encoder_out=prompt_encoded[0, local_t],
                            )
                            token = int(logits.argmax())
                    else:
                        logits, next_state = decode_step_ort(
                            self._prototype.decoder_joint_session,
                            blank_idx=self._prototype.blank_idx,
                            prev_tokens=self._tokens,
                            prev_state=self._state,
                            encoder_out=prompt_encoded[0, local_t],
                            decoder_inputs=self._decoder_inputs,
                        )
                        token = int(logits.argmax())
                    decoder_joint_wall_seconds += time.perf_counter() - decoder_started
                    decoder_joint_calls += 1
                    if token == self._prototype.blank_idx:
                        break
                    self._state = next_state
                    self._tokens.append(token)
                    self._timestamps.append(self._frame_offset + local_t)
                    emitted += 1
                    if emitted >= int(self._prototype.config.get("max_tokens_per_step", 10)):
                        break
            self._frame_offset += int(encoded_lengths[0])
            render_started = time.perf_counter()
            text = decode_tokens(self._prototype.vocab, self._tokens)
            render_seconds = time.perf_counter() - render_started
            observation: dict[str, object] = {
                "model_chunk_index": len(self._last_model_chunk_observations) + 1,
                "feature_update_wall_seconds": feature_seconds,
                "encoder_wall_seconds": float(encoded_result["encoder_ms"]) / 1000.0,
                "encoded_lengths": tuple(int(value) for value in encoded_lengths.reshape(-1)),
                "prompt_conditioning_wall_seconds": prompt_seconds,
                "decoder_joint_calls": decoder_joint_calls,
                "decoder_joint_wall_seconds": decoder_joint_wall_seconds,
                "render_text_wall_seconds": render_seconds,
                "chunk_total_wall_seconds": time.perf_counter() - chunk_started,
                "new_tokens": len(self._tokens) - tokens_before_chunk,
                "cumulative_tokens": len(self._tokens),
                "rendered_text_chars": len(text),
            }
            if "encoder_profile_ms" in encoded_result:
                observation["encoder_profile_ms"] = encoded_result["encoder_profile_ms"]
            self._last_model_chunk_observations.append(observation)
            if text != self._running_text:
                self._running_text = text
                if text:
                    events.append(make_transcript_delta_event(text))
        return events

    def _finalize_wav_header(self) -> None:
        if self._inspector.data_offset is None or self._byte_count < self._inspector.data_offset:
            return
        riff_size = self._byte_count - 8
        data_size = self._byte_count - self._inspector.data_offset
        if riff_size < 0 or data_size < 0:
            return
        with self.path.open("r+b") as stream_file:
            stream_file.seek(4)
            stream_file.write(int(riff_size).to_bytes(4, "little", signed=False))
            stream_file.seek(self._inspector.data_offset - 4)
            stream_file.write(int(data_size).to_bytes(4, "little", signed=False))


def load_nemotron_no_ort_asr_model(
    *, model_path: Path, runtime_config: ResolvedRuntimeConfig | None = None
) -> NemotronNoOrtBatchAdapter:
    return NemotronNoOrtBatchAdapter(model_path=model_path, runtime_config=runtime_config)


def transcribe_file_no_ort(*, input_path: str, model_path: Path, provider: Provider) -> OnnxTranscription:
    if provider is not Provider.cpu:
        raise ValueError("Nemotron no-ORT runtime currently supports only CPU provider")
    model = load_nemotron_no_ort_asr_model(model_path=model_path)
    text = model.recognize(input_path)
    return OnnxTranscription(
        input=input_path,
        text=text,
        model_path=model_path,
        precision=Precision.fp32,
        provider="nemotron-no-ort",
        requested_provider=provider,
        available_providers=("nemotron-no-ort",),
        fallback_used=False,
        fallback_reason=None,
    )
