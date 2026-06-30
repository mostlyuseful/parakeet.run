"""Streaming/pipe helpers for CLI simulation mode."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import wave
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Iterator, Protocol

import numpy as np

from parakeet_run.config import ModelFamily, ResolvedRuntimeConfig, Runtime
from parakeet_run.errors import AudioInputError
from parakeet_run.onnx_backend import OnnxTranscription
from parakeet_run.streaming_events import (
    StreamingTranscriptEvent,
    make_transcript_completed_event,
    make_transcript_delta_event,
)
from parakeet_run.streaming_merge import merge_overlapping_transcript

if TYPE_CHECKING:
    from parakeet_run.config import Precision, Provider
    from parakeet_run.server_config import ServerConfig

DEFAULT_STREAM_CHUNK_BYTES = 64 * 1024
DEFAULT_STREAM_MAX_BYTES = 512 * 1024 * 1024
MAX_WAV_HEADER_BYTES = 1024 * 1024


@dataclass(frozen=True)
class MaterializedStream:
    """A bounded, chunk-read stdin stream materialized for current backends."""

    path: Path
    byte_count: int
    chunk_count: int


@dataclass(frozen=True)
class OverlappingWindowStreamConfig:
    """Config for the first-pass overlapping-window streaming runtime."""

    enabled: bool = False
    left_context_secs: float = 0.0
    chunk_secs: float = 4.5
    right_context_secs: float = 0.25
    mutable_tail_tokens: int = 12

    def validate(self) -> None:
        if self.left_context_secs < 0:
            raise ValueError("left_context_secs must be at least 0")
        if self.chunk_secs <= 0:
            raise ValueError("chunk_secs must be greater than 0")
        if self.right_context_secs < 0:
            raise ValueError("right_context_secs must be at least 0")
        if self.mutable_tail_tokens < 1:
            raise ValueError("mutable_tail_tokens must be at least 1")


@dataclass(frozen=True)
class StreamingSessionStats:
    """Best-effort stream accounting for request logging."""

    byte_count: int
    chunk_count: int


class LiveStreamingSession(Protocol):
    path: Path

    @property
    def stats(self) -> StreamingSessionStats: ...

    def feed(self, chunk: bytes) -> list[StreamingTranscriptEvent]: ...

    def finalize(self) -> StreamingTranscriptEvent: ...

    def close(self) -> None: ...


class _WavStreamInspector:
    """Incrementally parse enough WAV header state to estimate buffered duration."""

    def __init__(self) -> None:
        self._header = bytearray()
        self.sample_rate: int | None = None
        self.channels: int | None = None
        self.sample_width_bytes: int | None = None
        self.block_align: int | None = None
        self.data_offset: int | None = None

    @property
    def ready(self) -> bool:
        return self.sample_rate is not None and self.block_align is not None and self.data_offset is not None

    def append(self, chunk: bytes) -> None:
        if self.ready:
            return
        remaining = max(0, MAX_WAV_HEADER_BYTES - len(self._header))
        if remaining <= 0:
            return
        self._header.extend(chunk[:remaining])
        self._parse()

    def duration_seconds(self, total_bytes: int) -> float | None:
        if not self.ready or self.sample_rate is None or self.block_align is None or self.data_offset is None:
            return None
        if self.sample_rate <= 0 or self.block_align <= 0:
            return None
        data_bytes = max(0, total_bytes - self.data_offset)
        return data_bytes / self.block_align / self.sample_rate

    def _parse(self) -> None:
        data = self._header
        if len(data) < 12:
            return
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            raise AudioInputError("unsupported or corrupt audio stream: expected a PCM WAV byte stream")
        offset = 12
        while offset + 8 <= len(data):
            chunk_id = bytes(data[offset : offset + 4])
            chunk_size = int.from_bytes(data[offset + 4 : offset + 8], "little")
            payload_start = offset + 8
            payload_end = payload_start + chunk_size
            padded_end = payload_end + (chunk_size % 2)
            if chunk_id == b"data":
                self.data_offset = payload_start
                if self.block_align is None and self.channels and self.sample_width_bytes:
                    self.block_align = self.channels * self.sample_width_bytes
                return
            if padded_end > len(data):
                return
            if chunk_id == b"fmt " and chunk_size >= 16:
                audio_format = int.from_bytes(data[payload_start : payload_start + 2], "little")
                self.channels = int.from_bytes(data[payload_start + 2 : payload_start + 4], "little")
                self.sample_rate = int.from_bytes(data[payload_start + 4 : payload_start + 8], "little")
                self.block_align = int.from_bytes(data[payload_start + 12 : payload_start + 14], "little")
                bits_per_sample = int.from_bytes(data[payload_start + 14 : payload_start + 16], "little")
                if audio_format != 1:
                    raise AudioInputError("unsupported WAV stream encoding: only PCM WAV is supported")
                if bits_per_sample % 8 != 0:
                    raise AudioInputError("unsupported WAV stream encoding: sample width must be byte-aligned")
                self.sample_width_bytes = bits_per_sample // 8
            offset = padded_end


class OverlappingWindowStreamingSession:
    """Low-latency text streaming via overlapping WAV windows."""

    def __init__(
        self,
        *,
        model_path: Path,
        precision: Precision,
        provider: Provider,
        transcriber: Callable[..., OnnxTranscription],
        config: OverlappingWindowStreamConfig,
        suffix: str = ".wav",
    ) -> None:
        config.validate()
        self._model_path = model_path
        self._precision = precision
        self._provider = provider
        self._transcriber = transcriber
        self._config = config
        self._cached_runtime = None
        try:
            from parakeet_run.onnx_backend import load_onnx_model_runtime
            from parakeet_run.onnx_backend import transcribe_file as default_onnx_transcriber

            if transcriber is default_onnx_transcriber:
                self._cached_runtime = load_onnx_model_runtime(
                    model_path=model_path,
                    precision=precision,
                    provider=provider,
                ).runtime
        except Exception:
            self._cached_runtime = None
        self._temp_file = tempfile.NamedTemporaryFile(prefix="parakeet-stream-", suffix=suffix, delete=False)
        self.path = Path(self._temp_file.name)
        self._byte_count = 0
        self._chunk_count = 0
        self._inspector = _WavStreamInspector()
        self._next_boundary_secs = config.chunk_secs
        self._running_text = ""
        self._last_model_chunk_observations: list[dict[str, object]] = []

    @property
    def stats(self) -> StreamingSessionStats:
        return StreamingSessionStats(byte_count=self._byte_count, chunk_count=self._chunk_count)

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
        return self._drain_available_deltas()

    def finalize(self) -> StreamingTranscriptEvent:
        self._temp_file.flush()
        self._finalize_wav_header()
        final_text = self._transcribe_path(str(self.path)).text
        return make_transcript_completed_event(final_text)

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

    def close(self) -> None:
        try:
            self._temp_file.close()
        finally:
            self.path.unlink(missing_ok=True)

    def _drain_available_deltas(self) -> list[StreamingTranscriptEvent]:
        duration_seconds = self._inspector.duration_seconds(self._byte_count)
        if duration_seconds is None:
            return []

        events: list[StreamingTranscriptEvent] = []
        while duration_seconds >= self._next_boundary_secs + self._config.right_context_secs:
            window_end_secs = self._next_boundary_secs + self._config.right_context_secs
            window_start_secs = max(0.0, self._next_boundary_secs - self._config.left_context_secs)
            chunk_started = time.perf_counter()
            window_text, write_seconds, transcribe_seconds = self._transcribe_window(window_start_secs, window_end_secs)
            merge_started = time.perf_counter()
            merged_text = merge_overlapping_transcript(
                self._running_text,
                window_text,
                mutable_tail_tokens=self._config.mutable_tail_tokens,
            )
            merge_seconds = time.perf_counter() - merge_started
            emitted_delta = merged_text != self._running_text
            if emitted_delta:
                self._running_text = merged_text
                events.append(make_transcript_delta_event(self._running_text))
            self._last_model_chunk_observations.append(
                {
                    "model_chunk_index": len(self._last_model_chunk_observations) + 1,
                    "window_start_seconds": window_start_secs,
                    "window_end_seconds": window_end_secs,
                    "audio_buffered_seconds": duration_seconds,
                    "window_write_wall_seconds": write_seconds,
                    "window_transcribe_wall_seconds": transcribe_seconds,
                    "merge_wall_seconds": merge_seconds,
                    "chunk_total_wall_seconds": time.perf_counter() - chunk_started,
                    "delta_emitted": emitted_delta,
                    "rendered_text_chars": len(merged_text),
                }
            )
            self._next_boundary_secs += self._config.chunk_secs
        return events

    def _transcribe_window(self, start_secs: float, end_secs: float) -> tuple[str, float, float]:
        start_ms = int(round(start_secs * 1000))
        end_ms = int(round(end_secs * 1000))
        temp = tempfile.NamedTemporaryFile(
            prefix=f"parakeet-window-{start_ms}-{end_ms}-",
            suffix=".wav",
            delete=False,
        )
        temp_path = Path(temp.name)
        temp.close()
        try:
            write_started = time.perf_counter()
            self._write_window_wav(start_secs=start_secs, end_secs=end_secs, destination=temp_path)
            write_seconds = time.perf_counter() - write_started
            transcribe_started = time.perf_counter()
            text = self._transcribe_path(str(temp_path)).text
            transcribe_seconds = time.perf_counter() - transcribe_started
            return text, write_seconds, transcribe_seconds
        finally:
            temp_path.unlink(missing_ok=True)

    def _transcribe_path(self, input_path: str):
        if self._cached_runtime is not None:
            from parakeet_run.onnx_backend import transcribe_with_runtime

            return transcribe_with_runtime(input_path=input_path, runtime=self._cached_runtime)
        return self._transcriber(
            input_path=input_path,
            model_path=self._model_path,
            precision=self._precision,
            provider=self._provider,
        )

    def _write_window_wav(self, *, start_secs: float, end_secs: float, destination: Path) -> None:
        if not self._inspector.ready or self._inspector.sample_rate is None or self._inspector.data_offset is None:
            raise AudioInputError("streaming WAV header is incomplete; cannot create an overlapping window yet")
        if (
            self._inspector.channels is None
            or self._inspector.sample_width_bytes is None
            or self._inspector.block_align is None
        ):
            raise AudioInputError(
                "streaming WAV format metadata is incomplete; cannot create an overlapping window yet"
            )

        start_frame = max(0, int(start_secs * self._inspector.sample_rate))
        end_frame = max(start_frame, int(end_secs * self._inspector.sample_rate))
        byte_start = self._inspector.data_offset + start_frame * self._inspector.block_align
        byte_end = self._inspector.data_offset + end_frame * self._inspector.block_align
        available_byte_end = min(byte_end, self._byte_count)

        with self.path.open("rb") as source:
            source.seek(byte_start)
            frames = source.read(max(0, available_byte_end - byte_start))
        with wave.open(str(destination), "wb") as output:
            output.setnchannels(self._inspector.channels)
            output.setsampwidth(self._inspector.sample_width_bytes)
            output.setframerate(self._inspector.sample_rate)
            output.writeframes(frames)


class _AudioBufferer:
    def __init__(self, *, sample_rate: int, buffer_size_in_secs: float) -> None:
        from parakeet_run.optional_deps import require_torch

        self._torch = require_torch(purpose="Nemotron cache-aware streaming")
        self.buffer_size = int(round(buffer_size_in_secs * sample_rate))
        self.sample_buffer = self._torch.zeros(self.buffer_size, dtype=self._torch.float32)

    def update(self, audio: np.ndarray) -> None:
        audio_tensor = self._torch.from_numpy(audio)
        audio_size = int(audio_tensor.shape[0])
        if audio_size > self.buffer_size:
            raise ValueError(f"frame size ({audio_size}) exceeds buffer size ({self.buffer_size})")
        self.sample_buffer[:-audio_size] = self.sample_buffer[audio_size:].clone()
        self.sample_buffer[-audio_size:] = audio_tensor.clone()

    def get_buffer(self):
        return self.sample_buffer.clone()


class _CacheFeatureBufferer:
    def __init__(
        self, *, model: object, sample_rate: int, buffer_size_in_secs: float, chunk_size_in_secs: float
    ) -> None:
        from parakeet_run.optional_deps import require_omegaconf, require_torch

        self._torch = require_torch(purpose="Nemotron cache-aware streaming")
        omegaconf = require_omegaconf(purpose="Nemotron cache-aware streaming")
        preprocessor_cfg = omegaconf.OmegaConf.to_container(model.cfg.preprocessor, resolve=True)
        if not isinstance(preprocessor_cfg, dict):
            raise ValueError("unexpected NeMo preprocessor config shape")
        self._sample_rate = sample_rate
        self._chunk_size_in_secs = chunk_size_in_secs
        self._n_feat = int(preprocessor_cfg["features"])
        self._timestep_duration = float(preprocessor_cfg["window_stride"])
        self._n_chunk_look_back = int(round(self._timestep_duration * sample_rate))
        self._chunk_size = int(round(chunk_size_in_secs * sample_rate))
        self._sample_buffer = _AudioBufferer(sample_rate=sample_rate, buffer_size_in_secs=buffer_size_in_secs)
        self._feature_buffer_len = int(round(buffer_size_in_secs / self._timestep_duration))
        self._feature_chunk_len = int(round(chunk_size_in_secs / self._timestep_duration))
        self._feature_buffer = self._torch.full(
            [self._n_feat, self._feature_buffer_len],
            -16.635,
            dtype=self._torch.float32,
            device=model.device,
        )
        preprocessor_cfg["dither"] = 0.0
        preprocessor_cfg["pad_to"] = 0
        preprocessor_cfg["normalize"] = "None"
        self._preprocessor = model.from_config_dict(preprocessor_cfg).to(model.device)
        self._device = model.device

    @property
    def chunk_size_samples(self) -> int:
        return self._chunk_size

    def update(self, audio: np.ndarray) -> None:
        self._sample_buffer.update(audio)
        samples = self._sample_buffer.get_buffer()[-(self._n_chunk_look_back + self._chunk_size) :]
        samples = samples.unsqueeze(0).to(self._device)
        sample_lengths = self._torch.tensor([samples.shape[1]], device=self._device)
        features, _ = self._preprocessor(input_signal=samples, length=sample_lengths)
        features = features.squeeze(0)
        if (diff := features.shape[1] - self._feature_chunk_len - 1) > 0:
            features = features[:, :-diff]
        self._feature_buffer[:, : -self._feature_chunk_len] = self._feature_buffer[:, self._feature_chunk_len :].clone()
        self._feature_buffer[:, -self._feature_chunk_len :] = features[:, -self._feature_chunk_len :].clone()

    def get_feature_buffer(self):
        return self._feature_buffer.clone()


class NemotronCacheAwareStreamingSession:
    """True cache-aware Nemotron streaming session backed by the standalone ONNX runtime on CPU."""

    def __init__(
        self,
        *,
        model_path: Path,
        precision: Precision,
        provider: Provider,
        suffix: str = ".wav",
        encoder_session_options: object | None = None,
        decoder_session_options: object | None = None,
        encoder_provider_names: Sequence[str] | None = None,
        decoder_provider_names: Sequence[str] | None = None,
        runtime_config: ResolvedRuntimeConfig | None = None,
    ) -> None:
        del precision
        from parakeet_run.nemotron_onnx_backend import load_nemotron_onnx_asr_model
        from parakeet_run.providers import resolve_onnxruntime_providers_for_model_family

        resolved_providers = list(
            encoder_provider_names
            if encoder_provider_names is not None
            else resolve_onnxruntime_providers_for_model_family(
                provider,
                model_family=ModelFamily.nemotron_streaming,
            ).providers
        )
        resolved_decoder_providers = list(decoder_provider_names or ["CPUExecutionProvider"])
        loader_kwargs: dict[str, object] = {
            "model_path": model_path,
            "encoder_providers": resolved_providers,
            "decoder_providers": resolved_decoder_providers,
        }
        if runtime_config is not None:
            loader_kwargs["runtime_config"] = runtime_config
        if encoder_session_options is not None:
            loader_kwargs["encoder_session_options"] = encoder_session_options
        if decoder_session_options is not None:
            loader_kwargs["decoder_session_options"] = decoder_session_options
        self._runtime = load_nemotron_onnx_asr_model(**loader_kwargs)
        self._temp_file = tempfile.NamedTemporaryFile(prefix="parakeet-nemotron-stream-", suffix=suffix, delete=False)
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
        self._state = self._runtime._model._create_state()
        self._blank = self._runtime._model._blank_idx
        self._decoder_inputs = self._runtime._new_decoder_step_inputs()
        self._feature_buffer = self._runtime._streaming_feature_buffer
        self._chunk_size_samples = self._feature_buffer.chunk_size_samples
        self._feature_buffer_length = np.array([self._feature_buffer.feature_buffer_frames], dtype=np.int64)
        self._cache_last_channel = np.zeros(
            (
                1,
                int(self._runtime._encoder_inputs["cache_last_channel"].shape[1]),
                self._runtime._streaming.last_channel_cache_size,
                int(self._runtime._encoder_inputs["cache_last_channel"].shape[3]),
            ),
            dtype=np.float32,
        )
        self._cache_last_time = np.zeros(
            (
                1,
                int(self._runtime._encoder_inputs["cache_last_time"].shape[1]),
                int(self._runtime._encoder_inputs["cache_last_time"].shape[2]),
                max(self._runtime._streaming.pre_encode_cache_size[-1] - 1, 0),
            ),
            dtype=np.float32,
        )
        self._cache_last_channel_len = np.zeros((1,), dtype=np.int64)
        self._last_model_chunk_observations: list[dict[str, object]] = []
        if os.environ.get("PARAKEET_NEMOTRON_DISABLE_STREAMING_WARMUP") != "1":
            self._warm_encoder_sessions()

    @property
    def stats(self) -> StreamingSessionStats:
        return StreamingSessionStats(byte_count=self._byte_count, chunk_count=self._chunk_count)

    @property
    def model_chunk_observations(self) -> list[dict[str, object]]:
        return list(self._last_model_chunk_observations)

    def _warm_encoder_sessions(self) -> None:
        """Warm ORT encoder sessions without advancing live streaming state.

        ORT's first call can include substantial graph/JIT/allocation work. For live dictation this is
        model readiness time, not spoken-audio-to-visible-text latency, so run disposable zero-input
        probes during session construction and keep the real cache/token state untouched.
        """

        if not hasattr(self._runtime, "_run_encoder"):
            return
        if getattr(self._runtime, "_encoder_session_step0", None) is None:
            step0_model_path = getattr(self._runtime, "_encoder_session_step0_model_path", None)
            if step0_model_path is not None:
                import onnxruntime as ort

                self._runtime._encoder_session_step0 = ort.InferenceSession(
                    str(step0_model_path),
                    sess_options=getattr(self._runtime, "_encoder_session_options", None),
                    providers=getattr(self._runtime, "_encoder_providers", None),
                )
        features = np.zeros_like(self._feature_buffer.get_feature_buffer())
        feed = {
            "audio_signal": features,
            "length": self._feature_buffer_length.copy(),
            "cache_last_channel": np.zeros_like(self._cache_last_channel),
            "cache_last_time": np.zeros_like(self._cache_last_time),
            "cache_last_channel_len": np.zeros_like(self._cache_last_channel_len),
        }
        output_names = [
            "outputs",
            "encoded_lengths",
            "cache_last_channel_next",
            "cache_last_time_next",
            "cache_last_channel_next_len",
        ]
        self._runtime._run_encoder(output_names, feed, is_first_chunk=True)
        self._runtime._run_encoder(output_names, feed, is_first_chunk=False)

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
            raise AudioInputError("stream ended with an incomplete 16-bit PCM frame")
        self._drain_available_deltas(final=True)
        return make_transcript_completed_event(self._running_text)

    def close(self) -> None:
        try:
            self._temp_file.close()
        finally:
            self.path.unlink(missing_ok=True)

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
        if self._inspector.sample_rate != self._runtime._sample_rate:
            raise AudioInputError(
                f"Nemotron live streaming requires {self._runtime._sample_rate}Hz WAV input; "
                f"got {self._inspector.sample_rate}Hz. Use upload transcription or browser-normalized file streaming."
            )
        if self._inspector.channels != 1 or self._inspector.sample_width_bytes != 2:
            raise AudioInputError(
                "Nemotron live streaming requires 16-bit mono PCM WAV input. "
                "Use upload transcription or browser-normalized file streaming."
            )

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
            is_first_chunk = self._frame_offset == 0
            encoder_started = time.perf_counter()
            encoded, encoded_lengths, self._cache_last_channel, self._cache_last_time, self._cache_last_channel_len = (
                self._runtime._run_encoder(
                    [
                        "outputs",
                        "encoded_lengths",
                        "cache_last_channel_next",
                        "cache_last_time_next",
                        "cache_last_channel_next_len",
                    ],
                    {
                        "audio_signal": features,
                        "length": self._feature_buffer_length,
                        "cache_last_channel": self._cache_last_channel,
                        "cache_last_time": self._cache_last_time,
                        "cache_last_channel_len": self._cache_last_channel_len,
                    },
                    is_first_chunk=is_first_chunk,
                )
            )
            encoder_finished = time.perf_counter()
            prompt_started = time.perf_counter()
            prompt_encoded = self._runtime._apply_prompt_conditioning_to_valid_frames(
                encoded.transpose(0, 2, 1),
                encoded_lengths,
            )
            prompt_finished = time.perf_counter()
            tokens_before_chunk = len(self._tokens)
            decoder_joint_calls = 0
            decoder_joint_wall_seconds = 0.0
            for local_t in range(int(encoded_lengths[0])):
                emitted = 0
                while True:
                    decoder_started = time.perf_counter()
                    logits, _, next_state = self._runtime._decode_impl(
                        self._runtime._decoder_joint_session,
                        self._blank,
                        self._tokens,
                        self._state,
                        prompt_encoded[0, local_t],
                        decoder_inputs=self._decoder_inputs,
                    )
                    decoder_joint_wall_seconds += time.perf_counter() - decoder_started
                    decoder_joint_calls += 1
                    token = int(logits.argmax())
                    if token == self._blank:
                        break
                    self._state = next_state
                    self._tokens.append(token)
                    self._timestamps.append(self._frame_offset + local_t)
                    emitted += 1
                    if emitted >= int(self._runtime._model.config.get("max_tokens_per_step", 10)):
                        break
            self._frame_offset += int(encoded_lengths[0])
            from parakeet_run.nemotron_onnx_backend import _normalize_nemotron_output_text

            render_started = time.perf_counter()
            text = self._runtime._model._decode_tokens(self._tokens, self._timestamps, None).text
            text = _normalize_nemotron_output_text(text)
            render_seconds = time.perf_counter() - render_started
            rendered_text_chars = len(text)
            self._last_model_chunk_observations.append(
                {
                    "model_chunk_index": len(self._last_model_chunk_observations) + 1,
                    "is_first_chunk": is_first_chunk,
                    "feature_update_wall_seconds": feature_seconds,
                    "encoder_wall_seconds": encoder_finished - encoder_started,
                    "encoded_lengths": tuple(int(value) for value in encoded_lengths.reshape(-1)),
                    "prompt_conditioning_wall_seconds": prompt_finished - prompt_started,
                    "decoder_joint_calls": decoder_joint_calls,
                    "decoder_joint_wall_seconds": decoder_joint_wall_seconds,
                    "render_text_wall_seconds": render_seconds,
                    "chunk_total_wall_seconds": time.perf_counter() - chunk_started,
                    "new_tokens": len(self._tokens) - tokens_before_chunk,
                    "cumulative_tokens": len(self._tokens),
                    "rendered_text_chars": rendered_text_chars,
                }
            )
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


def build_live_streaming_session(
    *,
    config: ServerConfig,
    transcriber: Callable[..., OnnxTranscription],
    suffix: str = ".wav",
    streaming_config: OverlappingWindowStreamConfig | None = None,
) -> LiveStreamingSession:
    if config.model_family is ModelFamily.nemotron_streaming:
        if config.runtime is Runtime.nemotron_no_ort:
            from parakeet_run.nemotron_no_ort_backend import NemotronNoOrtStreamingSession

            kwargs = {
                "model_path": config.model_path,
                "suffix": suffix,
                "reuse_cached_prototype": True,
            }
            if config.runtime_config is not None:
                kwargs["runtime_config"] = config.runtime_config
            return NemotronNoOrtStreamingSession(**kwargs)
        kwargs = {
            "model_path": config.model_path,
            "precision": config.precision,
            "provider": config.provider,
            "suffix": suffix,
        }
        if config.runtime_config is not None:
            kwargs["runtime_config"] = config.runtime_config
        return NemotronCacheAwareStreamingSession(**kwargs)
    return OverlappingWindowStreamingSession(
        model_path=config.model_path,
        precision=config.precision,
        provider=config.provider,
        transcriber=transcriber,
        config=streaming_config or config.overlapping_window_streaming,
        suffix=suffix,
    )


@contextmanager
def materialize_stdin_wav(
    *,
    stdin: BinaryIO | None = None,
    chunk_bytes: int = DEFAULT_STREAM_CHUNK_BYTES,
    max_bytes: int = DEFAULT_STREAM_MAX_BYTES,
) -> Iterator[MaterializedStream]:
    """Read stdin incrementally into a temporary WAV file for backend reuse.

    The current ONNX backend accepts filesystem paths, not stateful streaming
    tensors. This helper therefore performs an honest streaming simulation: it
    reads pipe input in bounded chunks, spills to a temporary file instead of
    accumulating bytes in memory, enforces a maximum stream size, and lets the
    existing backend transcribe the completed WAV after EOF.
    """

    if chunk_bytes < 1:
        raise ValueError("stream chunk size must be at least 1 byte")
    if max_bytes < 1:
        raise ValueError("stream max bytes must be at least 1 byte")

    source = stdin or getattr(sys.stdin, "buffer", sys.stdin)
    byte_count = 0
    chunk_count = 0
    temp_file = tempfile.NamedTemporaryFile(prefix="parakeet-stdin-", suffix=".wav", delete=False)
    temp_path = Path(temp_file.name)
    try:
        with temp_file:
            while True:
                chunk = source.read(chunk_bytes)
                if not chunk:
                    break
                if isinstance(chunk, str):
                    chunk = chunk.encode()
                byte_count += len(chunk)
                if byte_count > max_bytes:
                    raise AudioInputError(
                        f"stdin stream exceeded maximum size of {max_bytes} bytes; "
                        "write audio to a file or split long streams into smaller chunks"
                    )
                chunk_count += 1
                temp_file.write(chunk)
        if byte_count == 0:
            raise AudioInputError("empty stdin audio stream; pipe a WAV stream or pass an audio file path")
        yield MaterializedStream(path=temp_path, byte_count=byte_count, chunk_count=chunk_count)
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
