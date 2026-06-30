"""Backend VAD helpers for live microphone streaming."""

from __future__ import annotations

import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import onnxruntime as ort

SILERO_VAD_MODEL_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
)
SILERO_VAD_CACHE_PATH = Path.home() / ".cache" / "parakeet-run" / "vad" / "silero_vad.onnx"
SILERO_VAD_SAMPLE_RATE = 16_000
SILERO_VAD_FRAME_SAMPLES = 512
SILERO_VAD_CONTEXT_SAMPLES = 64
SILERO_VAD_STATE_SHAPE = (2, 1, 128)
SILERO_VAD_NEGATIVE_THRESHOLD_DELTA = 0.15


@dataclass(frozen=True)
class StreamingPcm16PreprocessorConfig:
    """Internal conservative PCM16 preprocessing defaults for backend VAD mic audio."""

    target_peak: float = 0.50
    max_gain: float = 4.0
    clipping_peak: float = 0.98
    min_peak_for_gain: float = 0.04
    noise_floor: float = 0.003
    noise_knee: float = 0.006

    def validate(self) -> None:
        if not 0.0 < self.target_peak <= 1.0:
            raise ValueError("target_peak must be in (0, 1]")
        if self.max_gain < 1.0:
            raise ValueError("max_gain must be at least 1")
        if not 0.0 < self.clipping_peak <= 1.0:
            raise ValueError("clipping_peak must be in (0, 1]")
        if self.min_peak_for_gain < 0.0:
            raise ValueError("min_peak_for_gain must be non-negative")
        if self.noise_floor < 0.0 or self.noise_knee < self.noise_floor:
            raise ValueError("noise gate thresholds must be non-negative and ordered")


class StreamingPcm16Preprocessor:
    """Small reversible PCM16 preprocessor for backend-VAD live microphone chunks.

    Processing is intentionally conservative and chunk-local:
    DC debias -> soft noise gate -> bounded peak normalization.  Odd byte
    remainders are buffered so chunk boundaries never corrupt PCM alignment.
    """

    def __init__(self, config: StreamingPcm16PreprocessorConfig | None = None) -> None:
        self._config = config or StreamingPcm16PreprocessorConfig()
        self._config.validate()
        self._pending = bytearray()

    def process_pcm16le(self, chunk: bytes) -> bytes:
        if not chunk:
            return b""
        self._pending.extend(chunk)
        process_len = len(self._pending) - (len(self._pending) % 2)
        if process_len <= 0:
            return b""
        raw = bytes(self._pending[:process_len])
        del self._pending[:process_len]
        samples_i16 = np.frombuffer(raw, dtype="<i2")
        if samples_i16.size == 0:
            return b""

        samples = samples_i16.astype(np.float32) / 32768.0
        samples = samples - float(np.mean(samples))
        samples = self._apply_soft_noise_gate(samples)
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak > 0.0:
            if peak >= self._config.min_peak_for_gain and peak < self._config.target_peak:
                gain = min(self._config.max_gain, self._config.target_peak / peak)
                samples = samples * gain
            elif peak > self._config.clipping_peak:
                samples = samples * (self._config.clipping_peak / peak)
        output = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2", copy=False)
        return output.tobytes()

    @property
    def pending_pcm_bytes(self) -> bytes:
        return bytes(self._pending)

    def reset(self) -> None:
        self._pending.clear()

    def _apply_soft_noise_gate(self, samples: np.ndarray) -> np.ndarray:
        floor = self._config.noise_floor
        knee = self._config.noise_knee
        if knee <= 0.0:
            return samples
        magnitude = np.abs(samples)
        scale = np.ones_like(samples, dtype=np.float32)
        scale[magnitude <= floor] = 0.0
        knee_mask = (magnitude > floor) & (magnitude < knee)
        if np.any(knee_mask):
            scale[knee_mask] = ((magnitude[knee_mask] - floor) / (knee - floor)).astype(np.float32)
        return samples * scale


@dataclass(frozen=True)
class BackendVadConfig:
    """Server-side VAD tuning for live microphone streaming."""

    enabled: bool = True
    threshold: float = 0.5
    min_silence_duration_ms: int = 600
    speech_pad_ms: int = 250
    sample_rate: int = SILERO_VAD_SAMPLE_RATE
    frame_samples: int = SILERO_VAD_FRAME_SAMPLES

    def validate(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("backend VAD threshold must be between 0 and 1")
        if self.min_silence_duration_ms < 0:
            raise ValueError("backend VAD min_silence_duration_ms must be at least 0")
        if self.speech_pad_ms < 0:
            raise ValueError("backend VAD speech_pad_ms must be at least 0")
        if self.sample_rate != SILERO_VAD_SAMPLE_RATE:
            raise ValueError(f"backend VAD currently requires {SILERO_VAD_SAMPLE_RATE}Hz PCM audio")
        if self.frame_samples != SILERO_VAD_FRAME_SAMPLES:
            raise ValueError(f"backend VAD currently requires {SILERO_VAD_FRAME_SAMPLES} samples per inference frame")

    @property
    def frame_bytes(self) -> int:
        return self.frame_samples * 2

    @property
    def pre_roll_frames(self) -> int:
        samples = int(round(self.sample_rate * self.speech_pad_ms / 1000.0))
        return max(1, (samples + self.frame_samples - 1) // self.frame_samples)


@dataclass(frozen=True)
class VadFrameResult:
    """Speech decision for one exact VAD frame."""

    frame_bytes: bytes
    speech_probability: float
    speech_started: bool
    speech_ended: bool
    triggered: bool


class SileroVadModel:
    """Shared ONNX Runtime session for Silero VAD inference."""

    def __init__(self, model_path: Path) -> None:
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
            sess_options=options,
        )

    def infer(
        self,
        *,
        frame: np.ndarray,
        state: np.ndarray,
        context: np.ndarray,
        sample_rate: int,
    ) -> tuple[float, np.ndarray]:
        inputs = {
            "input": np.concatenate([context, frame], axis=1).astype(np.float32, copy=False),
            "state": state.astype(np.float32, copy=False),
            "sr": np.array(sample_rate, dtype=np.int64),
        }
        out, next_state = self._session.run(None, inputs)
        probability = float(np.asarray(out).reshape(-1)[0])
        return probability, np.asarray(next_state, dtype=np.float32)


class SileroVadStream:
    """Stateful streaming Silero VAD processor for exact PCM16 frames."""

    def __init__(self, *, model: SileroVadModel, config: BackendVadConfig) -> None:
        config.validate()
        self._model = model
        self._config = config
        self._pcm_buffer = bytearray()
        self._state = np.zeros(SILERO_VAD_STATE_SHAPE, dtype=np.float32)
        self._context = np.zeros((1, SILERO_VAD_CONTEXT_SAMPLES), dtype=np.float32)
        self._triggered = False
        self._temp_end_sample = 0
        self._current_sample = 0
        self._min_silence_samples = int(round(config.sample_rate * config.min_silence_duration_ms / 1000.0))
        self._negative_threshold = max(0.0, config.threshold - SILERO_VAD_NEGATIVE_THRESHOLD_DELTA)

    def feed_pcm16le(self, chunk: bytes) -> list[VadFrameResult]:
        self._pcm_buffer.extend(chunk)
        results: list[VadFrameResult] = []
        while len(self._pcm_buffer) >= self._config.frame_bytes:
            frame_bytes = bytes(self._pcm_buffer[: self._config.frame_bytes])
            del self._pcm_buffer[: self._config.frame_bytes]
            results.append(self._infer_frame(frame_bytes))
        return results

    def reset(self) -> None:
        self._pcm_buffer.clear()
        self._state.fill(0.0)
        self._context.fill(0.0)
        self._triggered = False
        self._temp_end_sample = 0
        self._current_sample = 0

    @property
    def pending_pcm_bytes(self) -> bytes:
        return bytes(self._pcm_buffer)

    def _infer_frame(self, frame_bytes: bytes) -> VadFrameResult:
        samples = np.frombuffer(frame_bytes, dtype="<i2").astype(np.float32) / 32768.0
        frame = samples.reshape(1, self._config.frame_samples)
        probability, next_state = self._model.infer(
            frame=frame,
            state=self._state,
            context=self._context,
            sample_rate=self._config.sample_rate,
        )
        self._state = next_state
        self._context = frame[:, -SILERO_VAD_CONTEXT_SAMPLES:]
        self._current_sample += self._config.frame_samples

        if probability >= self._config.threshold and self._temp_end_sample:
            self._temp_end_sample = 0

        speech_started = False
        speech_ended = False
        if probability >= self._config.threshold and not self._triggered:
            self._triggered = True
            speech_started = True
        elif probability < self._negative_threshold and self._triggered:
            if not self._temp_end_sample:
                self._temp_end_sample = self._current_sample
            if self._current_sample - self._temp_end_sample >= self._min_silence_samples:
                self._temp_end_sample = 0
                self._triggered = False
                speech_ended = True

        return VadFrameResult(
            frame_bytes=frame_bytes,
            speech_probability=probability,
            speech_started=speech_started,
            speech_ended=speech_ended,
            triggered=self._triggered,
        )


_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: SileroVadModel | None = None


def get_silero_vad_model(*, model_path: Path = SILERO_VAD_CACHE_PATH) -> SileroVadModel:
    """Load and cache the shared Silero VAD ONNX model session."""

    global _CACHED_MODEL
    cached = _CACHED_MODEL
    if cached is not None:
        return cached
    with _MODEL_LOCK:
        if _CACHED_MODEL is None:
            _ensure_silero_vad_model(model_path)
            _CACHED_MODEL = SileroVadModel(model_path)
        return _CACHED_MODEL


def _ensure_silero_vad_model(model_path: Path) -> None:
    if model_path.is_file():
        return
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix="silero-vad-", suffix=".onnx", delete=False, dir=model_path.parent) as temp_file:
        temp_path = Path(temp_file.name)
    try:
        with urllib.request.urlopen(SILERO_VAD_MODEL_URL, timeout=30) as response:
            temp_path.write_bytes(response.read())
        temp_path.replace(model_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def trim_frame_history(frames: list[bytes], *, max_frames: int) -> list[bytes]:
    """Keep only the newest bounded number of raw PCM frames."""

    if len(frames) <= max_frames:
        return frames
    return frames[-max_frames:]
