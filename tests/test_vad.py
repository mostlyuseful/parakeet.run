from __future__ import annotations

import numpy as np

from parakeet_run.vad import BackendVadConfig, SileroVadStream, StreamingPcm16Preprocessor, trim_frame_history


class _FakeVadModel:
    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = probabilities
        self._index = 0

    def infer(
        self,
        *,
        frame: np.ndarray,
        state: np.ndarray,
        context: np.ndarray,
        sample_rate: int,
    ) -> tuple[float, np.ndarray]:
        probability = self._probabilities[min(self._index, len(self._probabilities) - 1)]
        self._index += 1
        return probability, state


def _pcm_frame_bytes(frame_samples: int = 512) -> bytes:
    return (np.zeros(frame_samples, dtype=np.int16)).tobytes()


def test_silero_vad_stream_detects_start_and_end_after_configured_silence() -> None:
    stream = SileroVadStream(
        model=_FakeVadModel([0.8, 0.7, 0.1, 0.1]),
        config=BackendVadConfig(threshold=0.5, min_silence_duration_ms=32, speech_pad_ms=250),
    )

    results = stream.feed_pcm16le(_pcm_frame_bytes() * 4)

    assert len(results) == 4
    assert results[0].speech_started is True
    assert results[0].triggered is True
    assert results[1].triggered is True
    assert results[2].speech_ended is False
    assert results[3].speech_ended is True
    assert results[3].triggered is False


def test_trim_frame_history_keeps_only_latest_frames() -> None:
    assert trim_frame_history([b"a", b"b", b"c"], max_frames=2) == [b"b", b"c"]


def test_streaming_pcm16_preprocessor_removes_dc_offset() -> None:
    preprocessor = StreamingPcm16Preprocessor()
    samples = np.full(512, 1000, dtype=np.int16)

    processed = np.frombuffer(preprocessor.process_pcm16le(samples.tobytes()), dtype="<i2")

    assert abs(float(np.mean(processed))) <= 1.0
    assert int(np.max(np.abs(processed))) == 0


def test_streaming_pcm16_preprocessor_conservative_normalization() -> None:
    preprocessor = StreamingPcm16Preprocessor()
    samples = np.tile(np.array([-2000, 2000], dtype=np.int16), 256)

    processed = np.frombuffer(preprocessor.process_pcm16le(samples.tobytes()), dtype="<i2")

    assert int(np.max(np.abs(processed))) > 2000
    assert int(np.max(np.abs(processed))) <= int(0.50 * 32767) + 1


def test_streaming_pcm16_preprocessor_soft_noise_gate_and_odd_byte_remainder() -> None:
    preprocessor = StreamingPcm16Preprocessor()
    samples = np.tile(np.array([-30, 30], dtype=np.int16), 256)
    payload = samples.tobytes()

    first = preprocessor.process_pcm16le(payload[:1])
    processed = np.frombuffer(preprocessor.process_pcm16le(payload[1:]), dtype="<i2")

    assert first == b""
    assert preprocessor.pending_pcm_bytes == b""
    assert int(np.max(np.abs(processed))) < 30
