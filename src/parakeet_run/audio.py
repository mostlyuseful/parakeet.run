"""Audio loading helpers."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

from parakeet_run.errors import AudioInputError


@dataclass(frozen=True)
class WavInfo:
    """Minimal WAV metadata needed by the initial CLI smoke path."""

    path: Path
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return self.frame_count / self.sample_rate


def load_wav_info(path: Path) -> WavInfo:
    """Load basic WAV metadata using the Python standard library."""

    if not path.exists():
        raise AudioInputError(f"audio file does not exist: {path}")
    try:
        with wave.open(str(path), "rb") as wav_file:
            info = WavInfo(
                path=path,
                sample_rate=wav_file.getframerate(),
                channels=wav_file.getnchannels(),
                sample_width_bytes=wav_file.getsampwidth(),
                frame_count=wav_file.getnframes(),
            )
    except (wave.Error, EOFError) as exc:
        raise AudioInputError(
            f"unsupported or corrupt audio file: {path}. "
            "Use a PCM WAV file or convert it with ffmpeg, for example: "
            "ffmpeg -i input.ext -ar 16000 -ac 1 output.wav"
        ) from exc

    if info.frame_count <= 0:
        raise AudioInputError(f"empty audio file: {path}. Provide a non-empty WAV file.")
    return info
