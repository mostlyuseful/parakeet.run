"""Deterministic mock transcription backend for CLI smoke tests."""

from __future__ import annotations

from pathlib import Path

from parakeet_run.audio import load_wav_info
from parakeet_run.config import STDIN_MARKER


def transcribe(input_ref: str) -> str:
    """Return deterministic mock transcript text for a WAV file or stdin marker."""

    if input_ref == STDIN_MARKER:
        return "mock transcript for <stdin>"

    path = Path(input_ref)
    info = load_wav_info(path)
    return (
        f"mock transcript for {info.path.name} "
        f"({info.duration_seconds:.2f}s, {info.sample_rate} Hz, {info.channels} ch)"
    )
