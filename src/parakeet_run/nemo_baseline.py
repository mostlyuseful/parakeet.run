"""Utilities for lightweight NeMo-derived ASR fixture baselines."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parakeet_run.config import Provider
from parakeet_run.onnx_backend import OnnxTranscription
from parakeet_run.text_metrics import character_error_rate, normalize_transcript, word_error_rate

BASELINE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class NemoBaseline:
    """Committed NeMo transcript baseline for one audio fixture."""

    schema_version: int
    nemo_model_id: str
    nemo_version: str | None
    decoder: str
    head: str
    audio_id: str
    audio_path: str
    audio_sha256: str
    raw_transcript: str
    normalized_transcript: str
    generated_at_utc: str | None
    source: dict[str, Any]

    @classmethod
    def from_json(cls, path: Path) -> NemoBaseline:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            schema_version=int(data["schema_version"]),
            nemo_model_id=str(data["nemo_model_id"]),
            nemo_version=data.get("nemo_version"),
            decoder=str(data["decoder"]),
            head=str(data["head"]),
            audio_id=str(data["audio_id"]),
            audio_path=str(data["audio_path"]),
            audio_sha256=str(data["audio_sha256"]),
            raw_transcript=str(data["raw_transcript"]),
            normalized_transcript=str(data["normalized_transcript"]),
            generated_at_utc=data.get("generated_at_utc"),
            source=dict(data.get("source", {})),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "nemo_model_id": self.nemo_model_id,
            "nemo_version": self.nemo_version,
            "decoder": self.decoder,
            "head": self.head,
            "audio_id": self.audio_id,
            "audio_path": self.audio_path,
            "audio_sha256": self.audio_sha256,
            "raw_transcript": self.raw_transcript,
            "normalized_transcript": self.normalized_transcript,
            "generated_at_utc": self.generated_at_utc,
            "source": self.source,
        }


def sha256_file(path: Path) -> str:
    """Return the SHA256 hex digest for a local file."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_baseline(path: Path) -> NemoBaseline:
    """Load one baseline JSON artifact."""

    baseline = NemoBaseline.from_json(path)
    if baseline.schema_version != BASELINE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported NeMo baseline schema version {baseline.schema_version}; expected {BASELINE_SCHEMA_VERSION}"
        )
    return baseline


def write_baseline(path: Path, baseline: NemoBaseline) -> None:
    """Write one baseline JSON artifact with stable formatting."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline.to_json_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def format_baseline_mismatch(
    *,
    baseline: NemoBaseline,
    transcription: OnnxTranscription,
    baseline_path: Path,
) -> str:
    """Format exact baseline mismatch diagnostics for pytest output."""

    return "\n".join(
        [
            "ONNX transcript does not exactly match committed NeMo baseline",
            f"baseline path: {baseline_path}",
            f"baseline NeMo text: {baseline.raw_transcript!r}",
            f"ONNX text: {transcription.text!r}",
            f"normalized WER: {word_error_rate(baseline.raw_transcript, transcription.text):.6f}",
            f"normalized CER: {character_error_rate(baseline.raw_transcript, transcription.text):.6f}",
            f"selected provider: {transcription.provider}",
            f"requested provider: {transcription.requested_provider.value}",
            f"available providers: {', '.join(transcription.available_providers)}",
            f"model path: {transcription.model_path}",
            f"precision: {transcription.precision.value}",
            f"fallback used: {transcription.fallback_used}",
            f"fallback reason: {transcription.fallback_reason}",
            f"baseline model id: {baseline.nemo_model_id}",
            f"baseline decoder/head: {baseline.decoder}/{baseline.head}",
            f"baseline audio id: {baseline.audio_id}",
        ]
    )


def validate_baseline_for_audio(*, baseline: NemoBaseline, audio_path: Path) -> None:
    """Validate that a baseline matches its referenced audio and normalized text."""

    actual_sha256 = sha256_file(audio_path)
    if baseline.audio_sha256 != actual_sha256:
        raise ValueError(
            f"baseline audio SHA256 mismatch for {audio_path}: baseline={baseline.audio_sha256} actual={actual_sha256}"
        )
    expected_normalized = normalize_transcript(baseline.raw_transcript)
    if baseline.normalized_transcript != expected_normalized:
        raise ValueError(
            "baseline normalized transcript mismatch: "
            f"baseline={baseline.normalized_transcript!r} expected={expected_normalized!r}"
        )
    if baseline.schema_version != BASELINE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported NeMo baseline schema version {baseline.schema_version}; expected {BASELINE_SCHEMA_VERSION}"
        )


def assert_cpu_provider(transcription: OnnxTranscription) -> None:
    """Assert a transcription used the explicit CPU provider policy."""

    if transcription.requested_provider is not Provider.cpu or transcription.provider != "CPUExecutionProvider":
        raise AssertionError(
            f"expected explicit CPU transcription, got requested={transcription.requested_provider.value} "
            f"selected={transcription.provider}"
        )
