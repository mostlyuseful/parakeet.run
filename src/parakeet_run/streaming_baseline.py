"""Streaming transcript baseline helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parakeet_run.nemo_baseline import sha256_file
from parakeet_run.text_metrics import normalize_transcript

STREAMING_BASELINE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class StreamingBaseline:
    """Streaming transcript/event baseline for one audio fixture."""

    schema_version: int
    model_id: str
    nemo_version: str | None
    audio_id: str
    audio_path: str
    audio_sha256: str
    chunk_schedule: list[dict[str, Any]]
    events: list[dict[str, Any]]
    final_text: str
    normalized_final_text: str
    token_ids: list[int] | None
    eou_events: list[dict[str, Any]]
    eob_events: list[dict[str, Any]]
    generated_at_utc: str | None
    source: dict[str, Any]
    limitations: list[str]

    @classmethod
    def from_json(cls, path: Path) -> StreamingBaseline:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            schema_version=int(data["schema_version"]),
            model_id=str(data["model_id"]),
            nemo_version=data.get("nemo_version"),
            audio_id=str(data["audio_id"]),
            audio_path=str(data["audio_path"]),
            audio_sha256=str(data["audio_sha256"]),
            chunk_schedule=list(data["chunk_schedule"]),
            events=list(data["events"]),
            final_text=str(data["final_text"]),
            normalized_final_text=str(data["normalized_final_text"]),
            token_ids=data.get("token_ids"),
            eou_events=list(data.get("eou_events", [])),
            eob_events=list(data.get("eob_events", [])),
            generated_at_utc=data.get("generated_at_utc"),
            source=dict(data.get("source", {})),
            limitations=list(data.get("limitations", [])),
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "nemo_version": self.nemo_version,
            "audio_id": self.audio_id,
            "audio_path": self.audio_path,
            "audio_sha256": self.audio_sha256,
            "chunk_schedule": self.chunk_schedule,
            "events": self.events,
            "final_text": self.final_text,
            "normalized_final_text": self.normalized_final_text,
            "token_ids": self.token_ids,
            "eou_events": self.eou_events,
            "eob_events": self.eob_events,
            "generated_at_utc": self.generated_at_utc,
            "source": self.source,
            "limitations": self.limitations,
        }


def build_byte_chunk_schedule(audio_path: Path, *, chunk_size_bytes: int) -> list[dict[str, Any]]:
    """Build a deterministic byte chunk schedule for a fixture."""

    if chunk_size_bytes < 1:
        raise ValueError("chunk size must be at least 1 byte")
    size = audio_path.stat().st_size
    chunks = []
    start = 0
    index = 0
    while start < size:
        end = min(size, start + chunk_size_bytes)
        chunks.append(
            {
                "index": index,
                "start_byte": start,
                "end_byte": end,
                "size_bytes": end - start,
                "final": end == size,
            }
        )
        start = end
        index += 1
    return chunks


def coarse_streaming_events(final_text: str) -> list[dict[str, Any]]:
    """Return the current coarse SSE event sequence for a final transcript."""

    return [
        {
            "event": "transcript.delta",
            "data": {
                "text": final_text,
                "final": False,
                "partial": False,
                "note": "stateful partial decoding is unavailable; emitting a coarse final-text delta",
            },
        },
        {"event": "transcript.completed", "data": {"text": final_text, "final": True}},
    ]


def build_streaming_baseline(
    *,
    audio_path: Path,
    final_text: str,
    model_id: str,
    nemo_version: str | None,
    chunk_size_bytes: int,
    generated_at_utc: str | None,
    source: dict[str, Any],
    limitations: list[str],
) -> StreamingBaseline:
    """Build a streaming baseline for the current coarse EOF streaming behavior."""

    return StreamingBaseline(
        schema_version=STREAMING_BASELINE_SCHEMA_VERSION,
        model_id=model_id,
        nemo_version=nemo_version,
        audio_id=audio_path.stem,
        audio_path=str(audio_path),
        audio_sha256=sha256_file(audio_path),
        chunk_schedule=build_byte_chunk_schedule(audio_path, chunk_size_bytes=chunk_size_bytes),
        events=coarse_streaming_events(final_text),
        final_text=final_text,
        normalized_final_text=normalize_transcript(final_text),
        token_ids=None,
        eou_events=[],
        eob_events=[],
        generated_at_utc=generated_at_utc,
        source=source,
        limitations=limitations,
    )


def write_streaming_baseline(path: Path, baseline: StreamingBaseline) -> None:
    """Write a streaming baseline JSON artifact."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline.to_json_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_streaming_baseline(path: Path) -> StreamingBaseline:
    """Load a streaming baseline JSON artifact."""

    baseline = StreamingBaseline.from_json(path)
    if baseline.schema_version != STREAMING_BASELINE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported streaming baseline schema version {baseline.schema_version}; "
            f"expected {STREAMING_BASELINE_SCHEMA_VERSION}"
        )
    return baseline


def validate_streaming_baseline_for_audio(*, baseline: StreamingBaseline, audio_path: Path) -> None:
    """Validate a streaming baseline against the fixture audio and transcript normalization."""

    actual_sha256 = sha256_file(audio_path)
    if baseline.audio_sha256 != actual_sha256:
        raise ValueError(
            f"streaming baseline audio SHA256 mismatch for {audio_path}: "
            f"baseline={baseline.audio_sha256} actual={actual_sha256}"
        )
    expected_normalized = normalize_transcript(baseline.final_text)
    if baseline.normalized_final_text != expected_normalized:
        raise ValueError(
            "streaming baseline normalized final text mismatch: "
            f"baseline={baseline.normalized_final_text!r} expected={expected_normalized!r}"
        )


def parse_sse_events(text: str) -> list[dict[str, Any]]:
    """Parse a simple SSE response into event/data dictionaries."""

    events = []
    for block in text.strip().split("\n\n"):
        event_name = None
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data_lines.append(line.removeprefix("data: "))
        if event_name is not None:
            events.append({"event": event_name, "data": json.loads("\n".join(data_lines))})
    return events


def compare_streaming_events(expected: list[dict[str, Any]], actual: list[dict[str, Any]]) -> list[str]:
    """Return human-readable mismatches between expected and actual SSE events."""

    mismatches = []
    if len(expected) != len(actual):
        mismatches.append(f"event count mismatch: expected={len(expected)} actual={len(actual)}")
    for index, (expected_event, actual_event) in enumerate(zip(expected, actual, strict=False)):
        if expected_event != actual_event:
            mismatches.append(
                f"event[{index}] mismatch: expected={json.dumps(expected_event, sort_keys=True)} "
                f"actual={json.dumps(actual_event, sort_keys=True)}"
            )
    return mismatches
