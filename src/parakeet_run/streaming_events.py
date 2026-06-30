"""Streaming transcript event models and payload helpers."""

from __future__ import annotations

from dataclasses import dataclass

OVERLAPPING_WINDOW_PARTIAL_NOTE = "overlapping-window partial transcript; final completion remains authoritative"


@dataclass(frozen=True)
class StreamingTranscriptEvent:
    """Structured streaming update emitted by a streaming session."""

    event: str
    text: str
    final: bool
    partial: bool | None = None
    note: str | None = None

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {"text": self.text, "final": self.final}
        if self.partial is not None:
            payload["partial"] = self.partial
        if self.note is not None:
            payload["note"] = self.note
        return payload


def make_transcript_delta_event(text: str) -> StreamingTranscriptEvent:
    return StreamingTranscriptEvent(
        event="transcript.delta",
        text=text,
        final=False,
        partial=True,
        note=OVERLAPPING_WINDOW_PARTIAL_NOTE,
    )


def make_transcript_completed_event(text: str) -> StreamingTranscriptEvent:
    return StreamingTranscriptEvent(event="transcript.completed", text=text, final=True)
