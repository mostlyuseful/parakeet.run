#!/usr/bin/env python
"""Calibrate direct in-process Nemotron live dictation UX from WAV input.

This tool exercises ``NemotronCacheAwareStreamingSession`` directly, without an
HTTP server, and optionally paces WAV bytes according to the audio clock. It is
intended to complement fixture RTF profiling with product-facing observations:
first delta latency, update cadence, whether synchronous processing falls behind
real-time input, process CPU load, memory, and final transcript quality.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from parakeet_run.audio import load_wav_info
from parakeet_run.benchmark import collect_environment_metadata
from parakeet_run.config import Precision, Provider
from parakeet_run.nemotron_onnx_backend import (
    NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV,
    NEMOTRON_TORCH_NUM_THREADS_ENV,
)
from parakeet_run.streaming import NemotronCacheAwareStreamingSession
from parakeet_run.text_metrics import character_error_rate, normalize_transcript, word_error_rate

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_PATHS = (
    REPO_ROOT / "tests" / "fixtures" / "librispeech_dummy_1272-128104-0000.wav",
    REPO_ROOT / "tests" / "fixtures" / "librispeech_dummy_1272-128104-0004.wav",
)
PRACTICAL_TARGET_RTF = 0.25
LATE_UPDATE_THRESHOLD_SECONDS = 0.25


@dataclass(frozen=True)
class WavDataLayout:
    data_offset: int
    data_bytes: int
    byte_rate: int


@dataclass(frozen=True)
class DictationEventObservation:
    event: str
    wall_seconds: float
    audio_clock_seconds: float
    text_chars: int
    final: bool


@dataclass(frozen=True)
class DictationUxRun:
    input: str
    mode: str
    exactness: str
    audio_duration_seconds: float
    paced: bool
    chunk_ms: float
    chunk_bytes: int
    feed_chunks: int
    delta_events: int
    first_delta_wall_seconds: float | None
    first_nonempty_delta_wall_seconds: float | None
    completed_wall_seconds: float
    processing_wall_seconds: float
    realtime_factor_processing: float
    speedup_needed_for_rtf_0_25: float
    max_realtime_lag_seconds: float
    final_realtime_lag_seconds: float
    late_feed_chunks: int
    process_cpu_seconds: float
    process_cpu_to_wall_ratio: float
    max_rss_mb: float
    loadavg_start: tuple[float, float, float] | None
    loadavg_end: tuple[float, float, float] | None
    transcript: str
    transcript_chars: int
    normalized_reference_match: bool | None
    wer: float | None
    cer: float | None
    events: tuple[DictationEventObservation, ...]


@dataclass(frozen=True)
class DictationUxSummary:
    input: str
    modes: tuple[str, ...]
    audio_duration_seconds: float
    best_processing_rtf: float
    lowest_first_nonempty_delta_wall_seconds: float | None
    max_final_realtime_lag_seconds: float
    notes: tuple[str, ...]


@dataclass(frozen=True)
class DictationUxReport:
    backend: str
    scenario: str
    model_path: str
    practical_target_rtf: float
    runs: tuple[DictationUxRun, ...]
    summaries: tuple[DictationUxSummary, ...]
    environment: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_reference(path: Path) -> str | None:
    reference_path = path.with_suffix(".txt")
    if not reference_path.is_file():
        return None
    return reference_path.read_text(encoding="utf-8").strip()


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def _max_rss_mb() -> float:
    # Linux reports ru_maxrss in KiB; this project targets Linux for local runtime work.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _loadavg() -> tuple[float, float, float] | None:
    try:
        return tuple(float(value) for value in os.getloadavg())
    except OSError:
        return None


def _read_u32le(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], "little")


def wav_data_layout(path: Path) -> WavDataLayout:
    """Return the byte layout needed to map file chunks to the WAV audio clock."""

    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"expected RIFF/WAVE PCM input: {path}")

    cursor = 12
    byte_rate: int | None = None
    data_offset: int | None = None
    data_bytes: int | None = None
    while cursor + 8 <= len(data):
        chunk_id = data[cursor : cursor + 4]
        chunk_size = _read_u32le(data, cursor + 4)
        chunk_data_start = cursor + 8
        chunk_data_end = chunk_data_start + chunk_size
        if chunk_data_end > len(data):
            raise ValueError(f"truncated WAV chunk {chunk_id!r} in {path}")
        if chunk_id == b"fmt ":
            if chunk_size < 16:
                raise ValueError(f"invalid fmt chunk in {path}")
            byte_rate = _read_u32le(data, chunk_data_start + 8)
        elif chunk_id == b"data":
            data_offset = chunk_data_start
            data_bytes = chunk_size
            break
        cursor = chunk_data_end + (chunk_size % 2)

    if byte_rate is None or byte_rate <= 0:
        raise ValueError(f"missing valid WAV byte_rate in {path}")
    if data_offset is None or data_bytes is None:
        raise ValueError(f"missing WAV data chunk in {path}")
    return WavDataLayout(data_offset=data_offset, data_bytes=data_bytes, byte_rate=byte_rate)


def audio_payload_bytes_for_file_chunk(*, offset: int, chunk_size: int, layout: WavDataLayout) -> int:
    start = max(offset, layout.data_offset)
    end = min(offset + chunk_size, layout.data_offset + layout.data_bytes)
    return max(0, end - start)


def chunk_bytes_for_audio_ms(layout: WavDataLayout, chunk_ms: float) -> int:
    if chunk_ms <= 0:
        raise ValueError("chunk_ms must be positive")
    audio_bytes = max(1, int(round(layout.byte_rate * chunk_ms / 1000.0)))
    # Keep PCM frame alignment for ordinary 16-bit mono input while still allowing headers in the first chunk.
    return max(2, audio_bytes - (audio_bytes % 2))


def _event_name(event: Any) -> str:
    value = getattr(event, "event", None)
    if value is not None:
        return str(value)
    value = getattr(event, "type", None)
    return str(value) if value is not None else type(event).__name__


def _event_text(event: Any) -> str:
    data = getattr(event, "data", None)
    if isinstance(data, dict):
        text = data.get("text")
        return text if isinstance(text, str) else ""
    text = getattr(event, "text", None)
    return text if isinstance(text, str) else ""


def _event_final(event: Any) -> bool:
    data = getattr(event, "data", None)
    if isinstance(data, dict):
        return bool(data.get("final", False))
    return bool(getattr(event, "final", False))


def run_dictation_ux_once(
    *,
    model_path: Path,
    audio_path: Path,
    mode: str,
    exactness: str,
    chunk_ms: float,
    pace: bool,
) -> DictationUxRun:
    audio_info = load_wav_info(audio_path)
    audio_bytes = audio_path.read_bytes()
    layout = wav_data_layout(audio_path)
    chunk_bytes = chunk_bytes_for_audio_ms(layout, chunk_ms)
    reference = _read_reference(audio_path)
    normalized_reference = normalize_transcript(reference) if reference is not None else None

    loadavg_start = _loadavg()
    cpu_start = _cpu_seconds()
    session = NemotronCacheAwareStreamingSession(
        model_path=model_path,
        precision=Precision.fp32,
        provider=Provider.cpu,
    )

    events: list[DictationEventObservation] = []
    feed_chunks = 0
    delta_events = 0
    first_delta_wall: float | None = None
    first_nonempty_delta_wall: float | None = None
    max_lag = 0.0
    late_chunks = 0
    cumulative_audio_bytes = 0
    processing_wall = 0.0
    started = time.perf_counter()
    try:
        for offset in range(0, len(audio_bytes), chunk_bytes):
            chunk = audio_bytes[offset : offset + chunk_bytes]
            payload_bytes = audio_payload_bytes_for_file_chunk(offset=offset, chunk_size=len(chunk), layout=layout)
            cumulative_audio_bytes += payload_bytes
            audio_clock = cumulative_audio_bytes / layout.byte_rate
            due = started + audio_clock
            if pace:
                sleep_seconds = due - time.perf_counter()
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

            feed_started = time.perf_counter()
            emitted = session.feed(chunk)
            feed_finished = time.perf_counter()
            processing_wall += feed_finished - feed_started
            feed_chunks += 1

            lag = max(0.0, feed_finished - due)
            max_lag = max(max_lag, lag)
            if lag > LATE_UPDATE_THRESHOLD_SECONDS:
                late_chunks += 1

            for event in emitted:
                wall_seconds = feed_finished - started
                text = _event_text(event)
                final = _event_final(event)
                name = _event_name(event)
                events.append(
                    DictationEventObservation(
                        event=name,
                        wall_seconds=wall_seconds,
                        audio_clock_seconds=audio_clock,
                        text_chars=len(text),
                        final=final,
                    )
                )
                if "delta" in name:
                    delta_events += 1
                    if first_delta_wall is None:
                        first_delta_wall = wall_seconds
                    if text and first_nonempty_delta_wall is None:
                        first_nonempty_delta_wall = wall_seconds

        finalize_started = time.perf_counter()
        completed = session.finalize()
        finalize_finished = time.perf_counter()
        processing_wall += finalize_finished - finalize_started
        completed_wall = finalize_finished - started
        final_lag = max(0.0, completed_wall - audio_info.duration_seconds)
        transcript = _event_text(completed)
        events.append(
            DictationEventObservation(
                event=_event_name(completed),
                wall_seconds=completed_wall,
                audio_clock_seconds=audio_info.duration_seconds,
                text_chars=len(transcript),
                final=True,
            )
        )
    finally:
        session.close()

    cpu_seconds = _cpu_seconds() - cpu_start
    loadavg_end = _loadavg()
    normalized_transcript = normalize_transcript(transcript)
    wer = word_error_rate(normalized_reference, normalized_transcript) if normalized_reference is not None else None
    cer = (
        character_error_rate(normalized_reference, normalized_transcript) if normalized_reference is not None else None
    )
    processing_rtf = processing_wall / audio_info.duration_seconds if audio_info.duration_seconds > 0 else float("inf")
    return DictationUxRun(
        input=str(audio_path),
        mode=mode,
        exactness=exactness,
        audio_duration_seconds=audio_info.duration_seconds,
        paced=pace,
        chunk_ms=chunk_ms,
        chunk_bytes=chunk_bytes,
        feed_chunks=feed_chunks,
        delta_events=delta_events,
        first_delta_wall_seconds=first_delta_wall,
        first_nonempty_delta_wall_seconds=first_nonempty_delta_wall,
        completed_wall_seconds=completed_wall,
        processing_wall_seconds=processing_wall,
        realtime_factor_processing=processing_rtf,
        speedup_needed_for_rtf_0_25=processing_rtf / PRACTICAL_TARGET_RTF,
        max_realtime_lag_seconds=max_lag,
        final_realtime_lag_seconds=final_lag,
        late_feed_chunks=late_chunks,
        process_cpu_seconds=cpu_seconds,
        process_cpu_to_wall_ratio=cpu_seconds / completed_wall if completed_wall > 0 else float("inf"),
        max_rss_mb=_max_rss_mb(),
        loadavg_start=loadavg_start,
        loadavg_end=loadavg_end,
        transcript=transcript,
        transcript_chars=len(transcript),
        normalized_reference_match=(
            normalized_transcript == normalized_reference if normalized_reference is not None else None
        ),
        wer=wer,
        cer=cer,
        events=tuple(events),
    )


def summarize_runs(runs: tuple[DictationUxRun, ...]) -> tuple[DictationUxSummary, ...]:
    by_input: dict[str, list[DictationUxRun]] = {}
    for run in runs:
        by_input.setdefault(run.input, []).append(run)
    summaries: list[DictationUxSummary] = []
    for input_path, input_runs in by_input.items():
        first_nonempty = [
            r.first_nonempty_delta_wall_seconds for r in input_runs if r.first_nonempty_delta_wall_seconds
        ]
        notes: list[str] = []
        best_rtf = min(r.realtime_factor_processing for r in input_runs)
        if best_rtf <= PRACTICAL_TARGET_RTF:
            notes.append("at least one mode reached the practical processing RTF target")
        else:
            notes.append("no mode reached the practical processing RTF target")
        if any(r.final_realtime_lag_seconds > LATE_UPDATE_THRESHOLD_SECONDS for r in input_runs):
            notes.append("at least one mode finished behind the real-time audio clock")
        else:
            notes.append("all modes completed within the real-time audio clock tolerance")
        summaries.append(
            DictationUxSummary(
                input=input_path,
                modes=tuple(r.mode for r in input_runs),
                audio_duration_seconds=input_runs[0].audio_duration_seconds,
                best_processing_rtf=best_rtf,
                lowest_first_nonempty_delta_wall_seconds=min(first_nonempty) if first_nonempty else None,
                max_final_realtime_lag_seconds=max(r.final_realtime_lag_seconds for r in input_runs),
                notes=tuple(notes),
            )
        )
    return tuple(summaries)


def build_report(
    *,
    model_path: Path,
    scenario: str,
    runs: tuple[DictationUxRun, ...],
) -> DictationUxReport:
    environment = collect_environment_metadata()
    environment.update(
        {
            "nemotron_torch_num_threads_env": os.environ.get(NEMOTRON_TORCH_NUM_THREADS_ENV),
            "nemotron_torch_num_interop_threads_env": os.environ.get(NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV),
            "dictation_timing_note": (
                "processing_wall_seconds sums synchronous feed/finalize inference time; "
                "completed_wall_seconds includes real-time pacing when enabled"
            ),
        }
    )
    return DictationUxReport(
        backend="nemotron-direct-dictation-ux",
        scenario=scenario,
        model_path=str(model_path),
        practical_target_rtf=PRACTICAL_TARGET_RTF,
        runs=runs,
        summaries=summarize_runs(runs),
        environment=environment,
    )


def _fmt_optional(value: float | None, *, precision: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{precision}f}"


def format_markdown_report(report: DictationUxReport) -> str:
    lines = [
        "# Nemotron real dictation UX calibration report",
        "",
        f"Scenario: {report.scenario}",
        f"Model path: `{report.model_path}`",
        f"Practical processing RTF target: `{report.practical_target_rtf:.3f}`",
        "",
        "## Environment",
        "",
    ]
    for key in (
        "power_source",
        "cpu_scaling_governor",
        "platform_profile",
        "onnxruntime_version",
        "nemotron_torch_num_threads_env",
        "nemotron_torch_num_interop_threads_env",
        "python",
        "platform",
    ):
        lines.append(f"- {key}: `{report.environment.get(key)}`")

    lines += [
        "",
        "## Runs",
        "",
        "| Mode | Exactness | Input | Processing wall / RTF | Completed wall | First non-empty delta | "
        "Max lag | Final lag | Late chunks | CPU/wall | RSS MB | WER | CER | Ref match |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for run in report.runs:
        lines.append(
            "| "
            f"`{run.mode}` | {run.exactness} | `{Path(run.input).name}` | "
            f"`{run.processing_wall_seconds:.4f}s / {run.realtime_factor_processing:.4f}` | "
            f"`{run.completed_wall_seconds:.4f}s` | "
            f"`{_fmt_optional(run.first_nonempty_delta_wall_seconds)}` | "
            f"`{run.max_realtime_lag_seconds:.4f}s` | "
            f"`{run.final_realtime_lag_seconds:.4f}s` | "
            f"`{run.late_feed_chunks}` | "
            f"`{run.process_cpu_to_wall_ratio:.3f}` | "
            f"`{run.max_rss_mb:.1f}` | "
            f"`{_fmt_optional(run.wer)}` | "
            f"`{_fmt_optional(run.cer)}` | "
            f"`{run.normalized_reference_match}` |"
        )

    lines += ["", "## Summaries", ""]
    for summary in report.summaries:
        lines += [
            f"### `{Path(summary.input).name}`",
            "",
            f"- modes: `{', '.join(summary.modes)}`",
            f"- audio duration: `{summary.audio_duration_seconds:.3f}s`",
            f"- best processing RTF: `{summary.best_processing_rtf:.4f}`",
            "- lowest first non-empty delta wall time: "
            f"`{_fmt_optional(summary.lowest_first_nonempty_delta_wall_seconds)}`",
            f"- max final real-time lag: `{summary.max_final_realtime_lag_seconds:.4f}s`",
        ]
        for note in summary.notes:
            lines.append(f"- {note}")
        lines.append("")

    lines += ["## Final transcripts", ""]
    for run in report.runs:
        lines += [f"### `{run.mode}` / `{Path(run.input).name}`", "", run.transcript or "_(empty)_", ""]
    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_paths", nargs="*", type=Path, default=list(DEFAULT_AUDIO_PATHS))
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--mode", default="exact-cpu", help="Short label for this UX candidate")
    parser.add_argument("--non-exact", action="store_true", help="Label the run as non-exact/approximate")
    parser.add_argument("--chunk-ms", type=float, default=250.0, help="Input byte chunk size expressed as audio ms")
    parser.add_argument(
        "--no-pace",
        action="store_true",
        help="Feed chunks as fast as possible instead of real-time pacing",
    )
    parser.add_argument("--scenario", default="file-backed direct in-process live dictation simulation from WAV")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of Markdown")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exactness = "non-exact" if args.non_exact else "exact"
    runs = tuple(
        run_dictation_ux_once(
            model_path=args.model_path,
            audio_path=audio_path,
            mode=args.mode,
            exactness=exactness,
            chunk_ms=args.chunk_ms,
            pace=not args.no_pace,
        )
        for audio_path in args.audio_paths
    )
    report = build_report(model_path=args.model_path, scenario=args.scenario, runs=runs)
    report_dict = report.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report_dict, indent=2) + "\n", encoding="utf-8")
    markdown = format_markdown_report(report)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if args.json:
        print(json.dumps(report_dict, indent=2))
    else:
        print(markdown)


if __name__ == "__main__":
    main()
