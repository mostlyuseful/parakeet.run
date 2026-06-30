#!/usr/bin/env python3
"""Check the Nemotron live dictation UX performance goal on canonical WAV fixtures.

This is intentionally stricter than throughput-only benchmarks: it paces audio
like a live client, measures the first visible Nemotron partial transcript, and
fails when processing cannot keep up with a user-facing live dictation budget.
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
from parakeet_run.streaming import NemotronCacheAwareStreamingSession
from parakeet_run.text_metrics import character_error_rate, normalize_transcript, word_error_rate

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_PATHS = (
    REPO_ROOT / "tests" / "fixtures" / "librispeech_dummy_1272-128104-0000.wav",
    REPO_ROOT / "tests" / "fixtures" / "librispeech_dummy_1272-128104-0004.wav",
)
SHORT_FIXTURE_NAME = "librispeech_dummy_1272-128104-0000.wav"

FIRST_PARTIAL_LATENCY_TARGET_SECONDS = 2.0
SUSTAINED_PROCESSING_RTF_TARGET = 0.75
MAX_REALTIME_LAG_TARGET_SECONDS = 2.0
MAX_SHORT_FIXTURE_WER = 0.10
DEFAULT_FEED_CHUNK_MS = 100.0


@dataclass(frozen=True)
class WavDataLayout:
    data_offset: int
    data_bytes: int
    byte_rate: int


@dataclass(frozen=True)
class LiveDictationEventObservation:
    event: str
    wall_seconds: float
    audio_clock_seconds: float
    text_chars: int
    final: bool


@dataclass(frozen=True)
class LiveDictationFeedObservation:
    feed_index: int
    audio_clock_seconds: float
    feed_started_wall_seconds: float
    feed_finished_wall_seconds: float
    feed_processing_seconds: float
    realtime_lag_seconds: float
    events_emitted: int
    event_types: tuple[str, ...]
    event_text_chars: tuple[int, ...]
    emitted_token_count: int | None
    cumulative_token_count: int | None


@dataclass(frozen=True)
class LiveDictationModelChunkObservation:
    model_chunk_index: int
    feed_index: int
    is_first_chunk: bool
    encoder_wall_seconds: float
    encoded_lengths: tuple[int, ...]
    prompt_conditioning_wall_seconds: float
    decoder_joint_calls: int
    decoder_joint_wall_seconds: float
    new_tokens: int
    cumulative_tokens: int
    rendered_text_chars: int


@dataclass(frozen=True)
class LiveDictationGoalRun:
    audio_path: str
    audio_duration_seconds: float
    provider: str
    precision: str
    paced: bool
    feed_chunk_ms: float
    feed_chunk_bytes: int
    feed_chunks: int
    model_chunks: int
    model_load_seconds: float
    config: dict[str, Any]
    delta_events: int
    first_delta_wall_seconds: float | None
    first_nonempty_delta_wall_seconds: float | None
    first_nonempty_delta_audio_clock_seconds: float | None
    first_visible_delay_from_audio_clock_seconds: float | None
    completed_wall_seconds: float
    finalize_started_wall_seconds: float
    finalize_finished_wall_seconds: float
    processing_wall_seconds: float
    processing_realtime_factor: float
    max_realtime_lag_seconds: float
    final_realtime_lag_seconds: float
    late_feed_chunks: int
    process_cpu_seconds: float
    process_cpu_to_wall_ratio: float
    max_rss_mb: float
    transcript: str
    transcript_chars: int
    normalized_reference_match: bool | None
    wer: float | None
    cer: float | None
    events: tuple[LiveDictationEventObservation, ...]
    feed_observations: tuple[LiveDictationFeedObservation, ...]
    model_chunk_observations: tuple[LiveDictationModelChunkObservation, ...]


@dataclass(frozen=True)
class LiveDictationGoalReport:
    backend: str
    scenario: str
    model_path: str
    targets: dict[str, float]
    runs: tuple[LiveDictationGoalRun, ...]
    environment: dict[str, Any]
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LiveDictationGoalConfig:
    model_path: Path
    audio_paths: tuple[Path, ...]
    provider: Provider = Provider.cpu
    precision: Precision = Precision.fp32
    feed_chunk_ms: float = DEFAULT_FEED_CHUNK_MS
    pace: bool = True
    require_battery_powersave: bool = True


class LiveDictationGoalError(AssertionError):
    """Raised when the measured live dictation goal is missed."""


def _read_reference(path: Path) -> str | None:
    reference_path = path.with_suffix(".txt")
    if not reference_path.is_file():
        return None
    return reference_path.read_text(encoding="utf-8").strip()


def _read_u32le(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], "little")


def wav_data_layout(path: Path) -> WavDataLayout:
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


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def _max_rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def run_live_dictation_goal_once(
    *,
    model_path: Path,
    audio_path: Path,
    provider: Provider,
    precision: Precision,
    feed_chunk_ms: float,
    pace: bool,
) -> LiveDictationGoalRun:
    audio_info = load_wav_info(audio_path)
    audio_bytes = audio_path.read_bytes()
    layout = wav_data_layout(audio_path)
    feed_chunk_bytes = chunk_bytes_for_audio_ms(layout, feed_chunk_ms)
    reference = _read_reference(audio_path)
    normalized_reference = normalize_transcript(reference) if reference is not None else None

    events: list[LiveDictationEventObservation] = []
    feed_observations: list[LiveDictationFeedObservation] = []
    model_chunk_observations: list[LiveDictationModelChunkObservation] = []
    feed_chunks = 0
    delta_events = 0
    first_delta_wall: float | None = None
    first_nonempty_delta_wall: float | None = None
    first_nonempty_delta_audio_clock: float | None = None
    max_lag = 0.0
    late_chunks = 0
    cumulative_audio_bytes = 0
    processing_wall = 0.0
    cpu_start = _cpu_seconds()
    load_started = time.perf_counter()
    session = NemotronCacheAwareStreamingSession(
        model_path=model_path,
        precision=precision,
        provider=provider,
    )
    load_finished = time.perf_counter()
    model_load_seconds = load_finished - load_started
    # The spoken-audio UX clock intentionally starts after session/model construction.
    started = load_finished
    runtime_sample_rate = int(getattr(session._runtime, "_sample_rate", 16_000))
    run_config = {
        "session": "NemotronCacheAwareStreamingSession",
        "runtime_chunk_size_samples": session._chunk_size_samples,
        "runtime_chunk_size_seconds": session._chunk_size_samples / runtime_sample_rate,
    }
    try:
        for offset in range(0, len(audio_bytes), feed_chunk_bytes):
            chunk = audio_bytes[offset : offset + feed_chunk_bytes]
            payload_bytes = audio_payload_bytes_for_file_chunk(offset=offset, chunk_size=len(chunk), layout=layout)
            cumulative_audio_bytes += payload_bytes
            audio_clock = cumulative_audio_bytes / layout.byte_rate
            due = started + audio_clock
            if pace:
                sleep_seconds = due - time.perf_counter()
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

            model_chunk_start = len(model_chunk_observations)
            feed_started = time.perf_counter()
            emitted = session.feed(chunk)
            feed_finished = time.perf_counter()
            processing_wall += feed_finished - feed_started
            feed_chunks += 1

            lag = max(0.0, feed_finished - due)
            max_lag = max(max_lag, lag)
            if lag > 0.25:
                late_chunks += 1

            for event in emitted:
                wall_seconds = feed_finished - started
                text = _event_text(event)
                final = _event_final(event)
                name = _event_name(event)
                events.append(
                    LiveDictationEventObservation(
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
                        first_nonempty_delta_audio_clock = audio_clock

            token_count = len(getattr(session, "_tokens", []))
            model_chunks = getattr(session, "_last_model_chunk_observations", ())
            for raw_observation in model_chunks[model_chunk_start:]:
                model_chunk_observations.append(
                    LiveDictationModelChunkObservation(
                        model_chunk_index=int(raw_observation.get("model_chunk_index", len(model_chunk_observations))),
                        feed_index=feed_chunks,
                        is_first_chunk=bool(raw_observation.get("is_first_chunk", False)),
                        encoder_wall_seconds=float(raw_observation.get("encoder_wall_seconds", 0.0)),
                        encoded_lengths=tuple(int(value) for value in raw_observation.get("encoded_lengths", ())),
                        prompt_conditioning_wall_seconds=float(
                            raw_observation.get("prompt_conditioning_wall_seconds", 0.0)
                        ),
                        decoder_joint_calls=int(raw_observation.get("decoder_joint_calls", 0)),
                        decoder_joint_wall_seconds=float(raw_observation.get("decoder_joint_wall_seconds", 0.0)),
                        new_tokens=int(raw_observation.get("new_tokens", 0)),
                        cumulative_tokens=int(raw_observation.get("cumulative_tokens", token_count)),
                        rendered_text_chars=int(raw_observation.get("rendered_text_chars", len(session._running_text))),
                    )
                )
            feed_observations.append(
                LiveDictationFeedObservation(
                    feed_index=feed_chunks,
                    audio_clock_seconds=audio_clock,
                    feed_started_wall_seconds=feed_started - started,
                    feed_finished_wall_seconds=feed_finished - started,
                    feed_processing_seconds=feed_finished - feed_started,
                    realtime_lag_seconds=lag,
                    events_emitted=len(emitted),
                    event_types=tuple(_event_name(event) for event in emitted),
                    event_text_chars=tuple(len(_event_text(event)) for event in emitted),
                    emitted_token_count=(
                        sum(observation.new_tokens for observation in model_chunk_observations[model_chunk_start:])
                        if len(model_chunk_observations) > model_chunk_start
                        else 0
                    ),
                    cumulative_token_count=token_count,
                )
            )

        finalize_started = time.perf_counter()
        completed = session.finalize()
        finalize_finished = time.perf_counter()
        processing_wall += finalize_finished - finalize_started
        completed_wall = finalize_finished - started
        final_lag = max(0.0, completed_wall - audio_info.duration_seconds)
        transcript = _event_text(completed)
        events.append(
            LiveDictationEventObservation(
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
    normalized_transcript = normalize_transcript(transcript)
    wer = word_error_rate(normalized_reference, normalized_transcript) if normalized_reference is not None else None
    cer = (
        character_error_rate(normalized_reference, normalized_transcript) if normalized_reference is not None else None
    )
    processing_rtf = processing_wall / audio_info.duration_seconds if audio_info.duration_seconds > 0 else float("inf")
    first_visible_delay = (
        None
        if first_nonempty_delta_wall is None or first_nonempty_delta_audio_clock is None
        else max(0.0, first_nonempty_delta_wall - first_nonempty_delta_audio_clock)
    )
    return LiveDictationGoalRun(
        audio_path=str(audio_path),
        audio_duration_seconds=audio_info.duration_seconds,
        provider=provider.value,
        precision=precision.value,
        paced=pace,
        feed_chunk_ms=feed_chunk_ms,
        feed_chunk_bytes=feed_chunk_bytes,
        feed_chunks=feed_chunks,
        model_chunks=len(model_chunk_observations),
        model_load_seconds=model_load_seconds,
        config=run_config,
        delta_events=delta_events,
        first_delta_wall_seconds=first_delta_wall,
        first_nonempty_delta_wall_seconds=first_nonempty_delta_wall,
        first_nonempty_delta_audio_clock_seconds=first_nonempty_delta_audio_clock,
        first_visible_delay_from_audio_clock_seconds=first_visible_delay,
        completed_wall_seconds=completed_wall,
        finalize_started_wall_seconds=finalize_started - started,
        finalize_finished_wall_seconds=finalize_finished - started,
        processing_wall_seconds=processing_wall,
        processing_realtime_factor=processing_rtf,
        max_realtime_lag_seconds=max_lag,
        final_realtime_lag_seconds=final_lag,
        late_feed_chunks=late_chunks,
        process_cpu_seconds=cpu_seconds,
        process_cpu_to_wall_ratio=cpu_seconds / completed_wall if completed_wall > 0 else float("inf"),
        max_rss_mb=_max_rss_mb(),
        transcript=transcript,
        transcript_chars=len(transcript),
        normalized_reference_match=(
            normalized_transcript == normalized_reference if normalized_reference is not None else None
        ),
        wer=wer,
        cer=cer,
        events=tuple(events),
        feed_observations=tuple(feed_observations),
        model_chunk_observations=tuple(model_chunk_observations),
    )


def target_dict() -> dict[str, float]:
    return {
        "first_partial_latency_seconds": FIRST_PARTIAL_LATENCY_TARGET_SECONDS,
        "sustained_processing_rtf": SUSTAINED_PROCESSING_RTF_TARGET,
        "max_realtime_lag_seconds": MAX_REALTIME_LAG_TARGET_SECONDS,
        "max_short_fixture_wer": MAX_SHORT_FIXTURE_WER,
    }


def goal_failures(
    *,
    runs: tuple[LiveDictationGoalRun, ...],
    environment: dict[str, Any],
    require_battery_powersave: bool,
) -> tuple[str, ...]:
    failures: list[str] = []
    if require_battery_powersave:
        if environment.get("power_source") != "battery":
            failures.append(
                f"power_source must be battery for the live dictation goal; got {environment.get('power_source')!r}"
            )
        governor = environment.get("cpu_scaling_governor")
        profile = environment.get("platform_profile")
        if governor != "powersave" and profile != "low-power":
            failures.append(
                "power mode must be powersave/low-power for the live dictation goal; "
                f"got cpu_scaling_governor={governor!r}, platform_profile={profile!r}"
            )

    for run in runs:
        name = Path(run.audio_path).name
        first_partial = run.first_nonempty_delta_wall_seconds
        if first_partial is None:
            failures.append(f"{name}: no non-empty transcript.delta was emitted before finalization")
        elif first_partial > FIRST_PARTIAL_LATENCY_TARGET_SECONDS:
            failures.append(
                f"{name}: first non-empty partial latency {first_partial:.3f}s exceeds "
                f"{FIRST_PARTIAL_LATENCY_TARGET_SECONDS:.3f}s"
            )
        if run.processing_realtime_factor > SUSTAINED_PROCESSING_RTF_TARGET:
            failures.append(
                f"{name}: processing RTF {run.processing_realtime_factor:.3f} exceeds "
                f"{SUSTAINED_PROCESSING_RTF_TARGET:.3f}"
            )
        if run.max_realtime_lag_seconds > MAX_REALTIME_LAG_TARGET_SECONDS:
            failures.append(
                f"{name}: max realtime lag {run.max_realtime_lag_seconds:.3f}s exceeds "
                f"{MAX_REALTIME_LAG_TARGET_SECONDS:.3f}s"
            )
        if name == SHORT_FIXTURE_NAME:
            if run.wer is None:
                failures.append(f"{name}: short-fixture WER is unavailable; cannot evaluate quality drift")
            elif run.wer > MAX_SHORT_FIXTURE_WER:
                failures.append(f"{name}: short-fixture WER {run.wer:.3f} exceeds allowed {MAX_SHORT_FIXTURE_WER:.3f}")
    return tuple(failures)


def run_live_dictation_goal(config: LiveDictationGoalConfig) -> LiveDictationGoalReport:
    runs = tuple(
        run_live_dictation_goal_once(
            model_path=config.model_path,
            audio_path=audio_path,
            provider=config.provider,
            precision=config.precision,
            feed_chunk_ms=config.feed_chunk_ms,
            pace=config.pace,
        )
        for audio_path in config.audio_paths
    )
    environment = collect_environment_metadata()
    failures = goal_failures(
        runs=runs,
        environment=environment,
        require_battery_powersave=config.require_battery_powersave,
    )
    return LiveDictationGoalReport(
        backend="nemotron-cache-aware-live-dictation-goal",
        scenario="paced live dictation feedback from canonical WAV fixtures",
        model_path=str(config.model_path),
        targets=target_dict(),
        runs=runs,
        environment=environment,
        failures=failures,
    )


def assert_goal_met(report: LiveDictationGoalReport) -> None:
    if report.failures:
        failure_lines = "\n".join(f"- {failure}" for failure in report.failures)
        raise LiveDictationGoalError(f"live dictation performance goal missed:\n{failure_lines}")


def _fmt_optional(value: float | None, *, precision: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{precision}f}"


def format_markdown_report(report: LiveDictationGoalReport) -> str:
    lines = [
        "# Live dictation performance goal report",
        "",
        f"Scenario: {report.scenario}",
        f"Model path: `{report.model_path}`",
        "",
        "## Targets",
        "",
        f"- first non-empty partial latency: `<= {FIRST_PARTIAL_LATENCY_TARGET_SECONDS:.3f}s`",
        f"- sustained processing RTF: `<= {SUSTAINED_PROCESSING_RTF_TARGET:.3f}`",
        f"- max real-time lag: `<= {MAX_REALTIME_LAG_TARGET_SECONDS:.3f}s`",
        f"- quality gate: canonical short fixture WER `<= {MAX_SHORT_FIXTURE_WER:.3f}`",
        "- required environment: `battery` + `powersave` or `low-power`",
        "- exact normalized reference match is preferred but not required for quantized/approximate modes",
        "",
        "## Environment",
        "",
    ]
    for key in (
        "power_source",
        "cpu_scaling_governor",
        "platform_profile",
        "onnxruntime_version",
        "onnxruntime_available_providers",
        "python",
        "platform",
    ):
        lines.append(f"- {key}: `{report.environment.get(key)}`")

    lines += [
        "",
        "## Runs",
        "",
        "| Input | Model load | Partial latency | Visible delay | Processing RTF | Max lag | Final lag | "
        "Model chunks | Deltas | WER | CER | Ref match |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for run in report.runs:
        lines.append(
            "| "
            f"`{Path(run.audio_path).name}` | "
            f"`{run.model_load_seconds:.4f}s` | "
            f"`{_fmt_optional(run.first_nonempty_delta_wall_seconds)}` | "
            f"`{_fmt_optional(run.first_visible_delay_from_audio_clock_seconds)}` | "
            f"`{run.processing_realtime_factor:.4f}` | "
            f"`{run.max_realtime_lag_seconds:.4f}s` | "
            f"`{run.final_realtime_lag_seconds:.4f}s` | "
            f"`{run.model_chunks}` | "
            f"`{run.delta_events}` | "
            f"`{_fmt_optional(run.wer)}` | "
            f"`{_fmt_optional(run.cer)}` | "
            f"`{run.normalized_reference_match}` |"
        )

    lines += ["", "## Failures", ""]
    if report.failures:
        for failure in report.failures:
            lines.append(f"- {failure}")
    else:
        lines.append("- none")

    lines += ["", "## Final transcripts", ""]
    for run in report.runs:
        lines += [f"### `{Path(run.audio_path).name}`", "", run.transcript or "_(empty)_", ""]
    return "\n".join(lines).rstrip() + "\n"


def _provider(value: str) -> Provider:
    try:
        return Provider(value)
    except ValueError as exc:
        choices = ", ".join(provider.value for provider in Provider)
        raise argparse.ArgumentTypeError(f"provider must be one of: {choices}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_paths", nargs="*", type=Path, default=list(DEFAULT_AUDIO_PATHS))
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--provider", type=_provider, default=Provider.cpu)
    parser.add_argument("--feed-chunk-ms", type=float, default=DEFAULT_FEED_CHUNK_MS)
    parser.add_argument("--no-pace", action="store_true", help="feed WAV bytes as fast as possible")
    parser.add_argument(
        "--allow-any-power-mode",
        action="store_true",
        help="do not fail when the host is not on battery/powersave; benchmark numbers remain labelled",
    )
    parser.add_argument("--mode", default="nemotron-cache-aware-exact", help="label for the measured runtime mode")
    parser.add_argument("--approximate", action="store_true", help="label this artifact as approximate/non-exact")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    parser.add_argument("--fail-on-miss", action="store_true", help="exit non-zero when any target is missed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_live_dictation_goal(
        LiveDictationGoalConfig(
            model_path=args.model_path,
            audio_paths=tuple(args.audio_paths),
            provider=args.provider,
            precision=Precision.fp32,
            feed_chunk_ms=args.feed_chunk_ms,
            pace=not args.no_pace,
            require_battery_powersave=not args.allow_any_power_mode,
        )
    )
    payload = report.to_dict()
    payload["mode"] = args.mode
    payload["approximate"] = bool(args.approximate)
    payload["runtime_knobs"] = {
        name: value
        for name in (
            "PARAKEET_NEMOTRON_TORCH_NUM_THREADS",
            "PARAKEET_NEMOTRON_TORCH_NUM_INTEROP_THREADS",
            "PARAKEET_NEMOTRON_ORT_INTRA_OP_THREADS",
            "PARAKEET_NEMOTRON_ORT_INTER_OP_THREADS",
            "PARAKEET_NEMOTRON_ORT_EXECUTION_MODE",
            "PARAKEET_NEMOTRON_ORT_GRAPH_OPTIMIZATION",
            "PARAKEET_NEMOTRON_DISABLE_STREAMING_WARMUP",
        )
        if (value := os.environ.get(name)) is not None
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown = format_markdown_report(report)
    markdown += (
        f"\n## Mode\n\n- mode: `{args.mode}`\n"
        f"- approximate: `{bool(args.approximate)}`\n"
        f"- runtime knobs: `{payload['runtime_knobs']}`\n"
    )
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(markdown)
    if args.fail_on_miss:
        assert_goal_met(report)


if __name__ == "__main__":
    main()
