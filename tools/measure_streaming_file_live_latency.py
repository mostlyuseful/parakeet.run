#!/usr/bin/env python3
"""Measure TTFT and per-block latency for file live streaming sessions."""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import onnxruntime as ort

from parakeet_run.config import ModelFamily, Precision, Provider, Runtime
from parakeet_run.onnx_backend import transcribe_file
from parakeet_run.power import detect_power_status, detect_system_power_context
from parakeet_run.server_config import ServerConfig
from parakeet_run.streaming import OverlappingWindowStreamConfig, build_live_streaming_session

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PARAKEET_MODEL = Path(os.environ.get("PARAKEET_TEST_PARAKEET_MODEL_PATH", ".tmp/parakeet-model"))
DEFAULT_NEMOTRON_MODEL = REPO / ".tmp/nemotron-dual-export-fresh"
DEFAULT_FIXTURES = [
    REPO / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav",
    REPO / "tests/fixtures/librispeech_dummy_1272-128104-0004.wav",
]
DEFAULT_OUTPUT_JSON = REPO / ".tmp/streaming-file-live-latency/report.json"
DEFAULT_OUTPUT_MD = REPO / ".tmp/streaming-file-live-latency/report.md"


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    model_family: ModelFamily
    runtime: Runtime
    provider: Provider
    model_path: Path
    status: str = "pending"
    status_detail: str | None = None


@dataclass(frozen=True)
class ChunkFeedObservation:
    feed_index: int
    bytes_sent: int
    payload_audio_seconds: float
    feed_call_wall_seconds: float
    emitted_events: int
    emitted_delta_events: int


@dataclass(frozen=True)
class ScenarioResult:
    scenario: str
    model_family: str
    runtime: str
    provider: str
    model_path: str
    fixture: str
    audio_seconds: float | None
    chunk_ms: int
    paced: bool
    status: str
    status_detail: str | None
    session_init_ms: float | None
    ttft_ms: float | None
    final_latency_ms: float | None
    wall_seconds: float | None
    rtf: float | None
    delta_count: int
    completed_text_chars: int
    block_count: int
    block_metrics: dict[str, float | int | None]
    block_observations: list[dict[str, Any]]
    feed_observations: list[dict[str, Any]]
    process_cpu_user_s: float | None
    process_cpu_sys_s: float | None
    transcription_cpu_user_s: float | None
    transcription_cpu_sys_s: float | None
    battery_energy_delta_wh: float | None
    battery_power_mean_w: float | None


def _load_wav_bytes(path: Path) -> tuple[bytes, float, int, int, int]:
    with wave.open(str(path), "rb") as wav_file:
        frames = wav_file.getnframes()
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
    return path.read_bytes(), frames / float(sample_rate), sample_rate, channels, sample_width


def _chunk_stream_bytes(wav_bytes: bytes, *, sample_rate: int, channels: int, sample_width: int, chunk_ms: int):
    if len(wav_bytes) < 44:
        raise ValueError("expected a PCM WAV with at least a 44-byte header")
    header = wav_bytes[:44]
    payload = wav_bytes[44:]
    block_align = channels * sample_width
    chunk_bytes = max(block_align, int(round(sample_rate * block_align * (chunk_ms / 1000.0))))
    chunk_bytes -= chunk_bytes % block_align
    if chunk_bytes <= 0:
        chunk_bytes = block_align
    chunks: list[tuple[bytes, float]] = []
    offset = 0
    first = True
    while offset < len(payload):
        piece = payload[offset : offset + chunk_bytes]
        payload_seconds = len(piece) / float(sample_rate * block_align)
        if first:
            chunks.append((header + piece, payload_seconds))
            first = False
        else:
            chunks.append((piece, payload_seconds))
        offset += len(piece)
    if not chunks:
        chunks.append((header, 0.0))
    return chunks


def _read_power_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _snapshot_battery_energy_wh() -> float | None:
    """Return current battery energy_now in watt-hours, or None."""
    for bat in sorted(Path("/sys/class/power_supply").glob("BAT*")):
        val = _read_power_text(bat / "energy_now")
        if val is None:
            continue
        try:
            return int(val) / 1_000_000.0
        except (ValueError, OSError):
            continue
    return None


def _snapshot_battery_power_w() -> float | None:
    """Return current battery power_now in watts, or None."""
    for bat in sorted(Path("/sys/class/power_supply").glob("BAT*")):
        val = _read_power_text(bat / "power_now")
        if val is None:
            continue
        try:
            return int(val) / 1_000_000.0
        except (ValueError, OSError):
            continue
    return None


def _snapshot_process_cpu_seconds() -> tuple[float, float]:
    """Return (user_cpu_s, sys_cpu_s) for the current process."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime, usage.ru_stime


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _sum_metric(observations: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item[key]) for item in observations if item.get(key) is not None]
    return sum(values) if values else None


def _mean_metric(observations: list[dict[str, Any]], key: str) -> float | None:
    values = [float(item[key]) for item in observations if item.get(key) is not None]
    return _mean(values)


def _resolve_scenarios(*, include_unavailable: bool = True) -> list[Scenario]:
    providers = set(ort.get_available_providers())
    scenarios = [
        Scenario(
            key="parakeet-cpu",
            label="Parakeet ORT CPU overlap",
            model_family=ModelFamily.parakeet,
            runtime=Runtime.cpu,
            provider=Provider.cpu,
            model_path=DEFAULT_PARAKEET_MODEL,
        ),
        Scenario(
            key="parakeet-ort-vulkan",
            label="Parakeet ORT Vulkan overlap",
            model_family=ModelFamily.parakeet,
            runtime=Runtime.ort_vulkan,
            provider=Provider.auto,
            model_path=DEFAULT_PARAKEET_MODEL,
            status=("runnable" if "VulkanExecutionProvider" in providers else "unavailable"),
            status_detail=(None if "VulkanExecutionProvider" in providers else "VulkanExecutionProvider not available"),
        ),
        Scenario(
            key="nemotron-cpu",
            label="Nemotron ORT CPU live",
            model_family=ModelFamily.nemotron_streaming,
            runtime=Runtime.cpu,
            provider=Provider.cpu,
            model_path=DEFAULT_NEMOTRON_MODEL,
        ),
        Scenario(
            key="nemotron-ort-vulkan",
            label="Nemotron ORT Vulkan live",
            model_family=ModelFamily.nemotron_streaming,
            runtime=Runtime.ort_vulkan,
            provider=Provider.auto,
            model_path=DEFAULT_NEMOTRON_MODEL,
            status=("runnable" if "VulkanExecutionProvider" in providers else "unavailable"),
            status_detail=(None if "VulkanExecutionProvider" in providers else "VulkanExecutionProvider not available"),
        ),
        Scenario(
            key="nemotron-no-ort",
            label="Nemotron no-ORT live",
            model_family=ModelFamily.nemotron_streaming,
            runtime=Runtime.nemotron_no_ort,
            provider=Provider.cpu,
            model_path=DEFAULT_NEMOTRON_MODEL,
        ),
    ]
    resolved: list[Scenario] = []
    for scenario in scenarios:
        status = scenario.status
        detail = scenario.status_detail
        if not scenario.model_path.exists():
            status = "unavailable"
            detail = f"model path missing: {scenario.model_path}"
        elif status == "pending":
            status = "runnable"
        resolved.append(
            Scenario(
                key=scenario.key,
                label=scenario.label,
                model_family=scenario.model_family,
                runtime=scenario.runtime,
                provider=scenario.provider,
                model_path=scenario.model_path,
                status=status,
                status_detail=detail,
            )
        )
    if include_unavailable:
        return resolved
    return [scenario for scenario in resolved if scenario.status == "runnable"]


def _ms(value: float | None) -> float | None:
    return None if value is None else 1000.0 * value


def _block_metrics(observations: list[dict[str, Any]]) -> dict[str, float | int | None]:
    return {
        "block_count": len(observations),
        "feature_update_ms_mean": _ms(_mean_metric(observations, "feature_update_wall_seconds")),
        "encoder_ms_mean": _ms(_mean_metric(observations, "encoder_wall_seconds")),
        "prompt_ms_mean": _ms(_mean_metric(observations, "prompt_conditioning_wall_seconds")),
        "decoder_ms_mean": _ms(_mean_metric(observations, "decoder_joint_wall_seconds")),
        "render_ms_mean": _ms(_mean_metric(observations, "render_text_wall_seconds")),
        "window_write_ms_mean": _ms(_mean_metric(observations, "window_write_wall_seconds")),
        "window_transcribe_ms_mean": _ms(_mean_metric(observations, "window_transcribe_wall_seconds")),
        "merge_ms_mean": _ms(_mean_metric(observations, "merge_wall_seconds")),
        "chunk_total_ms_mean": _ms(_mean_metric(observations, "chunk_total_wall_seconds")),
    }


def _run_session_benchmark(*, scenario: Scenario, audio_path: Path, chunk_ms: int, paced: bool) -> ScenarioResult:
    if scenario.status != "runnable":
        return ScenarioResult(
            scenario=scenario.label,
            model_family=scenario.model_family.value,
            runtime=scenario.runtime.value,
            provider=scenario.provider.value,
            model_path=str(scenario.model_path),
            fixture=str(audio_path),
            audio_seconds=None,
            chunk_ms=chunk_ms,
            paced=paced,
            status=scenario.status,
            status_detail=scenario.status_detail,
            session_init_ms=None,
            ttft_ms=None,
            final_latency_ms=None,
            wall_seconds=None,
            rtf=None,
            delta_count=0,
            completed_text_chars=0,
            block_count=0,
            block_metrics={},
            block_observations=[],
            feed_observations=[],
            process_cpu_user_s=None,
            process_cpu_sys_s=None,
            transcription_cpu_user_s=None,
            transcription_cpu_sys_s=None,
            battery_energy_delta_wh=None,
            battery_power_mean_w=None,
        )

    cpu_start_user, cpu_start_sys = _snapshot_process_cpu_seconds()
    battery_start_wh = _snapshot_battery_energy_wh()
    battery_power_samples: list[float] = []

    wav_bytes, audio_seconds, sample_rate, channels, sample_width = _load_wav_bytes(audio_path)
    chunks = _chunk_stream_bytes(
        wav_bytes,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        chunk_ms=chunk_ms,
    )
    config = ServerConfig(
        model_path=scenario.model_path,
        model_family=scenario.model_family,
        runtime=scenario.runtime,
        provider=scenario.provider,
        precision=Precision.fp32,
        overlapping_window_streaming=OverlappingWindowStreamConfig(enabled=True),
    )
    cpu_after_init_user: float | None = None
    cpu_after_init_sys: float | None = None
    init_started = time.perf_counter()
    session = build_live_streaming_session(config=config, transcriber=transcribe_file)
    session_init_ms = 1000.0 * (time.perf_counter() - init_started)
    cpu_after_init_user, cpu_after_init_sys = _snapshot_process_cpu_seconds()
    started = time.perf_counter()
    first_event_at: float | None = None
    delta_count = 0
    feed_observations: list[ChunkFeedObservation] = []
    try:
        logical_elapsed = 0.0
        for index, (chunk, payload_seconds) in enumerate(chunks, start=1):
            if paced and index > 1:
                logical_elapsed += chunks[index - 2][1]
                target = started + logical_elapsed
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            feed_started = time.perf_counter()
            events = session.feed(chunk)
            feed_seconds = time.perf_counter() - feed_started
            emitted_delta_events = sum(1 for event in events if event.event == "transcript.delta")
            delta_count += emitted_delta_events
            if first_event_at is None and events:
                first_event_at = time.perf_counter()
            feed_observations.append(
                ChunkFeedObservation(
                    feed_index=index,
                    bytes_sent=len(chunk),
                    payload_audio_seconds=payload_seconds,
                    feed_call_wall_seconds=feed_seconds,
                    emitted_events=len(events),
                    emitted_delta_events=emitted_delta_events,
                )
            )
            pw = _snapshot_battery_power_w()
            if pw is not None:
                battery_power_samples.append(pw)
        finalize_started = time.perf_counter()
        completed = session.finalize()
        finalize_seconds = time.perf_counter() - finalize_started
        final_at = time.perf_counter()
        cpu_end_user, cpu_end_sys = _snapshot_process_cpu_seconds()
        battery_end_wh = _snapshot_battery_energy_wh()
        battery_energy_delta = None
        if battery_start_wh is not None and battery_end_wh is not None:
            battery_energy_delta = battery_end_wh - battery_start_wh
        battery_power_mean = _mean(battery_power_samples) if battery_power_samples else None
        if first_event_at is None:
            first_event_at = final_at
        observations = list(getattr(session, "model_chunk_observations", []))
        block_metrics = _block_metrics(observations)
        return ScenarioResult(
            scenario=scenario.label,
            model_family=scenario.model_family.value,
            runtime=scenario.runtime.value,
            provider=scenario.provider.value,
            model_path=str(scenario.model_path),
            fixture=str(audio_path),
            audio_seconds=audio_seconds,
            chunk_ms=chunk_ms,
            paced=paced,
            status="ok",
            status_detail=f"finalize_seconds={finalize_seconds:.4f}",
            session_init_ms=session_init_ms,
            ttft_ms=1000.0 * (first_event_at - started),
            final_latency_ms=1000.0 * (final_at - started),
            wall_seconds=final_at - started,
            rtf=((final_at - started) / audio_seconds if audio_seconds > 0 else None),
            delta_count=delta_count,
            completed_text_chars=len(completed.text),
            block_count=len(observations),
            block_metrics=block_metrics,
            block_observations=observations,
            feed_observations=[asdict(item) for item in feed_observations],
            process_cpu_user_s=cpu_end_user - cpu_start_user,
            process_cpu_sys_s=cpu_end_sys - cpu_start_sys,
            transcription_cpu_user_s=cpu_end_user - cpu_after_init_user,
            transcription_cpu_sys_s=cpu_end_sys - cpu_after_init_sys,
            battery_energy_delta_wh=battery_energy_delta,
            battery_power_mean_w=battery_power_mean,
        )
    except Exception as exc:  # pragma: no cover - exercised in real benchmark runs
        observations = list(getattr(session, "model_chunk_observations", []))
        cpu_end_user, cpu_end_sys = _snapshot_process_cpu_seconds()
        transcription_cpu_user_s = cpu_end_user - cpu_after_init_user if cpu_after_init_user is not None else None
        transcription_cpu_sys_s = cpu_end_sys - cpu_after_init_sys if cpu_after_init_sys is not None else None
        return ScenarioResult(
            scenario=scenario.label,
            model_family=scenario.model_family.value,
            runtime=scenario.runtime.value,
            provider=scenario.provider.value,
            model_path=str(scenario.model_path),
            fixture=str(audio_path),
            audio_seconds=audio_seconds,
            chunk_ms=chunk_ms,
            paced=paced,
            status="error",
            status_detail=str(exc),
            session_init_ms=session_init_ms,
            ttft_ms=(1000.0 * (first_event_at - started) if first_event_at is not None else None),
            final_latency_ms=None,
            wall_seconds=time.perf_counter() - started,
            rtf=None,
            delta_count=delta_count,
            completed_text_chars=0,
            block_count=len(observations),
            block_metrics=_block_metrics(observations),
            block_observations=observations,
            feed_observations=[asdict(item) for item in feed_observations],
            process_cpu_user_s=cpu_end_user - cpu_start_user,
            process_cpu_sys_s=cpu_end_sys - cpu_start_sys,
            transcription_cpu_user_s=transcription_cpu_user_s,
            transcription_cpu_sys_s=transcription_cpu_sys_s,
            battery_energy_delta_wh=None,
            battery_power_mean_w=None,
        )
    finally:
        session.close()


def _format_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _format_float(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _render_markdown(*, scenarios: list[Scenario], results: list[ScenarioResult], chunk_ms: int, paced: bool) -> str:
    power = detect_power_status()
    power_ctx = detect_system_power_context()
    lines = [
        "# File live streaming TTFT benchmark",
        "",
        f"- chunk_ms: `{chunk_ms}`",
        f"- paced_realtime: `{str(paced).lower()}`",
        f"- power_source: `{power['power_source']}`",
        f"- cpu_scaling_governor: `{power_ctx['cpu_scaling_governor']}`",
        f"- platform_profile: `{power_ctx['platform_profile']}`",
        "",
        "## Scenario matrix",
        "",
        "| Scenario | Runtime | Provider | Model family | Status | Detail |",
        "|---|---|---|---|---|---|",
    ]
    for scenario in scenarios:
        lines.append(
            f"| {scenario.label} | `{scenario.runtime.value}` | `{scenario.provider.value}` | "
            f"`{scenario.model_family.value}` | `{scenario.status}` | {scenario.status_detail or ''} |"
        )

    lines.extend(
        [
            "",
            "## Summary results",
            "",
            "| Scenario | Fixture | Status | Init ms | TTFT ms | Final ms | RTF | Deltas | Blocks | "
            "Enc ms/block | Prompt ms/block | Dec ms/block | Win transcribe ms/block | Chunk total ms/block | "
            "CPU s/as | Transcribe CPU s/as | CPU sys s | Batt Δ Wh | Batt W avg |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for result in results:
        metrics = result.block_metrics
        encoder_ms = metrics.get("encoder_ms_mean") if metrics else None
        prompt_ms = metrics.get("prompt_ms_mean") if metrics else None
        decoder_ms = metrics.get("decoder_ms_mean") if metrics else None
        window_transcribe_ms = metrics.get("window_transcribe_ms_mean") if metrics else None
        chunk_total_ms = metrics.get("chunk_total_ms_mean") if metrics else None
        cpu_s_per_as = None
        transcribe_cpu_s_per_as = None
        if result.audio_seconds and result.audio_seconds > 0:
            total_cpu = (result.process_cpu_user_s or 0) + (result.process_cpu_sys_s or 0)
            cpu_s_per_as = total_cpu / result.audio_seconds
            transcribe_cpu = (result.transcription_cpu_user_s or 0) + (result.transcription_cpu_sys_s or 0)
            transcribe_cpu_s_per_as = transcribe_cpu / result.audio_seconds
        lines.append(
            "| "
            f"{result.scenario} | {Path(result.fixture).name} | `{result.status}` | "
            f"{_format_ms(result.session_init_ms)} | {_format_ms(result.ttft_ms)} | "
            f"{_format_ms(result.final_latency_ms)} | {_format_float(result.rtf)} | "
            f"{result.delta_count} | {result.block_count} | {_format_ms(encoder_ms)} | "
            f"{_format_ms(prompt_ms)} | {_format_ms(decoder_ms)} | "
            f"{_format_ms(window_transcribe_ms)} | {_format_ms(chunk_total_ms)} | "
            f"{_format_float(cpu_s_per_as, 2)} | "
            f"{_format_float(transcribe_cpu_s_per_as, 2)} | "
            f"{_format_float(result.process_cpu_sys_s, 2)} | "
            f"{_format_float(result.battery_energy_delta_wh, 3)} | "
            f"{_format_float(result.battery_power_mean_w, 1)} |"
        )

    lines.extend(["", "## Notes", ""])
    for result in results:
        lines.append(f"- {result.scenario} / {Path(result.fixture).name}: {result.status_detail or result.status}")
    return "\n".join(lines) + "\n"


def _scenario_to_json_dict(item: Scenario) -> dict[str, Any]:
    data = asdict(item)
    data["model_path"] = str(item.model_path)
    data["model_family"] = item.model_family.value
    data["runtime"] = item.runtime.value
    data["provider"] = item.provider.value
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--no-pace", action="store_true", help="feed chunks immediately instead of real-time pacing")
    parser.add_argument("--fixture", action="append", type=Path, help="optional fixture(s) to benchmark")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-markdown", type=Path, default=DEFAULT_OUTPUT_MD)
    args = parser.parse_args()

    fixtures = args.fixture or DEFAULT_FIXTURES
    scenarios = _resolve_scenarios(include_unavailable=True)
    results: list[ScenarioResult] = []
    for scenario in scenarios:
        if scenario.status != "runnable":
            for fixture in fixtures:
                results.append(
                    _run_session_benchmark(
                        scenario=scenario, audio_path=fixture, chunk_ms=args.chunk_ms, paced=not args.no_pace
                    )
                )
            continue
        for fixture in fixtures:
            results.append(
                _run_session_benchmark(
                    scenario=scenario,
                    audio_path=fixture,
                    chunk_ms=args.chunk_ms,
                    paced=not args.no_pace,
                )
            )

    payload = {
        "environment": detect_power_status() | detect_system_power_context(),
        "chunk_ms": args.chunk_ms,
        "paced_realtime": not args.no_pace,
        "scenarios": [_scenario_to_json_dict(item) for item in scenarios],
        "results": [asdict(item) for item in results],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(
        _render_markdown(scenarios=scenarios, results=results, chunk_ms=args.chunk_ms, paced=not args.no_pace),
        encoding="utf-8",
    )
    print(args.output_json)
    print(args.output_markdown)


if __name__ == "__main__":
    main()
