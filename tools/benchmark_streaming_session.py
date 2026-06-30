#!/usr/bin/env python3
"""Benchmark the real overlapping-window streaming session on one or more WAV fixtures."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from parakeet_run.audio import load_wav_info
from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import transcribe_file
from parakeet_run.streaming import OverlappingWindowStreamConfig, OverlappingWindowStreamingSession

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_PATHS = (
    REPO_ROOT / "tests" / "fixtures" / "librispeech_dummy_1272-128104-0000.wav",
    REPO_ROOT / "tests" / "fixtures" / "librispeech_dummy_1272-128104-0004.wav",
)


@dataclass(frozen=True)
class StreamingBenchmarkRun:
    audio_path: str
    audio_duration_seconds: float
    elapsed_seconds: float
    realtime_factor: float
    delta_events: int
    completed_text: str


@dataclass(frozen=True)
class StreamingBenchmarkReport:
    model_path: str
    provider: str
    precision: str
    config: dict[str, Any]
    runs: tuple[StreamingBenchmarkRun, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_once(
    *,
    model_path: Path,
    provider: Provider,
    precision: Precision,
    config: OverlappingWindowStreamConfig,
    audio_path: Path,
) -> StreamingBenchmarkRun:
    session = OverlappingWindowStreamingSession(
        model_path=model_path,
        precision=precision,
        provider=provider,
        transcriber=transcribe_file,
        config=config,
    )
    try:
        data = audio_path.read_bytes()
        started = time.perf_counter()
        delta_events = 0
        for offset in range(0, len(data), 32768):
            delta_events += len(session.feed(data[offset : offset + 32768]))
        completed = session.finalize()
        elapsed = time.perf_counter() - started
    finally:
        session.close()
    duration = load_wav_info(audio_path).duration_seconds
    return StreamingBenchmarkRun(
        audio_path=str(audio_path),
        audio_duration_seconds=duration,
        elapsed_seconds=elapsed,
        realtime_factor=elapsed / duration,
        delta_events=delta_events,
        completed_text=completed.text,
    )


def format_markdown(report: StreamingBenchmarkReport) -> str:
    lines = [
        "# Streaming session benchmark",
        "",
        f"- model_path: `{report.model_path}`",
        f"- provider: `{report.provider}`",
        f"- precision: `{report.precision}`",
        (
            "- config: "
            f"left_context_secs={report.config['left_context_secs']}, "
            f"chunk_secs={report.config['chunk_secs']}, "
            f"right_context_secs={report.config['right_context_secs']}, "
            f"mutable_tail_tokens={report.config['mutable_tail_tokens']}"
        ),
        "",
        "| Audio | Duration s | Elapsed s | RTF | Delta events |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for run in report.runs:
        lines.append(
            "| "
            f"`{Path(run.audio_path).name}` | "
            f"`{run.audio_duration_seconds:.3f}` | "
            f"`{run.elapsed_seconds:.3f}` | "
            f"`{run.realtime_factor:.4f}` | "
            f"`{run.delta_events}` |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--provider", choices=[p.value for p in Provider], default=Provider.auto.value)
    parser.add_argument("--precision", choices=[p.value for p in Precision], default=Precision.fp32.value)
    parser.add_argument("--left-context-secs", type=float, default=OverlappingWindowStreamConfig().left_context_secs)
    parser.add_argument("--chunk-secs", type=float, default=OverlappingWindowStreamConfig().chunk_secs)
    parser.add_argument("--right-context-secs", type=float, default=OverlappingWindowStreamConfig().right_context_secs)
    parser.add_argument("--mutable-tail-tokens", type=int, default=OverlappingWindowStreamConfig().mutable_tail_tokens)
    parser.add_argument("audio_paths", nargs="*", type=Path, default=list(DEFAULT_AUDIO_PATHS))
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = OverlappingWindowStreamConfig(
        left_context_secs=args.left_context_secs,
        chunk_secs=args.chunk_secs,
        right_context_secs=args.right_context_secs,
        mutable_tail_tokens=args.mutable_tail_tokens,
    )
    provider = Provider(args.provider)
    precision = Precision(args.precision)
    runs = tuple(
        run_once(
            model_path=args.model_path,
            provider=provider,
            precision=precision,
            config=config,
            audio_path=audio_path,
        )
        for audio_path in args.audio_paths
    )
    report = StreamingBenchmarkReport(
        model_path=str(args.model_path),
        provider=provider.value,
        precision=precision.value,
        config={
            "left_context_secs": config.left_context_secs,
            "chunk_secs": config.chunk_secs,
            "right_context_secs": config.right_context_secs,
            "mutable_tail_tokens": config.mutable_tail_tokens,
        },
        runs=runs,
    )
    payload = report.to_dict()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown = format_markdown(report)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown, encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(markdown)


if __name__ == "__main__":
    main()
