"""Benchmark a running parakeet-server live WebSocket endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from parakeet_run.live_server_client import (
    LiveServerBenchmarkResult,
    LiveServerBenchmarkSummary,
    LiveServerClient,
    benchmark_live_file,
    summarize_live_benchmark_results,
)
from parakeet_run.power import detect_power_status, detect_system_power_context

app = typer.Typer(
    add_completion=False,
    help="Benchmark a running parakeet-server /ws/live-transcriptions endpoint.",
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)


def _format_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _render_table(results: list[LiveServerBenchmarkResult]) -> str:
    headers = [
        "Fixture",
        "Run",
        "Status",
        "Connect ms",
        "TTFT ms",
        "Final ms",
        "Last block→final ms",
        "Last chunk→final ms",
        "End signal→final ms",
        "Deltas",
        "Chars",
    ]
    rows = [
        [
            Path(item.fixture).name,
            str(item.run_index),
            item.status,
            _format_ms(item.connect_ms),
            _format_ms(item.ttft_ms),
            _format_ms(item.final_latency_ms),
            _format_ms(item.last_block_to_final_ms),
            _format_ms(item.last_chunk_sent_to_final_ms),
            _format_ms(item.end_signal_to_final_ms),
            str(item.delta_count),
            str(item.completed_text_chars),
        ]
        for item in results
    ]
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render_row(values: list[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    separator = "-+-".join("-" * width for width in widths)
    lines = [render_row(headers), separator]
    lines.extend(render_row(row) for row in rows)
    return "\n".join(lines)


def _render_summary_table(summaries: list[LiveServerBenchmarkSummary]) -> str:
    headers = [
        "Fixture",
        "Runs",
        "OK",
        "TTFT p50",
        "TTFT p95",
        "Final p50",
        "Final p95",
        "Last chunk→final p50",
        "Last chunk→final p95",
        "End signal→final p50",
        "End signal→final p95",
    ]
    rows = [
        [
            Path(item.fixture).name,
            str(item.runs),
            str(item.ok_runs),
            _format_ms(item.ttft_ms_p50),
            _format_ms(item.ttft_ms_p95),
            _format_ms(item.final_latency_ms_p50),
            _format_ms(item.final_latency_ms_p95),
            _format_ms(item.last_chunk_sent_to_final_ms_p50),
            _format_ms(item.last_chunk_sent_to_final_ms_p95),
            _format_ms(item.end_signal_to_final_ms_p50),
            _format_ms(item.end_signal_to_final_ms_p95),
        ]
        for item in summaries
    ]
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def render_row(values: list[str]) -> str:
        return " | ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    separator = "-+-".join("-" * width for width in widths)
    lines = [render_row(headers), separator]
    lines.extend(render_row(row) for row in rows)
    return "\n".join(lines)


@app.command()
def run_live_benchmark(
    audio_paths: Annotated[
        list[Path],
        typer.Option("--fixture", help="WAV file path(s) to stream to the live server."),
    ],
    server: Annotated[
        str,
        typer.Option("--server", help="Base URL of the running parakeet-server."),
    ] = "http://127.0.0.1:8000",
    chunk_ms: Annotated[
        int,
        typer.Option("--chunk-ms", help="Chunk size, in milliseconds, for streamed audio blocks."),
    ] = 100,
    no_pace: Annotated[
        bool,
        typer.Option("--no-pace", help="Send chunks immediately instead of pacing them to real time."),
    ] = False,
    output_json: Annotated[
        Path | None,
        typer.Option("--output-json", help="Optional JSON output path for benchmark results."),
    ] = None,
    runs: Annotated[
        int,
        typer.Option("--runs", min=1, help="Repeat each fixture this many times with a fresh connection each run."),
    ] = 1,
) -> None:
    if not audio_paths:
        raise typer.BadParameter("provide at least one --fixture")

    client = LiveServerClient(server_url=server)
    results: list[LiveServerBenchmarkResult] = []
    for audio_path in audio_paths:
        for run_index in range(1, runs + 1):
            results.append(
                benchmark_live_file(
                    client=client,
                    audio_path=audio_path,
                    chunk_ms=chunk_ms,
                    paced=not no_pace,
                    run_index=run_index,
                )
            )
    summaries = summarize_live_benchmark_results(results)
    typer.echo(_render_table(results))
    if runs > 1:
        typer.echo("")
        typer.echo(_render_summary_table(summaries))

    if output_json is not None:
        payload = {
            "server": server,
            "chunk_ms": chunk_ms,
            "paced_realtime": not no_pace,
            "runs": runs,
            "environment": detect_power_status() | detect_system_power_context(),
            "results": [item.to_dict() for item in results],
            "summaries": [item.to_dict() for item in summaries],
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        typer.echo(str(output_json))
