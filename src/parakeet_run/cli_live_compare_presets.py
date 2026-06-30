"""Compare parakeet-server live benchmark results across presets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from parakeet_run.config import Preset
from parakeet_run.live_preset_compare import PresetComparisonResult, compare_presets
from parakeet_run.power import detect_power_status, detect_system_power_context

app = typer.Typer(
    add_completion=False,
    help="Start one server instance per preset, benchmark it, then compare live metrics.",
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)


def _format_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _render_summary_table(results: list[PresetComparisonResult]) -> str:
    headers = [
        "Preset",
        "Fixture",
        "Status",
        "Startup ms",
        "Runs",
        "TTFT p50",
        "TTFT p95",
        "Final p50",
        "Final p95",
        "Last chunk→final p50",
        "End signal→final p50",
    ]
    rows: list[list[str]] = []
    for result in results:
        if not result.summaries:
            rows.append(
                [
                    result.preset,
                    "-",
                    result.status,
                    _format_ms(result.startup_ms),
                    "0",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                ]
            )
            continue
        for summary in result.summaries:
            rows.append(
                [
                    result.preset,
                    Path(summary.fixture).name,
                    result.status,
                    _format_ms(result.startup_ms),
                    str(summary.runs),
                    _format_ms(summary.ttft_ms_p50),
                    _format_ms(summary.ttft_ms_p95),
                    _format_ms(summary.final_latency_ms_p50),
                    _format_ms(summary.final_latency_ms_p95),
                    _format_ms(summary.last_chunk_sent_to_final_ms_p50),
                    _format_ms(summary.end_signal_to_final_ms_p50),
                ]
            )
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
def run_live_preset_compare(
    model_path: Annotated[
        Path,
        typer.Option("--model-path", help="Model directory to use for all preset-specific server instances."),
    ],
    presets: Annotated[
        list[Preset],
        typer.Option("--preset", help="Preset(s) to compare; repeat the option for multiple presets."),
    ],
    fixtures: Annotated[
        list[Path],
        typer.Option("--fixture", help="WAV file path(s) to stream to each preset-bound server."),
    ],
    runs: Annotated[
        int,
        typer.Option("--runs", min=1, help="Repeat each fixture this many times per preset."),
    ] = 3,
    chunk_ms: Annotated[
        int,
        typer.Option("--chunk-ms", help="Chunk size, in milliseconds, for streamed audio blocks."),
    ] = 100,
    no_pace: Annotated[
        bool,
        typer.Option("--no-pace", help="Send chunks immediately instead of pacing them to real time."),
    ] = False,
    startup_timeout_s: Annotated[
        float,
        typer.Option("--startup-timeout-s", min=1.0, help="Max seconds to wait for each server to become ready."),
    ] = 180.0,
    warmup: Annotated[
        bool,
        typer.Option("--warmup/--no-warmup", help="Warm each preset server before benchmarking its first WS run."),
    ] = True,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind host for spawned preset servers."),
    ] = "127.0.0.1",
    output_json: Annotated[
        Path | None,
        typer.Option("--output-json", help="Optional JSON output path for comparison results."),
    ] = None,
) -> None:
    if not presets:
        raise typer.BadParameter("provide at least one --preset")
    if not fixtures:
        raise typer.BadParameter("provide at least one --fixture")

    results = compare_presets(
        model_path=model_path,
        presets=presets,
        fixtures=fixtures,
        runs=runs,
        host=host,
        warmup=warmup,
        enable_overlapping_window_streaming=True,
        chunk_ms=chunk_ms,
        paced=not no_pace,
        startup_timeout_s=startup_timeout_s,
        progress_callback=lambda message: typer.echo(message, err=True),
    )
    typer.echo(_render_summary_table(results))

    if output_json is not None:
        payload = {
            "model_path": str(model_path),
            "presets": [item.value for item in presets],
            "fixtures": [str(item) for item in fixtures],
            "runs": runs,
            "chunk_ms": chunk_ms,
            "paced_realtime": not no_pace,
            "warmup": warmup,
            "environment": detect_power_status() | detect_system_power_context(),
            "comparisons": [item.to_dict() for item in results],
        }
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        typer.echo(str(output_json))
