"""Server CLI entry point."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from parakeet_run.config import (
    MODEL_PATH_HELP,
    ModelFamily,
    Precision,
    Preset,
    Provider,
    Runtime,
    build_resolved_runtime_config,
)
from parakeet_run.errors import ParakeetRunError
from parakeet_run.model_family import validate_model_family_selection
from parakeet_run.server_config import (
    DEFAULT_BATCH_QUEUE_WINDOW_MS,
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_MAX_QUEUE_SIZE,
    DEFAULT_OVERLAPPING_WINDOW_STREAMING_CONFIG,
    ServerConfig,
)
from parakeet_run.streaming import OverlappingWindowStreamConfig

app = typer.Typer(
    add_completion=False,
    help=(
        "Run the local transcription HTTP server. Prefer --preset for normal usage; "
        "use --runtime/--provider for advanced diagnostics."
    ),
    no_args_is_help=True,
)


class _LazyUvicorn:
    def run(self, *args, **kwargs):
        from parakeet_run.optional_deps import require_optional_dependency

        resolved_uvicorn = require_optional_dependency("uvicorn", extra="server", purpose="parakeet-server")
        return resolved_uvicorn.run(*args, **kwargs)


uvicorn = _LazyUvicorn()


def _config_error(message: str) -> typer.BadParameter:
    return typer.BadParameter(message)


@app.callback(invoke_without_command=True)
def main(
    model_path: Annotated[
        Path | None,
        typer.Option(
            "--model-path",
            envvar="PARAKEET_MODEL_PATH",
            help="Local model directory for the selected model family.",
        ),
    ] = None,
    model_family: Annotated[
        ModelFamily,
        typer.Option(
            "--model-family",
            envvar="PARAKEET_MODEL_FAMILY",
            help="Explicit model-family selector.",
        ),
    ] = ModelFamily.parakeet,
    preset: Annotated[
        Preset,
        typer.Option(
            "--preset",
            envvar="PARAKEET_PRESET",
            help=(
                "High-level invocation preset. Use this for common live-friendly choices or explicit backend "
                "selection; use --runtime/--provider for advanced or diagnostic overrides."
            ),
        ),
    ] = Preset.auto,
    runtime: Annotated[
        Runtime,
        typer.Option(
            "--runtime",
            envvar="PARAKEET_RUNTIME",
            help=(
                "Advanced runtime selector. Prefer --preset for normal usage; "
                "use --runtime only when forcing a specific runtime for debugging or experiments."
            ),
        ),
    ] = Runtime.auto,
    provider: Annotated[
        Provider,
        typer.Option(
            "--provider",
            envvar="PARAKEET_PROVIDER",
            help=(
                "Advanced compatibility ONNX provider selector. Prefer --preset; keep this for provider debugging "
                "or legacy compatibility. It is not the primary UX for native no-ORT Vulkan paths."
            ),
        ),
    ] = Provider.auto,
    precision: Annotated[
        Precision,
        typer.Option(
            "--precision",
            envvar="PARAKEET_PRECISION",
            help="Model precision variant to use.",
        ),
    ] = Precision.fp32,
    host: Annotated[
        str,
        typer.Option(
            "--host",
            envvar="PARAKEET_SERVER_HOST",
            help="Server bind address. Defaults to localhost for local-first use.",
        ),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option(
            "--port",
            envvar="PARAKEET_SERVER_PORT",
            min=1,
            max=65535,
            help="Server TCP port.",
        ),
    ] = 8765,
    log_level: Annotated[
        str,
        typer.Option(
            "--log-level",
            envvar="PARAKEET_SERVER_LOG_LEVEL",
            help="Python/uvicorn log level.",
        ),
    ] = "info",
    batch_queue_window_ms: Annotated[
        int,
        typer.Option(
            "--batch-queue-window-ms",
            envvar="PARAKEET_SERVER_BATCH_QUEUE_WINDOW_MS",
            min=0,
            help="Milliseconds to wait for compatible requests before processing a server batch.",
        ),
    ] = DEFAULT_BATCH_QUEUE_WINDOW_MS,
    max_batch_size: Annotated[
        int,
        typer.Option(
            "--max-batch-size",
            envvar="PARAKEET_SERVER_MAX_BATCH_SIZE",
            min=1,
            help="Maximum number of pending HTTP requests to group per server batch.",
        ),
    ] = DEFAULT_MAX_BATCH_SIZE,
    max_queue_size: Annotated[
        int,
        typer.Option(
            "--max-queue-size",
            envvar="PARAKEET_SERVER_MAX_QUEUE_SIZE",
            min=1,
            help="Maximum number of pending HTTP transcription requests before returning 429.",
        ),
    ] = DEFAULT_MAX_QUEUE_SIZE,
    warmup: Annotated[
        bool,
        typer.Option(
            "--warmup/--no-warmup",
            envvar="PARAKEET_SERVER_WARMUP",
            help="Load the selected model runtime during server startup instead of on the first request.",
        ),
    ] = False,
    enable_overlapping_window_streaming: Annotated[
        bool,
        typer.Option(
            "--enable-overlapping-window-streaming",
            envvar="PARAKEET_SERVER_ENABLE_OVERLAPPING_WINDOW_STREAMING",
            help="Opt into first-pass real streaming SSE via overlapping inference windows.",
        ),
    ] = False,
    left_context_secs: Annotated[
        float,
        typer.Option(
            "--left-context-secs",
            envvar="PARAKEET_SERVER_LEFT_CONTEXT_SECS",
            min=0.0,
            help="Left-context audio retained for overlapping-window streaming.",
        ),
    ] = DEFAULT_OVERLAPPING_WINDOW_STREAMING_CONFIG.left_context_secs,
    chunk_secs: Annotated[
        float,
        typer.Option(
            "--chunk-secs",
            envvar="PARAKEET_SERVER_CHUNK_SECS",
            min=0.001,
            help="Chunk size in seconds for overlapping-window streaming updates.",
        ),
    ] = DEFAULT_OVERLAPPING_WINDOW_STREAMING_CONFIG.chunk_secs,
    right_context_secs: Annotated[
        float,
        typer.Option(
            "--right-context-secs",
            envvar="PARAKEET_SERVER_RIGHT_CONTEXT_SECS",
            min=0.0,
            help="Right-context audio awaited before emitting an overlapping-window update.",
        ),
    ] = DEFAULT_OVERLAPPING_WINDOW_STREAMING_CONFIG.right_context_secs,
    mutable_tail_tokens: Annotated[
        int,
        typer.Option(
            "--mutable-tail-tokens",
            envvar="PARAKEET_SERVER_MUTABLE_TAIL_TOKENS",
            min=1,
            help="Number of recent transcript tokens that overlapping-window dedup may revise.",
        ),
    ] = DEFAULT_OVERLAPPING_WINDOW_STREAMING_CONFIG.mutable_tail_tokens,
) -> None:
    """Run the local transcription server."""

    if model_path is None:
        raise _config_error(MODEL_PATH_HELP)

    try:
        runtime_config = build_resolved_runtime_config(
            preset=preset,
            model_family=model_family,
            runtime=runtime,
            provider=provider,
            model_path=model_path,
        )
    except ValueError as exc:
        raise _config_error(str(exc)) from exc
    model_family = runtime_config.model_family
    runtime = runtime_config.runtime
    resolved_provider = runtime_config.provider
    if runtime in (Runtime.standalone_vulkan_fast, Runtime.standalone_vulkan_exact):
        raise _config_error(
            f"--runtime {runtime.value} is not server-exposed yet; standalone Vulkan runtimes remain batch-only for now"
        )
    if runtime is Runtime.nemotron_no_ort and model_family is not ModelFamily.nemotron_streaming:
        raise _config_error("--runtime nemotron-no-ort currently requires --model-family nemotron-streaming")

    try:
        validate_model_family_selection(model_family=model_family, model_path=model_path)
    except (ParakeetRunError, ValueError) as exc:
        raise _config_error(str(exc)) from exc

    logging.basicConfig(level=getattr(logging, log_level.upper(), logging.INFO))
    runtime_summary = " ".join(runtime_config.summary_items())
    selection_reason = f" selection_reason={runtime_config.selection_reason}" if runtime_config.selection_reason else ""
    typer.echo(
        "starting parakeet-server "
        f"preset={runtime_config.preset.value} host={host} port={port} "
        f"model_family={model_family.value} model_path={model_path} "
        f"runtime={runtime.value} provider={resolved_provider.value} "
        f"precision={precision.value} batch_queue_window_ms={batch_queue_window_ms} "
        f"max_batch_size={max_batch_size} max_queue_size={max_queue_size} warmup={warmup} "
        f"enable_overlapping_window_streaming={enable_overlapping_window_streaming} "
        f"left_context_secs={left_context_secs} chunk_secs={chunk_secs} "
        f"right_context_secs={right_context_secs} mutable_tail_tokens={mutable_tail_tokens}"
        f"{(' runtime_overrides=' + runtime_summary) if runtime_summary else ''}"
        f"{selection_reason}",
        err=True,
    )
    from parakeet_run.optional_deps import require_optional_dependency

    require_optional_dependency("fastapi", extra="server", purpose="parakeet-server")
    from parakeet_run.api import create_app

    api = create_app(
        ServerConfig(
            model_path=model_path,
            model_family=model_family,
            runtime=runtime,
            provider=resolved_provider,
            precision=precision,
            runtime_config=runtime_config,
            batch_queue_window_ms=batch_queue_window_ms,
            max_batch_size=max_batch_size,
            max_queue_size=max_queue_size,
            warmup_runtime=warmup,
            overlapping_window_streaming=OverlappingWindowStreamConfig(
                enabled=enable_overlapping_window_streaming,
                left_context_secs=left_context_secs,
                chunk_secs=chunk_secs,
                right_context_secs=right_context_secs,
                mutable_tail_tokens=mutable_tail_tokens,
            ),
        )
    )
    uvicorn.run(api, host=host, port=port, log_level=log_level)
