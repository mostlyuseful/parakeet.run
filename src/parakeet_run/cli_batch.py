"""Batch transcription CLI entry point."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from parakeet_run import mock_backend
from parakeet_run.audio import load_wav_info
from parakeet_run.benchmark import format_benchmark_report, run_onnx_benchmark
from parakeet_run.config import (
    MODEL_PATH_HELP,
    Backend,
    BatchConfig,
    ModelFamily,
    OutputFormat,
    Precision,
    Preset,
    Provider,
    Runtime,
    build_batch_config,
)
from parakeet_run.errors import ParakeetRunError
from parakeet_run.model import format_model_contract, inspect_cpu_model
from parakeet_run.model_family import describe_model_family_path, validate_model_family_selection
from parakeet_run.onnx_backend import transcribe_file
from parakeet_run.output import make_output_payload, write_json_outputs
from parakeet_run.streaming import materialize_stdin_wav

app = typer.Typer(
    add_completion=False,
    help="Batch transcribe local audio files.",
    no_args_is_help=True,
)


def _config_error(message: str) -> typer.BadParameter:
    return typer.BadParameter(message)


def _mock_stream_transcript(input_ref: str) -> str:
    if input_ref != "-":
        return mock_backend.transcribe(input_ref)
    with materialize_stdin_wav() as stream:
        info = load_wav_info(stream.path)
        typer.echo(
            "stream=true input=- "
            f"stream_bytes={stream.byte_count} stream_chunks={stream.chunk_count} "
            "mode=chunked-stdin-simulation",
            err=True,
        )
        return f"mock transcript for <stdin> ({info.duration_seconds:.2f}s, {info.sample_rate} Hz, {info.channels} ch)"


def _result_from_transcription(
    transcription,
    *,
    input_ref: str,
    runtime: Runtime,
    model_family: ModelFamily,
) -> dict[str, object]:
    return {
        "input": input_ref,
        "text": transcription.text,
        "model_path": str(transcription.model_path),
        "precision": transcription.precision.value,
        "model_family": model_family.value,
        "requested_runtime": runtime.value,
        "provider": transcription.provider,
        "requested_provider": transcription.requested_provider.value,
        "available_providers": list(transcription.available_providers),
        "fallback_used": transcription.fallback_used,
        "fallback_reason": transcription.fallback_reason,
    }


def _emit_results(config: BatchConfig, results: list[dict[str, object]]) -> None:
    if config.output_format is OutputFormat.json:
        if config.out_dir is not None:
            write_json_outputs(results, config.out_dir)
        typer.echo(json.dumps(make_output_payload(results), indent=2))
        return
    for result in results:
        typer.echo(result["text"])


def _emit_invocation_log(config: BatchConfig) -> None:
    if config.output_format is OutputFormat.json:
        return
    runtime_summary = " ".join(config.runtime_config.summary_items())
    selection_reason = (
        f" selection_reason={config.runtime_config.selection_reason}" if config.runtime_config.selection_reason else ""
    )
    typer.echo(
        "starting parakeet-batch "
        f"preset={config.preset.value} backend={config.backend.value} model_family={config.model_family.value} "
        f"runtime={config.runtime.value} provider={config.provider.value} precision={config.precision.value} "
        f"batch_size={config.batch_size} stream={config.stream}"
        f"{(' runtime_overrides=' + runtime_summary) if runtime_summary else ''}"
        f"{selection_reason}",
        err=True,
    )


def _transcribe_onnx_input(config: BatchConfig, input_path: str):
    assert config.model_path is not None
    if config.stream and input_path == "-":
        with materialize_stdin_wav() as stream:
            transcription = transcribe_file(
                input_path=str(stream.path),
                model_path=config.model_path,
                precision=config.precision,
                provider=config.provider,
                model_family=config.model_family,
                runtime=config.runtime,
                runtime_config=config.runtime_config,
            )
            stream_metadata = (
                " stream=true input=- "
                f"stream_bytes={stream.byte_count} stream_chunks={stream.chunk_count} "
                "mode=chunked-stdin-simulation"
            )
            return transcription, stream_metadata
    transcription = transcribe_file(
        input_path=input_path,
        model_path=config.model_path,
        precision=config.precision,
        provider=config.provider,
        model_family=config.model_family,
        runtime=config.runtime,
        runtime_config=config.runtime_config,
    )
    stream_metadata = " stream=true mode=file-simulation" if config.stream else ""
    return transcription, stream_metadata


def _load_standalone_vulkan_fast_transcriber():
    from parakeet_run.standalone_vulkan_backend import transcribe_file_fast

    return transcribe_file_fast


def _load_standalone_vulkan_exact_transcriber():
    from parakeet_run.standalone_vulkan_backend import transcribe_file_exact

    return transcribe_file_exact


def _transcribe_standalone_vulkan_input(config: BatchConfig, input_path: str):
    if config.runtime is Runtime.standalone_vulkan_fast:
        transcribe_file_standalone_vulkan = _load_standalone_vulkan_fast_transcriber()
    else:
        transcribe_file_standalone_vulkan = _load_standalone_vulkan_exact_transcriber()

    assert config.model_path is not None
    if config.stream and input_path == "-":
        with materialize_stdin_wav() as stream:
            transcription = transcribe_file_standalone_vulkan(
                input_path=str(stream.path),
                model_path=config.model_path,
                precision=config.precision,
                provider=config.provider,
            )
            stream_metadata = (
                " stream=true input=- "
                f"stream_bytes={stream.byte_count} stream_chunks={stream.chunk_count} "
                "mode=chunked-stdin-simulation"
            )
            return transcription, stream_metadata
    transcription = transcribe_file_standalone_vulkan(
        input_path=input_path,
        model_path=config.model_path,
        precision=config.precision,
        provider=config.provider,
    )
    stream_metadata = " stream=true mode=file-simulation" if config.stream else ""
    return transcription, stream_metadata


def _run_onnx(config: BatchConfig, *, describe_model: bool, allow_unsafe_standalone_vulkan: bool) -> None:
    assert config.model_path is not None
    if (
        config.runtime in (Runtime.standalone_vulkan_fast, Runtime.standalone_vulkan_exact)
        and not allow_unsafe_standalone_vulkan
    ):
        raise typer.BadParameter(
            "standalone Vulkan runtimes currently require --allow-unsafe-standalone-vulkan; "
            "the real GPU encoder path is wired through the CLI, but it is still experimental and not yet "
            "safe for unconditional exposure"
        )
    if config.benchmark:
        if config.runtime in (Runtime.standalone_vulkan_fast, Runtime.standalone_vulkan_exact):
            raise typer.BadParameter(f"--benchmark is not supported yet with --runtime {config.runtime.value}")
        report = run_onnx_benchmark(
            input_paths=config.input_paths,
            model_path=config.model_path,
            precision=config.precision,
        )
        if config.output_format is OutputFormat.json:
            typer.echo(json.dumps(report.to_dict(), indent=2))
        else:
            typer.echo(format_benchmark_report(report))
        return

    try:
        validate_model_family_selection(model_family=config.model_family, model_path=config.model_path)
    except (FileNotFoundError, ParakeetRunError, RuntimeError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if describe_model:
        try:
            if config.model_family is ModelFamily.nemotron_streaming:
                typer.echo(describe_model_family_path(model_family=config.model_family, model_path=config.model_path))
            else:
                contract = inspect_cpu_model(config.model_path, config.precision)
                typer.echo(format_model_contract(contract))
        except (FileNotFoundError, ParakeetRunError, RuntimeError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        return

    results = []
    for input_path in config.input_paths:
        try:
            if config.runtime in (Runtime.standalone_vulkan_fast, Runtime.standalone_vulkan_exact):
                transcription, stream_metadata = _transcribe_standalone_vulkan_input(config, input_path)
            else:
                transcription, stream_metadata = _transcribe_onnx_input(config, input_path)
        except (ParakeetRunError, RuntimeError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        provider_log = (
            "backend=onnx "
            f"preset={config.preset.value} "
            f"model_family={config.model_family.value} "
            f"runtime={config.runtime.value} "
            f"input={input_path} "
            f"model_path={transcription.model_path} "
            f"precision={transcription.precision.value} "
            f"requested_provider={config.provider.value} "
            f"execution_provider={transcription.provider} "
            f"available_providers={','.join(transcription.available_providers)} "
            f"batch_size={config.batch_size}"
            f"{stream_metadata}"
        )
        if config.runtime is Runtime.standalone_vulkan_fast:
            provider_log += " experimental_runtime=standalone-vulkan-fast transcript_parity_status=approximate"
        elif config.runtime is Runtime.standalone_vulkan_exact:
            provider_log += (
                " experimental_runtime=standalone-vulkan-exact transcript_parity_status=exact-on-canonical-fixtures"
            )
        if transcription.fallback_used:
            provider_log += f" fallback={transcription.fallback_reason}"
        typer.echo(provider_log, err=True)
        results.append(
            _result_from_transcription(
                transcription,
                input_ref=input_path,
                runtime=config.runtime,
                model_family=config.model_family,
            )
        )
    _emit_results(config, results)


def _run_mock(config: BatchConfig) -> None:
    try:
        if config.stream:
            results = [{"input": config.input_paths[0], "text": _mock_stream_transcript(config.input_paths[0])}]
        else:
            results = [
                {"input": input_ref, "text": mock_backend.transcribe(input_ref)} for input_ref in config.input_paths
            ]
    except ParakeetRunError as exc:
        raise typer.BadParameter(str(exc)) from exc
    _emit_results(config, results)


@app.command()
def main(
    input_paths: Annotated[
        list[str] | None,
        typer.Argument(help="Audio file path(s) to transcribe. Use '-' for stdin."),
    ] = None,
    backend: Annotated[
        Backend,
        typer.Option(
            "--backend",
            envvar="PARAKEET_BACKEND",
            help="Transcription backend to use.",
        ),
    ] = Backend.onnx,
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
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch-size",
            envvar="PARAKEET_BATCH_SIZE",
            min=1,
            help="Maximum number of files to process per batch.",
        ),
    ] = 1,
    output_format: Annotated[
        OutputFormat,
        typer.Option(
            "--output-format",
            envvar="PARAKEET_OUTPUT_FORMAT",
            help="Output format. SRT is deferred until timestamps exist.",
        ),
    ] = OutputFormat.text,
    out_dir: Annotated[
        Path | None,
        typer.Option(
            "--out-dir",
            envvar="PARAKEET_OUT_DIR",
            help="Optional output directory for future file output modes.",
        ),
    ] = None,
    benchmark: Annotated[
        bool,
        typer.Option(
            "--benchmark",
            envvar="PARAKEET_BENCHMARK",
            help="Run opt-in benchmark mode when supported.",
        ),
    ] = False,
    describe_model: Annotated[
        bool,
        typer.Option(
            "--describe-model",
            help="Load the selected ONNX model on CPU and print graph input/output metadata.",
        ),
    ] = False,
    stream: Annotated[
        bool,
        typer.Option(
            "--stream",
            help=(
                "Read one input as a streaming simulation. Use '-' to read a WAV stream from stdin; "
                "the current ONNX backend transcribes after EOF."
            ),
        ),
    ] = False,
    allow_unsafe_standalone_vulkan: Annotated[
        bool,
        typer.Option(
            "--allow-unsafe-standalone-vulkan",
            help=(
                "Opt into the experimental standalone Vulkan encoder runtime. This path is real GPU execution, "
                "but it is not yet parity-stable or crash-hardened enough for unconditional user exposure."
            ),
        ),
    ] = False,
) -> None:
    """Batch transcribe local audio files."""

    resolved_input_paths = input_paths or []
    if not resolved_input_paths and not describe_model:
        raise _config_error("at least one input path is required unless --describe-model is used")

    try:
        config = build_batch_config(
            input_paths=resolved_input_paths,
            backend=backend,
            model_family=model_family,
            model_path=model_path,
            preset=preset,
            runtime=runtime,
            provider=provider,
            precision=precision,
            batch_size=batch_size,
            output_format=output_format,
            out_dir=out_dir,
            benchmark=benchmark,
            stream=stream,
        )
    except ValueError as exc:
        if str(exc) == MODEL_PATH_HELP:
            raise _config_error(str(exc)) from exc
        raise _config_error(str(exc)) from exc

    _emit_invocation_log(config)

    if config.backend is Backend.onnx:
        _run_onnx(
            config,
            describe_model=describe_model,
            allow_unsafe_standalone_vulkan=allow_unsafe_standalone_vulkan,
        )
        return

    if config.benchmark:
        raise typer.BadParameter("--benchmark is supported only with --backend onnx")
    _run_mock(config)
