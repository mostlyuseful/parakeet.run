"""ONNX ASR backend integration."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parakeet_run.config import ModelFamily, Precision, Provider, ResolvedRuntimeConfig, Runtime
from parakeet_run.errors import AudioInputError, ModelInputError, ParakeetRunError
from parakeet_run.providers import CPU_EXECUTION_PROVIDER, resolve_onnxruntime_providers_for_model_family


@dataclass(frozen=True)
class OnnxTranscription:
    """A single ONNX transcription result."""

    input: str
    text: str
    model_path: Path
    precision: Precision
    provider: str
    requested_provider: Provider
    available_providers: tuple[str, ...]
    fallback_used: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class OnnxModelRuntime:
    """Reusable loaded ONNX ASR model plus provider metadata."""

    model: Any
    model_path: Path
    precision: Precision
    provider: str
    requested_provider: Provider
    available_providers: tuple[str, ...]
    fallback_used: bool
    fallback_reason: str | None


@dataclass(frozen=True)
class OnnxModelRuntimeLoadResult:
    """Loaded runtime plus its cold-load duration."""

    runtime: OnnxModelRuntime
    load_seconds: float


@dataclass(frozen=True)
class CachedOnnxModelRuntime:
    """Thread-safe reusable runtime wrapper for server-side caching."""

    runtime: OnnxModelRuntime
    lock: threading.Lock


def _quantization(precision: Precision) -> str | None:
    if precision is Precision.int8:
        return "int8"
    return None


def load_parakeet_onnx_asr_model(*, model_path: Path, precision: Precision, providers: list[str]):
    """Load the Parakeet ONNX ASR adapter with deterministic CPU preprocessing.

    The experimental Vulkan kernels target the Parakeet ASR graph, not audio
    preprocessing. Keeping `onnx-asr` preprocessing/resampling on CPU avoids tiny
    provider-dependent feature drift before the encoder and makes CPU/Vulkan
    tensor parity diagnose the model path itself.
    """

    import onnx_asr

    return onnx_asr.load_model(
        "nemo-parakeet-tdt-0.6b-v3",
        path=model_path,
        quantization=_quantization(precision),
        providers=providers,
        preprocessor_config={
            "providers": [CPU_EXECUTION_PROVIDER],
            "provider_options": None,
            "sess_options": None,
            "max_concurrent_workers": 1,
            "use_numpy_preprocessors": True,
        },
        resampler_config={
            "providers": [CPU_EXECUTION_PROVIDER],
            "provider_options": None,
            "sess_options": None,
        },
    )


def load_onnx_model_runtime(
    *,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    runtime: Runtime = Runtime.auto,
    model_family: ModelFamily = ModelFamily.parakeet,
    runtime_config: ResolvedRuntimeConfig | None = None,
) -> OnnxModelRuntimeLoadResult:
    """Load a reusable ONNX ASR runtime and record cold-load timing."""

    provider_selection = resolve_onnxruntime_providers_for_model_family(provider, model_family=model_family)
    providers = list(provider_selection.providers)
    started = time.perf_counter()
    try:
        if model_family is ModelFamily.nemotron_streaming and runtime is Runtime.nemotron_no_ort:
            from parakeet_run.nemotron_no_ort_backend import load_nemotron_no_ort_asr_model

            model = load_nemotron_no_ort_asr_model(model_path=model_path, runtime_config=runtime_config)
        elif model_family is ModelFamily.nemotron_streaming:
            from parakeet_run.nemotron_onnx_backend import load_nemotron_onnx_asr_model

            model = load_nemotron_onnx_asr_model(
                model_path=model_path,
                encoder_providers=providers,
                decoder_providers=[CPU_EXECUTION_PROVIDER],
                runtime_config=runtime_config,
            )
        else:
            model = load_parakeet_onnx_asr_model(model_path=model_path, precision=precision, providers=providers)
    except FileNotFoundError as exc:
        raise ModelInputError(
            f"invalid model path: {model_path}. Expected Parakeet ONNX export files such as "
            "encoder-model.onnx, decoder_joint-model.onnx, vocab.txt, and config.json."
        ) from exc
    except ParakeetRunError:
        raise
    except Exception as exc:
        raise ModelInputError(f"failed to load ONNX model from {model_path}: {exc}") from exc

    runtime = OnnxModelRuntime(
        model=model,
        model_path=model_path,
        precision=precision,
        provider="nemotron-no-ort" if runtime is Runtime.nemotron_no_ort else providers[0],
        requested_provider=provider,
        available_providers=("nemotron-no-ort",)
        if runtime is Runtime.nemotron_no_ort
        else provider_selection.available,
        fallback_used=provider_selection.fallback_used,
        fallback_reason=provider_selection.fallback_reason,
    )
    return OnnxModelRuntimeLoadResult(runtime=runtime, load_seconds=time.perf_counter() - started)


def transcribe_with_runtime(*, input_path: str, runtime: OnnxModelRuntime) -> OnnxTranscription:
    """Transcribe one WAV file with a preloaded ONNX ASR runtime."""

    if input_path == "-":
        raise ValueError("stdin is not supported by the ONNX backend yet")

    try:
        result = runtime.model.recognize(input_path)
    except FileNotFoundError as exc:
        raise AudioInputError(f"audio file does not exist: {input_path}") from exc
    except Exception as exc:
        message = str(exc)
        if "wave" in message.lower() or "audio" in message.lower() or "format" in message.lower():
            raise AudioInputError(
                f"unsupported or corrupt audio file: {input_path}. Use a PCM WAV file or convert it with ffmpeg, "
                "for example: ffmpeg -i input.ext -ar 16000 -ac 1 output.wav"
            ) from exc
        raise
    if not isinstance(result, str):
        raise RuntimeError(f"expected single transcription string, got {type(result).__name__}")

    return OnnxTranscription(
        input=input_path,
        text=result,
        model_path=runtime.model_path,
        precision=runtime.precision,
        provider=runtime.provider,
        requested_provider=runtime.requested_provider,
        available_providers=runtime.available_providers,
        fallback_used=runtime.fallback_used,
        fallback_reason=runtime.fallback_reason,
    )


def transcribe_file(
    *,
    input_path: str,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    model_family: ModelFamily = ModelFamily.parakeet,
    runtime: Runtime = Runtime.auto,
    runtime_config: ResolvedRuntimeConfig | None = None,
) -> OnnxTranscription:
    """Transcribe one WAV file using the local Parakeet ONNX export on CPU.

    Preprocessing and TDT decoding are delegated to `onnx-asr`, the library used by
    the ONNX export's model card. This keeps the first real CPU CLI path small
    while still exercising the local ONNX encoder/decoder files.
    """

    if input_path == "-":
        raise ValueError("stdin is not supported by the ONNX backend yet")

    load_result = load_onnx_model_runtime(
        model_path=model_path,
        precision=precision,
        provider=provider,
        model_family=model_family,
        runtime=runtime,
        runtime_config=runtime_config,
    )
    return transcribe_with_runtime(input_path=input_path, runtime=load_result.runtime)
