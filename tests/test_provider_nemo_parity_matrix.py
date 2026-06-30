from __future__ import annotations

import difflib
import functools
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import OnnxTranscription, transcribe_file
from parakeet_run.providers import VULKAN_EXECUTION_PROVIDER, available_onnxruntime_providers
from parakeet_run.tensor_parity import capture_onnx_boundary_tensors, compare_tensors, format_tensor_comparison_failures
from parakeet_run.text_metrics import character_error_rate, word_error_rate

FIXTURES_DIR = Path(__file__).parent / "fixtures"
LIBRISPEECH_DUMMY_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"
REPO_ROOT = Path(__file__).resolve().parents[1]
VALIDATE_VS_NEMO_PATH = REPO_ROOT / "tools" / "validate_vs_nemo.py"
ASSIGNMENT_TOOL_PATH = REPO_ROOT / "tools" / "verify_vulkan_encoder_assignment.py"
PROVIDER_MATRIX = (Provider.cpu, Provider.auto, Provider.vulkan)


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@functools.cache
def _validate_vs_nemo() -> Any:
    return _load_module(VALIDATE_VS_NEMO_PATH, "validate_vs_nemo_provider_matrix")


@functools.cache
def _assignment_tool() -> Any:
    return _load_module(ASSIGNMENT_TOOL_PATH, "verify_vulkan_encoder_assignment_provider_matrix")


@functools.cache
def _cached_encoder_assignment(model_path: str) -> Any:
    assignment_tool = _assignment_tool()
    encoder_model = assignment_tool.resolve_encoder_model(Path(model_path))
    report = assignment_tool.run_encoder_assignment(
        model_path=encoder_model,
        provider=VULKAN_EXECUTION_PROVIDER,
        batch=1,
        frames=256,
        keep_profile=False,
    )
    assignment_tool.validate_assignment_requirements(
        report,
        min_provider_matmuls=1,
        require_all_projection_matmuls=True,
        allow_no_provider_matmul=False,
    )
    return report


@pytest.fixture(scope="module")
def model_path() -> Path:
    if not os.environ.get("PARAKEET_TEST_MODEL_PATH"):
        pytest.skip("set PARAKEET_TEST_MODEL_PATH to run provider parity matrix against local ONNX model")
    return Path(os.environ["PARAKEET_TEST_MODEL_PATH"])


@pytest.fixture(scope="module")
def nemo_text() -> str:
    validate_vs_nemo = _validate_vs_nemo()
    if not validate_vs_nemo.is_nemo_available():
        pytest.skip("install NVIDIA NeMo ASR with uv, for example: uv run --with 'nemo_toolkit[asr]' pytest")
    return validate_vs_nemo.transcribe_with_nemo(LIBRISPEECH_DUMMY_WAV)


@pytest.fixture(scope="module")
def cpu_baseline(model_path: Path, nemo_text: str) -> OnnxTranscription:
    transcription = transcribe_file(
        input_path=str(LIBRISPEECH_DUMMY_WAV),
        model_path=model_path,
        precision=Precision.fp32,
        provider=Provider.cpu,
    )
    if transcription.text != nemo_text:
        pytest.fail(_format_provider_parity_failure(transcription, nemo_text=nemo_text, cpu_text=transcription.text))
    return transcription


def _transcript_diff(reference: str, hypothesis: str) -> str:
    return "\n".join(
        difflib.unified_diff(
            [reference],
            [hypothesis],
            fromfile="reference",
            tofile="hypothesis",
            lineterm="",
        )
    )


def _tensor_diff_diagnostics(*, model_path: Path, provider: Provider) -> str:
    try:
        cpu_capture = capture_onnx_boundary_tensors(
            audio_path=LIBRISPEECH_DUMMY_WAV,
            model_path=model_path,
            precision=Precision.fp32,
            provider=Provider.cpu,
        )
        provider_capture = capture_onnx_boundary_tensors(
            audio_path=LIBRISPEECH_DUMMY_WAV,
            model_path=model_path,
            precision=Precision.fp32,
            provider=provider,
        )
        comparisons = compare_tensors(expected=cpu_capture.tensors, actual=provider_capture.tensors)
    except Exception as exc:  # pragma: no cover - diagnostic best effort
        return f"tensor diff diagnostics unavailable: {type(exc).__name__}: {exc}"
    return format_tensor_comparison_failures(comparisons)


def _format_provider_parity_failure(
    transcription: OnnxTranscription,
    *,
    nemo_text: str,
    cpu_text: str,
    assignment_report: Any | None = None,
) -> str:
    wer_vs_nemo = word_error_rate(nemo_text, transcription.text)
    cer_vs_nemo = character_error_rate(nemo_text, transcription.text)
    wer_vs_cpu = word_error_rate(cpu_text, transcription.text)
    cer_vs_cpu = character_error_rate(cpu_text, transcription.text)
    lines = [
        "Provider NeMo/CPU ONNX parity failed",
        f"requested provider: {transcription.requested_provider.value}",
        f"selected provider: {transcription.provider}",
        f"available providers: {', '.join(transcription.available_providers)}",
        f"precision: {transcription.precision.value}",
        f"fallback used: {transcription.fallback_used}",
        f"fallback reason: {transcription.fallback_reason}",
        f"model path: {transcription.model_path}",
        f"NeMo text: {nemo_text!r}",
        f"CPU ONNX text: {cpu_text!r}",
        f"provider text: {transcription.text!r}",
        f"WER vs NeMo: {wer_vs_nemo:.6f}",
        f"CER vs NeMo: {cer_vs_nemo:.6f}",
        f"WER vs CPU ONNX: {wer_vs_cpu:.6f}",
        f"CER vs CPU ONNX: {cer_vs_cpu:.6f}",
        "transcript diff vs NeMo:",
        _transcript_diff(nemo_text, transcription.text),
    ]
    if assignment_report is not None:
        lines.extend(
            [
                "encoder assignment report:",
                json.dumps(_assignment_tool().report_to_jsonable(assignment_report), indent=2, sort_keys=True),
            ]
        )
    lines.extend(
        [
            "tensor diff diagnostics:",
            _tensor_diff_diagnostics(model_path=transcription.model_path, provider=transcription.requested_provider),
        ]
    )
    return "\n".join(lines)


def _assert_provider_execution(transcription: OnnxTranscription) -> Any | None:
    if transcription.requested_provider is Provider.vulkan:
        assert transcription.provider == VULKAN_EXECUTION_PROVIDER
        assert not transcription.fallback_used
        return _cached_encoder_assignment(str(transcription.model_path))
    if transcription.requested_provider is Provider.auto and transcription.provider == VULKAN_EXECUTION_PROVIDER:
        return _cached_encoder_assignment(str(transcription.model_path))
    return None


@pytest.mark.parametrize("provider", PROVIDER_MATRIX, ids=[provider.value for provider in PROVIDER_MATRIX])
def test_provider_matrix_matches_nemo_and_cpu_onnx(
    provider: Provider,
    model_path: Path,
    nemo_text: str,
    cpu_baseline: OnnxTranscription,
) -> None:
    available = available_onnxruntime_providers()
    if provider is Provider.vulkan and VULKAN_EXECUTION_PROVIDER not in available:
        pytest.skip("explicit Vulkan provider unavailable in this ONNX Runtime build")

    transcription = transcribe_file(
        input_path=str(LIBRISPEECH_DUMMY_WAV),
        model_path=model_path,
        precision=Precision.fp32,
        provider=provider,
    )
    assignment_report = _assert_provider_execution(transcription)
    failure_message = _format_provider_parity_failure(
        transcription,
        nemo_text=nemo_text,
        cpu_text=cpu_baseline.text,
        assignment_report=assignment_report,
    )

    assert transcription.text == nemo_text, failure_message
    assert transcription.text == cpu_baseline.text, failure_message


def test_provider_matrix_explicit_vulkan_unavailable_policy() -> None:
    if VULKAN_EXECUTION_PROVIDER in available_onnxruntime_providers():
        pytest.skip("VulkanExecutionProvider is available; explicit Vulkan policy is covered by the matrix")

    from parakeet_run.errors import ProviderInputError
    from parakeet_run.providers import resolve_onnxruntime_providers

    with pytest.raises(ProviderInputError, match="VulkanExecutionProvider is not available"):
        resolve_onnxruntime_providers(Provider.vulkan, available=("CPUExecutionProvider",))
