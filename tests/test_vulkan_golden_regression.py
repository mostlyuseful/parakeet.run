from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import OnnxTranscription, transcribe_file
from parakeet_run.text_metrics import character_error_rate, word_error_rate

FIXTURES_DIR = Path(__file__).parent / "fixtures"
LIBRISPEECH_DUMMY_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"
LIBRISPEECH_DUMMY_TXT = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.txt"
REPO_ROOT = Path(__file__).resolve().parents[1]
ASSIGNMENT_TOOL_PATH = REPO_ROOT / "tools" / "verify_vulkan_encoder_assignment.py"
VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"
WER_THRESHOLD = 0.10
CER_THRESHOLD = 0.05


def _vulkan_execution_provider_available() -> bool:
    import onnxruntime as ort

    return VULKAN_EXECUTION_PROVIDER in ort.get_available_providers()


def _load_assignment_tool() -> Any:
    spec = importlib.util.spec_from_file_location("verify_vulkan_encoder_assignment", ASSIGNMENT_TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _format_failure(
    *,
    transcription: OnnxTranscription,
    wer: float,
    cer: float,
    assignment_report: Any,
) -> str:
    assignment_tool = _load_assignment_tool()
    return "\n".join(
        [
            "Vulkan golden ASR regression failed",
            f"transcript: {transcription.text!r}",
            f"normalized WER: {wer:.6f}",
            f"normalized CER: {cer:.6f}",
            f"selected provider: {transcription.provider}",
            f"requested provider: {transcription.requested_provider.value}",
            f"available providers: {', '.join(transcription.available_providers)}",
            f"model path: {transcription.model_path}",
            f"precision: {transcription.precision.value}",
            f"fallback used: {transcription.fallback_used}",
            f"fallback reason: {transcription.fallback_reason}",
            "encoder assignment report:",
            json.dumps(assignment_tool.report_to_jsonable(assignment_report), indent=2, sort_keys=True),
        ]
    )


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_MODEL_PATH"),
    reason="set PARAKEET_TEST_MODEL_PATH to run Vulkan golden ASR regression against a local ONNX model",
)
def test_librispeech_dummy_vulkan_golden_regression() -> None:
    if not _vulkan_execution_provider_available():
        pytest.skip("custom ONNX Runtime wheel with VulkanExecutionProvider is unavailable")

    assignment_tool = _load_assignment_tool()
    model_path = Path(os.environ["PARAKEET_TEST_MODEL_PATH"])
    encoder_model = assignment_tool.resolve_encoder_model(model_path)
    assignment_report = assignment_tool.run_encoder_assignment(
        model_path=encoder_model,
        provider=VULKAN_EXECUTION_PROVIDER,
        batch=1,
        frames=256,
        keep_profile=False,
    )
    try:
        assignment_tool.validate_assignment_requirements(
            assignment_report,
            min_provider_matmuls=1,
            require_all_projection_matmuls=True,
            allow_no_provider_matmul=False,
        )
    except SystemExit as exc:
        pytest.fail(
            "VulkanExecutionProvider is available, but the audited encoder partition did not execute on Vulkan: "
            f"{exc}\n{json.dumps(assignment_tool.report_to_jsonable(assignment_report), indent=2, sort_keys=True)}"
        )

    canonical = LIBRISPEECH_DUMMY_TXT.read_text(encoding="utf-8").strip()
    transcription = transcribe_file(
        input_path=str(LIBRISPEECH_DUMMY_WAV),
        model_path=model_path,
        precision=Precision.fp32,
        provider=Provider.vulkan,
    )
    wer = word_error_rate(canonical, transcription.text)
    cer = character_error_rate(canonical, transcription.text)
    failure_message = _format_failure(
        transcription=transcription,
        wer=wer,
        cer=cer,
        assignment_report=assignment_report,
    )

    assert transcription.requested_provider is Provider.vulkan, failure_message
    assert transcription.provider == VULKAN_EXECUTION_PROVIDER, failure_message
    assert not transcription.fallback_used, failure_message
    assert wer <= WER_THRESHOLD, failure_message
    assert cer <= CER_THRESHOLD, failure_message
