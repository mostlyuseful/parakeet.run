from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from parakeet_run.config import Precision, Provider

REPO_ROOT = Path(__file__).resolve().parents[1]
VALIDATE_VS_NEMO_PATH = REPO_ROOT / "tools" / "validate_vs_nemo.py"
_spec = importlib.util.spec_from_file_location("validate_vs_nemo", VALIDATE_VS_NEMO_PATH)
assert _spec is not None and _spec.loader is not None
validate_vs_nemo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = validate_vs_nemo
_spec.loader.exec_module(validate_vs_nemo)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
LIBRISPEECH_DUMMY_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"


def test_extract_transcript_text_accepts_string_and_hypothesis_object() -> None:
    class Hypothesis:
        text = "hello from nemo"

    assert validate_vs_nemo._extract_transcript_text("hello") == "hello"
    assert validate_vs_nemo._extract_transcript_text(Hypothesis()) == "hello from nemo"
    assert validate_vs_nemo._extract_transcript_text({"text": "hello from dict"}) == "hello from dict"


def test_format_parity_failure_includes_required_diagnostics() -> None:
    report = validate_vs_nemo.NemoParityReport(
        audio_path=str(LIBRISPEECH_DUMMY_WAV),
        nemo_model=validate_vs_nemo.DEFAULT_NEMO_MODEL,
        nemo_text="Mister Quilter is the apostle",
        onnx_text="mister quilter is apostle",
        exact_match=False,
        normalized_wer=0.2,
        normalized_cer=0.1,
        selected_provider="CPUExecutionProvider",
        requested_provider="cpu",
        available_providers=("CPUExecutionProvider",),
        model_path=validate_vs_nemo.ModelPathMetadata.from_path(Path("/missing/model")),
        precision="fp32",
        fallback_used=False,
        fallback_reason=None,
    )

    message = validate_vs_nemo.format_parity_failure(report)

    assert "NeMo text: 'Mister Quilter is the apostle'" in message
    assert "ONNX text: 'mister quilter is apostle'" in message
    assert "normalized WER: 0.200000" in message
    assert "normalized CER: 0.100000" in message
    assert "selected provider: CPUExecutionProvider" in message
    assert "model path metadata:" in message
    assert asdict(report.model_path)["path"] in message


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_MODEL_PATH"),
    reason="set PARAKEET_TEST_MODEL_PATH to run NeMo parity against local ONNX model",
)
def test_librispeech_dummy_exact_nemo_parity() -> None:
    if not validate_vs_nemo.is_nemo_available():
        pytest.skip("install NVIDIA NeMo ASR with uv, for example: uv run --with 'nemo_toolkit[asr]' pytest")

    report = validate_vs_nemo.run_parity(
        audio_path=LIBRISPEECH_DUMMY_WAV,
        onnx_model_path=Path(os.environ["PARAKEET_TEST_MODEL_PATH"]),
        provider=Provider.cpu,
        precision=Precision.fp32,
    )

    assert report.exact_match, validate_vs_nemo.format_parity_failure(report)
