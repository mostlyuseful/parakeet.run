from __future__ import annotations

import os
from pathlib import Path

import pytest

from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import transcribe_file
from parakeet_run.text_metrics import character_error_rate, normalize_transcript, word_error_rate

FIXTURES_DIR = Path(__file__).parent / "fixtures"
LIBRISPEECH_DUMMY_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"
LIBRISPEECH_DUMMY_TXT = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.txt"
WER_THRESHOLD = 0.10
CER_THRESHOLD = 0.05


def test_normalize_transcript_ignores_case_and_punctuation() -> None:
    assert normalize_transcript("Mister Quilter, is THE apostle!") == "mister quilter is the apostle"


def test_wer_and_cer_threshold_helpers() -> None:
    reference = "mister quilter is the apostle"
    hypothesis = "mister quilter is apostle"

    assert word_error_rate(reference, hypothesis) == pytest.approx(0.2)
    assert 0 < character_error_rate(reference, hypothesis) < 0.2


def test_committed_public_fixture_and_canonical_transcript_exist() -> None:
    assert LIBRISPEECH_DUMMY_WAV.is_file()
    assert LIBRISPEECH_DUMMY_TXT.read_text(encoding="utf-8").strip()


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_MODEL_PATH"),
    reason="set PARAKEET_TEST_MODEL_PATH to run golden ASR regression against local ONNX model",
)
def test_librispeech_dummy_golden_regression() -> None:
    canonical = LIBRISPEECH_DUMMY_TXT.read_text(encoding="utf-8").strip()

    transcription = transcribe_file(
        input_path=str(LIBRISPEECH_DUMMY_WAV),
        model_path=Path(os.environ["PARAKEET_TEST_MODEL_PATH"]),
        precision=Precision(os.environ.get("PARAKEET_TEST_PRECISION", Precision.fp32.value)),
        provider=Provider.cpu,
    )

    wer = word_error_rate(canonical, transcription.text)
    cer = character_error_rate(canonical, transcription.text)

    assert wer <= WER_THRESHOLD, transcription.text
    assert cer <= CER_THRESHOLD, transcription.text
