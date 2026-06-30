from __future__ import annotations

import os
from pathlib import Path

import pytest

from parakeet_run.config import Precision, Provider
from parakeet_run.nemo_baseline import (
    BASELINE_SCHEMA_VERSION,
    format_baseline_mismatch,
    load_baseline,
    validate_baseline_for_audio,
)
from parakeet_run.onnx_backend import transcribe_file

FIXTURES_DIR = Path(__file__).parent / "fixtures"
LIBRISPEECH_DUMMY_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"
LIBRISPEECH_DUMMY_BASELINE = FIXTURES_DIR / "nemo_baselines/librispeech_dummy_1272-128104-0000.json"


def test_committed_nemo_baseline_artifact_is_valid() -> None:
    baseline = load_baseline(LIBRISPEECH_DUMMY_BASELINE)

    assert baseline.schema_version == BASELINE_SCHEMA_VERSION
    assert baseline.nemo_model_id == "nvidia/parakeet-tdt-0.6b-v3"
    assert baseline.decoder == "tdt"
    assert baseline.head == "tdt"
    assert baseline.audio_id == "librispeech_dummy_1272-128104-0000"
    assert baseline.raw_transcript
    assert baseline.normalized_transcript
    validate_baseline_for_audio(baseline=baseline, audio_path=LIBRISPEECH_DUMMY_WAV)


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_MODEL_PATH"),
    reason="set PARAKEET_TEST_MODEL_PATH to compare local ONNX output against committed NeMo baseline",
)
def test_librispeech_dummy_matches_committed_nemo_baseline_exactly() -> None:
    baseline = load_baseline(LIBRISPEECH_DUMMY_BASELINE)
    validate_baseline_for_audio(baseline=baseline, audio_path=LIBRISPEECH_DUMMY_WAV)

    transcription = transcribe_file(
        input_path=str(LIBRISPEECH_DUMMY_WAV),
        model_path=Path(os.environ["PARAKEET_TEST_MODEL_PATH"]),
        precision=Precision.fp32,
        provider=Provider.cpu,
    )

    assert transcription.text == baseline.raw_transcript, format_baseline_mismatch(
        baseline=baseline,
        transcription=transcription,
        baseline_path=LIBRISPEECH_DUMMY_BASELINE,
    )
