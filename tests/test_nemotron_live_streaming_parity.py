from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = REPO_ROOT / "tools" / "validate_nemotron_live_vs_nemo.py"
_spec = importlib.util.spec_from_file_location("validate_nemotron_live_vs_nemo", VALIDATOR_PATH)
assert _spec is not None and _spec.loader is not None
validate_nemotron_live_vs_nemo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = validate_nemotron_live_vs_nemo
_spec.loader.exec_module(validate_nemotron_live_vs_nemo)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SHORT_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"
LONG_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0004.wav"


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_NEMOTRON_MODEL_PATH"),
    reason="set PARAKEET_TEST_NEMOTRON_MODEL_PATH to run Nemotron live streaming parity",
)
def test_nemotron_live_streaming_matches_direct_nemo_reference() -> None:
    if not validate_nemotron_live_vs_nemo.importlib.util.find_spec("nemo"):
        pytest.skip("install NVIDIA NeMo ASR with uv to run Nemotron live streaming parity")

    model_path = Path(os.environ["PARAKEET_TEST_NEMOTRON_MODEL_PATH"])
    reports = [
        validate_nemotron_live_vs_nemo.run_live_parity(model_path=model_path, audio_path=SHORT_WAV),
        validate_nemotron_live_vs_nemo.run_live_parity(model_path=model_path, audio_path=LONG_WAV),
    ]

    assert all(report.exact_match for report in reports), reports
    assert all(report.runtime_rtf <= 2.0 for report in reports), reports
