from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = REPO_ROOT / "tools" / "validate_nemotron_encoder_vs_nemo.py"
_spec = importlib.util.spec_from_file_location("validate_nemotron_encoder_vs_nemo", VALIDATOR_PATH)
assert _spec is not None and _spec.loader is not None
validate_nemotron_encoder_vs_nemo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = validate_nemotron_encoder_vs_nemo
_spec.loader.exec_module(validate_nemotron_encoder_vs_nemo)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SHORT_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_NEMOTRON_MODEL_PATH"),
    reason="set PARAKEET_TEST_NEMOTRON_MODEL_PATH to run Nemotron encoder parity",
)
def test_nemotron_exported_encoder_matches_direct_nemo_reference() -> None:
    if not validate_nemotron_encoder_vs_nemo.importlib.util.find_spec("nemo"):
        pytest.skip("install NVIDIA NeMo ASR with uv to run Nemotron encoder parity")
    if not validate_nemotron_encoder_vs_nemo.importlib.util.find_spec("onnxruntime"):
        pytest.skip("install onnxruntime to run Nemotron encoder parity")

    report = validate_nemotron_encoder_vs_nemo.run_encoder_parity(
        model_path=Path(os.environ["PARAKEET_TEST_NEMOTRON_MODEL_PATH"]),
        audio_path=SHORT_WAV,
    )

    assert report.step_count > 0
    assert report.max_output_abs_diff < 0.2, report
    assert report.max_cache_len_diff <= 2, report
