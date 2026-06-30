from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from parakeet_run.config import Precision, Provider
from parakeet_run.tensor_parity import (
    BoundaryCapture,
    capture_onnx_boundary_tensors,
    compare_tensors,
    format_tensor_comparison_failures,
    load_tensor_baseline,
    write_tensor_baseline,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
LIBRISPEECH_DUMMY_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"


def test_tensor_baseline_roundtrip_and_comparison(tmp_path: Path) -> None:
    capture = BoundaryCapture(
        metadata={
            "schema_version": 1,
            "source": {"kind": "unit-test"},
            "audio_id": "unit",
            "tensors": {},
        },
        tensors={
            "features": np.asarray([[1.0, 2.0]], dtype=np.float32),
            "token_ids": np.asarray([1, 2, 3], dtype=np.int64),
        },
    )
    metadata_path = tmp_path / "baseline.json"
    npz_path = tmp_path / "baseline.npz"

    write_tensor_baseline(metadata_path=metadata_path, npz_path=npz_path, capture=capture)
    loaded = load_tensor_baseline(metadata_path)
    comparisons = compare_tensors(expected=loaded.tensors, actual=capture.tensors)

    assert all(comparison.passed for comparison in comparisons)
    assert loaded.metadata["npz_path"] == "baseline.npz"
    np.testing.assert_array_equal(loaded.tensors["token_ids"], capture.tensors["token_ids"])


def test_tensor_comparison_failure_reports_diff_details() -> None:
    comparisons = compare_tensors(
        expected={"encoder_outputs": np.asarray([[1.0, 2.0]], dtype=np.float32)},
        actual={"encoder_outputs": np.asarray([[1.0, 2.5]], dtype=np.float32)},
        atol=1e-6,
        rtol=1e-6,
    )

    message = format_tensor_comparison_failures(comparisons)

    assert not comparisons[0].passed
    assert comparisons[0].max_abs_diff == pytest.approx(0.5)
    assert comparisons[0].mean_abs_diff == pytest.approx(0.25)
    assert comparisons[0].worst_index == (0, 1)
    assert "max abs diff: 0.5" in message
    assert "mean abs diff: 0.25" in message
    assert "worst index: (0, 1)" in message


def test_tensor_comparison_reports_shape_mismatch() -> None:
    comparisons = compare_tensors(
        expected={"features": np.zeros((1, 2), dtype=np.float32)},
        actual={"features": np.zeros((1, 3), dtype=np.float32)},
    )

    message = format_tensor_comparison_failures(comparisons)

    assert not comparisons[0].passed
    assert comparisons[0].reason == "shape mismatch"
    assert "expected shape: (1, 2)" in message
    assert "actual shape: (1, 3)" in message


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_MODEL_PATH"),
    reason="set PARAKEET_TEST_MODEL_PATH to run ONNX boundary tensor capture smoke test",
)
def test_librispeech_boundary_tensors_match_generated_baseline(tmp_path: Path) -> None:
    capture = capture_onnx_boundary_tensors(
        audio_path=LIBRISPEECH_DUMMY_WAV,
        model_path=Path(os.environ["PARAKEET_TEST_MODEL_PATH"]),
        precision=Precision.fp32,
        provider=Provider.cpu,
    )
    metadata_path = tmp_path / "librispeech.onnx-boundary.json"
    npz_path = tmp_path / "librispeech.onnx-boundary.npz"
    write_tensor_baseline(metadata_path=metadata_path, npz_path=npz_path, capture=capture)

    baseline = load_tensor_baseline(metadata_path)
    actual = capture_onnx_boundary_tensors(
        audio_path=LIBRISPEECH_DUMMY_WAV,
        model_path=Path(os.environ["PARAKEET_TEST_MODEL_PATH"]),
        precision=Precision.fp32,
        provider=Provider.cpu,
    )
    comparisons = compare_tensors(expected=baseline.tensors, actual=actual.tensors)

    assert all(comparison.passed for comparison in comparisons), format_tensor_comparison_failures(comparisons)
    assert "encoder ONNX outputs" in baseline.metadata["covered_boundaries"]
    assert "NeMo internal Conformer layer tensors" in baseline.metadata["unavailable_boundaries"]
