from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parakeet_run.config import Precision, Provider
from parakeet_run.standalone_vulkan_backend import run_vulkan_encoder_outputs
from parakeet_run.vulkan_encoder_bridge import install_fixed_encoder_outputs, run_vulkan_encoder_bridge


class _FakeAsr:
    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def _encode(self, features: np.ndarray, features_lens: np.ndarray):
        self.calls.append((features, features_lens))
        return features + 1.0, features_lens + 1


def test_install_fixed_encoder_outputs_overrides_and_restores() -> None:
    asr = _FakeAsr()
    fixed_outputs = np.zeros((1, 2, 3), dtype=np.float32)
    fixed_lengths = np.array([2], dtype=np.int64)
    features = np.ones((1, 4, 5), dtype=np.float32)
    feature_lengths = np.array([4], dtype=np.int64)

    original_outputs, original_lengths = asr._encode(features, feature_lengths)
    assert np.array_equal(original_outputs, features + 1.0)
    assert np.array_equal(original_lengths, feature_lengths + 1)

    with install_fixed_encoder_outputs(asr, encoder_outputs=fixed_outputs, encoder_lengths=fixed_lengths):
        patched_outputs, patched_lengths = asr._encode(features, feature_lengths)
        assert np.array_equal(patched_outputs, fixed_outputs)
        assert np.array_equal(patched_lengths, fixed_lengths)

    restored_outputs, restored_lengths = asr._encode(features, feature_lengths)
    assert np.array_equal(restored_outputs, features + 1.0)
    assert np.array_equal(restored_lengths, feature_lengths + 1)


def test_run_vulkan_encoder_outputs_rejects_invalid_num_layers() -> None:
    with pytest.raises(ValueError, match=r"expected num_layers in \[1, 24\]"):
        run_vulkan_encoder_outputs(
            subsampled_features=np.zeros((1, 2, 3), dtype=np.float32),
            encoder_lengths=np.array([2], dtype=np.int64),
            num_layers=0,
        )


def test_run_vulkan_encoder_bridge_uses_standalone_outputs(monkeypatch) -> None:
    captured: dict[str, object] = {}
    bridge_outputs = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    bridge_lengths = np.array([3], dtype=np.int64)

    class _Bridge:
        subsampled_features = np.ones((1, 3, 4), dtype=np.float32)
        pos_enc = np.ones((1, 5, 4), dtype=np.float32)
        encoder_lengths = bridge_lengths

    monkeypatch.setattr(
        "parakeet_run.vulkan_encoder_bridge.extract_encoder_bridge_inputs",
        lambda **_: _Bridge(),
    )

    def fake_run_vulkan_encoder_outputs(**kwargs):
        captured["subsampled_features"] = kwargs["subsampled_features"]
        captured["encoder_lengths"] = kwargs["encoder_lengths"]
        captured["weight_dir"] = kwargs["weight_dir"]
        captured["mapping_path"] = kwargs["mapping_path"]
        return bridge_outputs, bridge_lengths

    monkeypatch.setattr(
        "parakeet_run.standalone_vulkan_backend.run_vulkan_encoder_outputs_exact_attention",
        fake_run_vulkan_encoder_outputs,
    )
    monkeypatch.setattr(
        "parakeet_run.vulkan_encoder_bridge.decode_with_encoder_outputs",
        lambda **kwargs: (
            captured.update(
                {
                    "decoded_outputs": kwargs["encoder_outputs"],
                    "decoded_lengths": kwargs["encoder_lengths"],
                }
            )
            or "decoded transcript"
        ),
    )

    result = run_vulkan_encoder_bridge(
        audio_path=Path("fixture.wav"),
        model_path=Path("model"),
        weight_dir=Path("weights"),
        mapping_path=Path("mapping.json"),
        precision=Precision.fp32,
        provider=Provider.cpu,
    )

    assert result.transcript == "decoded transcript"
    assert np.array_equal(result.encoder_outputs, bridge_outputs)
    assert np.array_equal(result.encoder_lengths, bridge_lengths)
    assert np.array_equal(captured["subsampled_features"], _Bridge.subsampled_features)
    assert np.array_equal(captured["encoder_lengths"], bridge_lengths)
    assert captured["weight_dir"] == Path("weights")
    assert captured["mapping_path"] == Path("mapping.json")
    assert np.array_equal(captured["decoded_outputs"], bridge_outputs)
    assert np.array_equal(captured["decoded_lengths"], bridge_lengths)
