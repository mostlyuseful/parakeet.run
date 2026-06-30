from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "run_nemotron_ggml_no_ort_encoder_tokens.py"
SPEC = importlib.util.spec_from_file_location("run_nemotron_ggml_no_ort_encoder_tokens", TOOL_PATH)
run_nemotron_ggml_no_ort_encoder_tokens = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_nemotron_ggml_no_ort_encoder_tokens
assert SPEC.loader is not None
SPEC.loader.exec_module(run_nemotron_ggml_no_ort_encoder_tokens)


def _write_runtime(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "streaming": {
            "chunk_size": [25, 32],
            "pre_encode_cache_size": [0, 9],
            "last_channel_cache_size": 56,
        }
    }
    (path / "nemotron-runtime-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _matching_chunk_contract_tensors() -> dict[str, np.ndarray]:
    return {
        "audio_signal": np.zeros((1, 128, 41), dtype=np.float32),
        "length": np.array([41], dtype=np.int64),
        "cache_last_channel": np.zeros((1, 24, 56, 1024), dtype=np.float32),
        "cache_last_time": np.zeros((1, 24, 1024, 8), dtype=np.float32),
        "cache_last_channel_len": np.zeros((1,), dtype=np.int64),
    }


def test_auto_full_graph_lowering_applies_to_chunk_contract_inputs(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)

    applied, eligible, profile, actual = run_nemotron_ggml_no_ort_encoder_tokens._resolve_full_graph_lowering_mode(
        runtime_dir=runtime,
        tensors=_matching_chunk_contract_tensors(),
        requested_mode="auto",
    )

    assert applied is True
    assert eligible is True
    assert profile["audio_signal"] == [1, 128, 41]
    assert actual["audio_signal"] == [1, 128, 41]


def test_auto_full_graph_lowering_keeps_whole_audio_inputs_plain(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    tensors = _matching_chunk_contract_tensors()
    tensors["audio_signal"] = np.zeros((1, 128, 586), dtype=np.float32)
    tensors["length"] = np.array([586], dtype=np.int64)

    applied, eligible, profile, actual = run_nemotron_ggml_no_ort_encoder_tokens._resolve_full_graph_lowering_mode(
        runtime_dir=runtime,
        tensors=tensors,
        requested_mode="auto",
    )

    assert applied is False
    assert eligible is False
    assert profile["audio_signal"] == [1, 128, 41]
    assert actual["audio_signal"] == [1, 128, 586]


def test_forced_full_graph_lowering_rejects_non_chunk_contract_inputs(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    tensors = _matching_chunk_contract_tensors()
    tensors["audio_signal"] = np.zeros((1, 128, 586), dtype=np.float32)
    tensors["length"] = np.array([586], dtype=np.int64)

    with pytest.raises(ValueError, match="do not match the Nemotron streaming chunk contract"):
        run_nemotron_ggml_no_ort_encoder_tokens._resolve_full_graph_lowering_mode(
            runtime_dir=runtime,
            tensors=tensors,
            requested_mode="on",
        )
