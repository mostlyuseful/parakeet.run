from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "benchmark_nemotron_ggml_streaming_session.py"
SPEC = importlib.util.spec_from_file_location("benchmark_nemotron_ggml_streaming_session", TOOL_PATH)
benchmark_nemotron_ggml_streaming_session = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark_nemotron_ggml_streaming_session
assert SPEC.loader is not None
SPEC.loader.exec_module(benchmark_nemotron_ggml_streaming_session)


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


def _write_fixture(path: Path, *, audio_shape: tuple[int, ...]) -> Path:
    payload = {
        "chunk_index": 0,
        "is_first_chunk": True,
        "chunk_samples": 5120,
        "sample_rate": 16000,
        "tensors": [
            {"name": "audio_signal", "role": "input", "dtype": "float32", "shape": list(audio_shape), "path": "a.bin"},
            {"name": "length", "role": "input", "dtype": "int64", "shape": [1], "path": "l.bin"},
            {
                "name": "cache_last_channel",
                "role": "input",
                "dtype": "float32",
                "shape": [1, 24, 56, 1024],
                "path": "c0.bin",
            },
            {
                "name": "cache_last_time",
                "role": "input",
                "dtype": "float32",
                "shape": [1, 24, 1024, 8],
                "path": "c1.bin",
            },
            {"name": "cache_last_channel_len", "role": "input", "dtype": "int64", "shape": [1], "path": "c2.bin"},
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_auto_streaming_lowering_applies_when_all_fixtures_match_contract(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    fixtures = [
        _write_fixture(tmp_path / "fixture0.json", audio_shape=(1, 128, 41)),
        _write_fixture(tmp_path / "fixture1.json", audio_shape=(1, 128, 41)),
    ]

    applied, eligible, profile, actual = benchmark_nemotron_ggml_streaming_session._resolve_streaming_lowering_mode(
        runtime_dir=runtime,
        fixture_manifests=fixtures,
        requested_mode="auto",
    )

    assert applied is True
    assert eligible is True
    assert profile["audio_signal"] == [1, 128, 41]
    assert [shapes["audio_signal"] for shapes in actual] == [[1, 128, 41], [1, 128, 41]]


def test_auto_streaming_lowering_stays_plain_if_any_fixture_misses_contract(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    fixtures = [
        _write_fixture(tmp_path / "fixture0.json", audio_shape=(1, 128, 41)),
        _write_fixture(tmp_path / "fixture1.json", audio_shape=(1, 128, 586)),
    ]

    applied, eligible, _, _ = benchmark_nemotron_ggml_streaming_session._resolve_streaming_lowering_mode(
        runtime_dir=runtime,
        fixture_manifests=fixtures,
        requested_mode="auto",
    )

    assert applied is False
    assert eligible is False


def test_forced_streaming_lowering_rejects_non_contract_fixture(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    fixtures = [_write_fixture(tmp_path / "fixture0.json", audio_shape=(1, 128, 586))]

    with pytest.raises(ValueError, match="does not match the Nemotron streaming chunk contract"):
        benchmark_nemotron_ggml_streaming_session._resolve_streaming_lowering_mode(
            runtime_dir=runtime,
            fixture_manifests=fixtures,
            requested_mode="on",
        )
