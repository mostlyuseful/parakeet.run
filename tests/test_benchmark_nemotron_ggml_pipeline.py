from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "benchmark_nemotron_ggml_pipeline.py"
SPEC = importlib.util.spec_from_file_location("benchmark_nemotron_ggml_pipeline", TOOL_PATH)
benchmark_nemotron_ggml_pipeline = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark_nemotron_ggml_pipeline
assert SPEC.loader is not None
SPEC.loader.exec_module(benchmark_nemotron_ggml_pipeline)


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


def test_auto_pipeline_lowering_applies_to_chunk_contract_fixture(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    fixture = _write_fixture(tmp_path / "fixture.json", audio_shape=(1, 128, 41))

    applied, eligible, profile, actual = benchmark_nemotron_ggml_pipeline._resolve_pipeline_lowering_mode(
        runtime_dir=runtime,
        fixture_manifest=fixture,
        requested_mode="auto",
    )

    assert applied is True
    assert eligible is True
    assert profile["audio_signal"] == [1, 128, 41]
    assert actual["audio_signal"] == [1, 128, 41]


def test_auto_pipeline_lowering_keeps_non_chunk_fixture_plain(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    fixture = _write_fixture(tmp_path / "fixture.json", audio_shape=(1, 128, 586))

    applied, eligible, profile, actual = benchmark_nemotron_ggml_pipeline._resolve_pipeline_lowering_mode(
        runtime_dir=runtime,
        fixture_manifest=fixture,
        requested_mode="auto",
    )

    assert applied is False
    assert eligible is False
    assert profile["audio_signal"] == [1, 128, 41]
    assert actual["audio_signal"] == [1, 128, 586]


def test_forced_pipeline_lowering_rejects_non_chunk_fixture(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    _write_runtime(runtime)
    fixture = _write_fixture(tmp_path / "fixture.json", audio_shape=(1, 128, 586))

    with pytest.raises(ValueError, match="do not match the Nemotron streaming chunk contract"):
        benchmark_nemotron_ggml_pipeline._resolve_pipeline_lowering_mode(
            runtime_dir=runtime,
            fixture_manifest=fixture,
            requested_mode="on",
        )


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_NEMOTRON_RUNTIME_DIR"),
    reason="set PARAKEET_TEST_NEMOTRON_RUNTIME_DIR to run real lowered-vs-plain ggml pipeline regression",
)
def test_real_pipeline_lowered_matches_plain_tokens(tmp_path: Path) -> None:
    runtime_dir = Path(os.environ["PARAKEET_TEST_NEMOTRON_RUNTIME_DIR"])
    report_path = tmp_path / "pipeline-report.json"

    rc = benchmark_nemotron_ggml_pipeline.main(
        [
            "--runtime-dir",
            str(runtime_dir),
            "--audio-path",
            str(Path(__file__).resolve().parent / "fixtures" / "librispeech_dummy_1272-128104-0000.wav"),
            "--chunk-index",
            "0",
            "--compare-plain-and-lowered",
            "--work-dir",
            str(tmp_path / "work"),
            "--output-json",
            str(report_path),
        ]
    )

    assert rc == 0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["full_graph_lowering_applied"] is True
    assert payload["plain_run"] is not None
    assert payload["lowered_run"] is not None
    assert payload["lowered_matches_plain_tokens"] is True
    assert payload["lowered_matches_plain_text"] is True
