from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from parakeet_run.config import ModelFamily

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "benchmark_approximations.py"
SPEC = importlib.util.spec_from_file_location("benchmark_approximations", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
benchmark_approximations = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark_approximations
SPEC.loader.exec_module(benchmark_approximations)

FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


def test_load_manifest_resolves_relative_audio_paths() -> None:
    manifest = FIXTURES_DIR / "librispeech_dummy_eval_manifest.jsonl"

    entries = benchmark_approximations.load_manifest(manifest)

    assert len(entries) == 2
    assert entries[0].audio_path == (FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav").resolve()
    assert entries[1].utterance_id == "librispeech_dummy_1272-128104-0004"


def test_load_manifest_honors_max_utterances() -> None:
    manifest = FIXTURES_DIR / "librispeech_dummy_eval_manifest.jsonl"

    entries = benchmark_approximations.load_manifest(manifest, max_utterances=1)

    assert len(entries) == 1
    assert entries[0].utterance_id == "librispeech_dummy_1272-128104-0000"


def test_project_rtf_scales_linearly() -> None:
    projected = benchmark_approximations.project_rtf(baseline_rtf=0.08, scale_factor=3.5)

    assert projected == 0.28


def test_known_scale_factors_cover_named_targets() -> None:
    factors = benchmark_approximations.SBC_SINGLE_CORE_SCALE_FACTORS

    assert set(factors) == {"rpi4_cortex_a72", "intel_j4125", "intel_n5095"}
    assert factors["rpi4_cortex_a72"] > factors["intel_j4125"] > 1.0


def test_registry_marks_only_first_slice_as_implemented() -> None:
    registry = benchmark_approximations.TECHNIQUES

    assert registry["baseline-fp32"].implemented is True
    assert registry["parakeet-int8-proxy"].implemented is True
    assert registry["low-rank-matmul"].implemented is False
    assert registry["softmax-approx"].implemented is False


def test_probe_audio_duration_seconds_falls_back_to_ffprobe_for_non_wav(tmp_path: Path, monkeypatch) -> None:
    flac_path = tmp_path / "sample.flac"
    flac_path.write_bytes(b"fake flac bytes")

    def fake_load_wav_info(path: Path):
        raise benchmark_approximations.AudioInputError("not a wav")

    def fake_check_output(command: list[str], text: bool) -> str:
        assert command[0] == "ffprobe"
        assert command[-1] == str(flac_path)
        assert text is True
        return "1.250\n"

    monkeypatch.setattr(benchmark_approximations, "load_wav_info", fake_load_wav_info)
    monkeypatch.setattr(subprocess, "check_output", fake_check_output)

    assert benchmark_approximations.probe_audio_duration_seconds(flac_path) == 1.25


def test_evaluate_technique_reuses_one_loaded_runtime(tmp_path: Path, monkeypatch) -> None:
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"RIFFfake")
    entries = [
        benchmark_approximations.CorpusEntry(
            audio_path=audio_path,
            transcript="hello world",
            utterance_id="utt-1",
        ),
        benchmark_approximations.CorpusEntry(
            audio_path=audio_path,
            transcript="hello world",
            utterance_id="utt-2",
        ),
    ]
    load_calls = []
    runtime = object()

    class _FakeWavInfo:
        duration_seconds = 1.0

    def fake_load_runtime(*, model_path, precision, provider, model_family):
        load_calls.append((model_path, precision, provider, model_family))
        return type("LoadResult", (), {"runtime": runtime})()

    def fake_transcribe_with_runtime(*, input_path: str, runtime):
        assert runtime is not None
        return type(
            "Tx",
            (),
            {"provider": "CPUExecutionProvider", "text": "hello world"},
        )()

    monkeypatch.setattr(benchmark_approximations, "load_onnx_model_runtime", fake_load_runtime)
    monkeypatch.setattr(benchmark_approximations, "transcribe_with_runtime", fake_transcribe_with_runtime)
    monkeypatch.setattr(benchmark_approximations, "probe_audio_duration_seconds", lambda path: 1.0)
    monkeypatch.setattr(
        benchmark_approximations,
        "collect_environment_metadata",
        lambda: {"power_source": "test"},
    )

    report = benchmark_approximations.evaluate_technique(
        manifest_entries=entries,
        model_path=tmp_path,
        model_family=ModelFamily.parakeet,
        provider=benchmark_approximations.Provider.cpu,
        technique=benchmark_approximations.TECHNIQUES["baseline-fp32"],
    )

    assert len(load_calls) == 1
    assert report.corpus_word_error_rate == 0.0
    assert len(report.utterances) == 2


def test_materialize_input_for_family_converts_non_wav_input(tmp_path: Path, monkeypatch) -> None:
    flac_path = tmp_path / "sample.flac"
    flac_path.write_bytes(b"fake flac bytes")
    observed: dict[str, object] = {}

    def fake_check_call(command: list[str], stdout=None, stderr=None) -> int:
        observed["command"] = command
        Path(command[-1]).write_bytes(b"RIFFfake")
        return 0

    monkeypatch.setattr(subprocess, "check_call", fake_check_call)

    with benchmark_approximations.materialize_input_for_family(
        input_path=flac_path,
        model_family=ModelFamily.nemotron_streaming,
    ) as materialized:
        assert materialized.suffix == ".wav"
        assert materialized.exists()
        assert observed["command"][0] == "ffmpeg"
        assert observed["command"][-1] == str(materialized)

    assert not materialized.exists()


def test_manifest_lines_are_valid_json() -> None:
    manifest = FIXTURES_DIR / "librispeech_dummy_eval_manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert all("audio_path" in row and "transcript" in row for row in rows)
