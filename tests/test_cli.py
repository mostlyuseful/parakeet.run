from __future__ import annotations

import json
import math
import os
import struct
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

from parakeet_run.audio import load_wav_info
from parakeet_run.benchmark import BenchmarkComparison, BenchmarkReport, BenchmarkRun
from parakeet_run.cli_batch import app as batch_app
from parakeet_run.cli_server import app as server_app
from parakeet_run.config import (
    Backend,
    ModelFamily,
    NemotronRuntimeProbeResult,
    OutputFormat,
    Precision,
    Preset,
    Provider,
    Runtime,
    RuntimeProbe,
    build_batch_config,
    build_resolved_runtime_config,
)

runner = CliRunner()


def write_synthetic_wav(path: Path, *, sample_rate: int = 16_000, duration_seconds: float = 0.1) -> None:
    frame_count = int(sample_rate * duration_seconds)
    amplitude = 8_000
    frequency = 440.0

    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        for index in range(frame_count):
            sample = int(amplitude * math.sin(2 * math.pi * frequency * index / sample_rate))
            wav_file.writeframes(struct.pack("<h", sample))


def test_batch_help() -> None:
    result = runner.invoke(batch_app, ["--help"])

    assert result.exit_code == 0
    assert "Batch transcribe local audio files" in result.output
    assert "common live-friendly" in result.output
    assert "PARAKEET_MODEL_PATH" in result.output
    assert "--output-format" in result.output
    assert "--preset" in result.output


def test_server_help() -> None:
    result = runner.invoke(server_app, ["--help"])

    assert result.exit_code == 0
    assert "Prefer --preset for normal usage" in result.output
    assert "--preset" in result.output


def test_load_wav_info_for_synthetic_fixture(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    write_synthetic_wav(fixture)

    info = load_wav_info(fixture)

    assert info.sample_rate == 16_000
    assert info.channels == 1
    assert info.sample_width_bytes == 2
    assert info.duration_seconds == 0.1


def test_batch_mock_backend_transcribes_synthetic_fixture(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    write_synthetic_wav(fixture)

    result = runner.invoke(batch_app, [str(fixture), "--backend", "mock"])

    assert result.exit_code == 0
    assert "mock transcript for fixture.wav" in result.output
    assert "16000 Hz" in result.output


def test_batch_mock_stream_stdin_reads_generated_wav_stream(tmp_path: Path) -> None:
    fixture = tmp_path / "stream.wav"
    write_synthetic_wav(fixture)

    result = runner.invoke(batch_app, ["-", "--backend", "mock", "--stream"], input=fixture.read_bytes())

    assert result.exit_code == 0
    assert "mock transcript for <stdin> (0.10s, 16000 Hz, 1 ch)" in result.output
    assert "stream=true input=-" in result.output
    assert "stream_chunks=" in result.output
    assert "mode=chunked-stdin-simulation" in result.output


def test_batch_stream_rejects_multiple_inputs(tmp_path: Path) -> None:
    fixture_a = tmp_path / "a.wav"
    fixture_b = tmp_path / "b.wav"
    write_synthetic_wav(fixture_a)
    write_synthetic_wav(fixture_b)

    result = runner.invoke(batch_app, [str(fixture_a), str(fixture_b), "--backend", "mock", "--stream"])

    assert result.exit_code != 0
    assert "--stream accepts exactly one input path" in result.output


def test_batch_mock_backend_accepts_multiple_inputs_and_stdin_marker(tmp_path: Path) -> None:
    fixture_a = tmp_path / "a.wav"
    fixture_b = tmp_path / "b.wav"
    write_synthetic_wav(fixture_a)
    write_synthetic_wav(fixture_b)

    result = runner.invoke(batch_app, [str(fixture_a), "-", str(fixture_b), "--backend", "mock"])

    assert result.exit_code == 0
    assert "mock transcript for a.wav" in result.output
    assert "mock transcript for <stdin>" in result.output
    assert "mock transcript for b.wav" in result.output


def test_batch_mock_backend_text_output_for_multiple_files(tmp_path: Path) -> None:
    fixture_a = tmp_path / "a.wav"
    fixture_b = tmp_path / "b.wav"
    write_synthetic_wav(fixture_a)
    write_synthetic_wav(fixture_b)

    result = runner.invoke(batch_app, [str(fixture_a), str(fixture_b), "--backend", "mock", "--batch-size", "2"])

    assert result.exit_code == 0
    assert "mock transcript for a.wav" in result.output
    assert "mock transcript for b.wav" in result.output


def test_batch_output_format_env_override_to_json(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    write_synthetic_wav(fixture)

    result = runner.invoke(
        batch_app,
        [str(fixture), "--backend", "mock"],
        env={"PARAKEET_OUTPUT_FORMAT": "json"},
    )

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["results"] == [
        {
            "input": str(fixture),
            "text": "mock transcript for fixture.wav (0.10s, 16000 Hz, 1 ch)",
        }
    ]


def test_batch_json_out_dir_writes_one_file_per_input(tmp_path: Path) -> None:
    fixture_a = tmp_path / "a.wav"
    fixture_b = tmp_path / "b.wav"
    out_dir = tmp_path / "out"
    write_synthetic_wav(fixture_a)
    write_synthetic_wav(fixture_b)

    result = runner.invoke(
        batch_app,
        [
            str(fixture_a),
            str(fixture_b),
            "--backend",
            "mock",
            "--output-format",
            "json",
            "--out-dir",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0
    stdout_payload = json.loads(result.output)
    assert [item["input"] for item in stdout_payload["results"]] == [str(fixture_a), str(fixture_b)]
    assert json.loads((out_dir / "a.json").read_text(encoding="utf-8"))["text"].startswith("mock transcript for a.wav")
    assert json.loads((out_dir / "b.json").read_text(encoding="utf-8"))["text"].startswith("mock transcript for b.wav")


def test_batch_json_out_dir_deduplicates_matching_stems(tmp_path: Path) -> None:
    fixture_a = tmp_path / "one" / "same.wav"
    fixture_b = tmp_path / "two" / "same.wav"
    out_dir = tmp_path / "out"
    fixture_a.parent.mkdir()
    fixture_b.parent.mkdir()
    write_synthetic_wav(fixture_a)
    write_synthetic_wav(fixture_b)

    result = runner.invoke(
        batch_app,
        [str(fixture_a), str(fixture_b), "--backend", "mock", "--output-format", "json", "--out-dir", str(out_dir)],
    )

    assert result.exit_code == 0
    assert (out_dir / "same.json").is_file()
    assert (out_dir / "same-2.json").is_file()


def test_batch_onnx_benchmark_outputs_json_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = tmp_path / "fixture.wav"
    model_dir = tmp_path / "model"
    write_synthetic_wav(fixture)
    model_dir.mkdir()

    report = BenchmarkReport(
        backend="onnx",
        model_path=str(model_dir),
        precision="fp32",
        inputs=(str(fixture),),
        runs=(
            BenchmarkRun(
                input=str(fixture),
                provider="CPUExecutionProvider",
                requested_provider="cpu",
                precision="fp32",
                audio_duration_seconds=0.1,
                wall_clock_seconds=1.0,
                real_time_factor=10.0,
                transcript_chars=3,
                fallback_used=False,
                fallback_reason=None,
            ),
        ),
        comparison=BenchmarkComparison(
            cpu_wall_clock_seconds=1.0,
            vulkan_wall_clock_seconds=None,
            vulkan_available=False,
            vulkan_speedup_vs_cpu=None,
            vulkan_faster_than_cpu=None,
            performance_goal_met=None,
            note="Vulkan unavailable",
        ),
        environment={"python": "3.12", "platform": "test"},
    )
    monkeypatch.setattr("parakeet_run.cli_batch.run_onnx_benchmark", lambda **_: report)

    result = runner.invoke(
        batch_app,
        [str(fixture), "--model-path", str(model_dir), "--benchmark", "--output-format", "json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["backend"] == "onnx"
    assert payload["runs"][0]["requested_provider"] == "cpu"
    assert payload["comparison"]["note"] == "Vulkan unavailable"


def test_batch_mock_rejects_benchmark_mode(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    write_synthetic_wav(fixture)

    result = runner.invoke(batch_app, [str(fixture), "--backend", "mock", "--benchmark"])

    assert result.exit_code != 0
    assert "--benchmark is supported only with --backend onnx" in result.output


def test_batch_rejects_deferred_srt_output_format(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    write_synthetic_wav(fixture)

    result = runner.invoke(batch_app, [str(fixture), "--output-format", "srt"])

    assert result.exit_code != 0
    assert "Invalid value" in result.output


def test_real_backend_requires_model_path() -> None:
    result = runner.invoke(batch_app, ["audio.wav", "--backend", "onnx"])

    assert result.exit_code != 0
    assert "A model path is required for the ONNX backend" in result.output
    assert "PARAKEET_MODEL_PATH" in result.output


def test_runtime_cpu_maps_to_cpu_provider_in_batch_config() -> None:
    config = build_batch_config(
        input_paths=["a.wav"],
        backend=Backend.onnx,
        model_family=ModelFamily.parakeet,
        model_path=Path("model"),
        runtime=Runtime.cpu,
        provider=Provider.auto,
        precision=Precision.fp32,
        batch_size=1,
        output_format=OutputFormat.text,
        out_dir=None,
        benchmark=False,
    )

    assert config.preset is Preset.auto
    assert config.runtime is Runtime.cpu
    assert config.provider is Provider.cpu


def test_standalone_vulkan_fast_maps_to_cpu_provider_in_batch_config() -> None:
    config = build_batch_config(
        input_paths=["a.wav"],
        backend=Backend.onnx,
        model_family=ModelFamily.parakeet,
        model_path=Path("model"),
        runtime=Runtime.standalone_vulkan_fast,
        provider=Provider.auto,
        precision=Precision.fp32,
        batch_size=1,
        output_format=OutputFormat.text,
        out_dir=None,
        benchmark=False,
    )

    assert config.preset is Preset.auto
    assert config.provider is Provider.cpu


def test_runtime_conflict_rejects_incompatible_provider(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    model_dir = tmp_path / "model"
    write_synthetic_wav(fixture)
    model_dir.mkdir()

    result = runner.invoke(
        batch_app,
        [str(fixture), "--model-path", str(model_dir), "--runtime", "cpu", "--provider", "vulkan"],
    )

    assert result.exit_code != 0
    assert "--runtime cpu is incompatible with --provider vulkan" in result.output


def test_standalone_vulkan_runtime_requires_explicit_unsafe_opt_in(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    model_dir = tmp_path / "model"
    write_synthetic_wav(fixture)
    model_dir.mkdir()

    result = runner.invoke(
        batch_app,
        [str(fixture), "--model-path", str(model_dir), "--runtime", "standalone-vulkan-exact"],
    )

    assert result.exit_code != 0
    assert "--allow-unsafe-standalone-vulkan" in result.output


def test_standalone_vulkan_fast_runtime_routes_to_experimental_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parakeet_run.onnx_backend import OnnxTranscription

    fixture = tmp_path / "fixture.wav"
    model_dir = tmp_path / "model"
    write_synthetic_wav(fixture)
    model_dir.mkdir()

    def fake_transcribe(**kwargs) -> OnnxTranscription:
        return OnnxTranscription(
            input=kwargs["input_path"],
            text="standalone vulkan transcript",
            model_path=kwargs["model_path"],
            precision=kwargs["precision"],
            provider="StandaloneVulkanFastEncoderRuntime",
            requested_provider=kwargs["provider"],
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    monkeypatch.setattr("parakeet_run.cli_batch._load_standalone_vulkan_fast_transcriber", lambda: fake_transcribe)

    result = runner.invoke(
        batch_app,
        [
            str(fixture),
            "--model-path",
            str(model_dir),
            "--runtime",
            "standalone-vulkan-fast",
            "--allow-unsafe-standalone-vulkan",
        ],
    )

    assert result.exit_code == 0
    assert "standalone vulkan transcript" in result.output
    assert "experimental_runtime=standalone-vulkan-fast" in result.stderr


def test_standalone_vulkan_exact_runtime_routes_to_exact_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parakeet_run.onnx_backend import OnnxTranscription

    fixture = tmp_path / "fixture.wav"
    model_dir = tmp_path / "model"
    write_synthetic_wav(fixture)
    model_dir.mkdir()

    def fake_transcribe(**kwargs) -> OnnxTranscription:
        return OnnxTranscription(
            input=kwargs["input_path"],
            text="standalone vulkan exact transcript",
            model_path=kwargs["model_path"],
            precision=kwargs["precision"],
            provider="StandaloneVulkanExactEncoderRuntime",
            requested_provider=kwargs["provider"],
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    monkeypatch.setattr("parakeet_run.cli_batch._load_standalone_vulkan_exact_transcriber", lambda: fake_transcribe)

    result = runner.invoke(
        batch_app,
        [
            str(fixture),
            "--model-path",
            str(model_dir),
            "--runtime",
            "standalone-vulkan-exact",
            "--allow-unsafe-standalone-vulkan",
        ],
    )

    assert result.exit_code == 0
    assert "standalone vulkan exact transcript" in result.output
    assert "experimental_runtime=standalone-vulkan-exact" in result.stderr
    assert "transcript_parity_status=exact-on-canonical-fixtures" in result.stderr


def test_batch_nemotron_runtime_routes_through_model_family_transcriber(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parakeet_run.onnx_backend import OnnxTranscription

    fixture = tmp_path / "fixture.wav"
    runtime_dir = tmp_path / "nemotron-runtime"
    write_synthetic_wav(fixture)
    runtime_dir.mkdir()
    observed: list[ModelFamily] = []

    def fake_transcribe(**kwargs) -> OnnxTranscription:
        observed.append(kwargs["model_family"])
        return OnnxTranscription(
            input=kwargs["input_path"],
            text="nemotron transcript",
            model_path=kwargs["model_path"],
            precision=kwargs["precision"],
            provider="CPUExecutionProvider",
            requested_provider=kwargs["provider"],
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    monkeypatch.setattr("parakeet_run.cli_batch.validate_model_family_selection", lambda **kwargs: None)
    monkeypatch.setattr("parakeet_run.cli_batch.transcribe_file", fake_transcribe)

    result = runner.invoke(
        batch_app,
        [
            str(fixture),
            "--model-path",
            str(runtime_dir),
            "--model-family",
            "nemotron-streaming",
            "--runtime",
            "cpu",
        ],
    )

    assert result.exit_code == 0
    assert "nemotron transcript" in result.output
    assert "model_family=nemotron-streaming" in result.stderr
    assert observed == [ModelFamily.nemotron_streaming]


def test_onnx_backend_rejects_vulkan_until_supported(tmp_path: Path) -> None:
    from parakeet_run.providers import VULKAN_EXECUTION_PROVIDER, available_onnxruntime_providers

    if VULKAN_EXECUTION_PROVIDER in available_onnxruntime_providers():
        pytest.skip("custom ONNX Runtime build exposes VulkanExecutionProvider")

    fixture = tmp_path / "fixture.wav"
    model_dir = tmp_path / "model"
    write_synthetic_wav(fixture)
    model_dir.mkdir()

    result = runner.invoke(
        batch_app,
        [str(fixture), "--backend", "onnx", "--model-path", str(model_dir), "--provider", "vulkan"],
    )

    assert result.exit_code != 0
    assert "VulkanExecutionProvider is not available" in result.output


def test_describe_model_loads_onnx_cpu_session_without_audio_inputs() -> None:
    import onnxruntime.datasets as datasets

    model_path = Path(datasets.__file__).parent / "sigmoid.onnx"
    if not model_path.exists():
        pytest.skip("ONNX Runtime sample model is unavailable")

    result = runner.invoke(
        batch_app,
        ["--backend", "onnx", "--model-path", str(model_path), "--describe-model"],
    )

    assert result.exit_code == 0
    assert f"model: {model_path}" in result.output
    assert "providers: CPUExecutionProvider" in result.output
    assert "inputs:" in result.output
    assert "outputs:" in result.output


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_MODEL_PATH") or not os.environ.get("PARAKEET_TEST_AUDIO_PATH"),
    reason="set PARAKEET_TEST_MODEL_PATH and PARAKEET_TEST_AUDIO_PATH to run real ONNX CLI smoke test",
)
def test_onnx_backend_transcribes_public_fixture() -> None:
    result = runner.invoke(
        batch_app,
        [
            os.environ["PARAKEET_TEST_AUDIO_PATH"],
            "--model-path",
            os.environ["PARAKEET_TEST_MODEL_PATH"],
            "--provider",
            "cpu",
        ],
    )

    assert result.exit_code == 0
    assert result.output.strip()


def test_build_batch_config_validates_values() -> None:
    config = build_batch_config(
        input_paths=["a.wav", "-"],
        backend=Backend.mock,
        model_family=ModelFamily.parakeet,
        model_path=None,
        runtime=Runtime.auto,
        provider=Provider.cpu,
        precision=Precision.int8,
        batch_size=2,
        output_format=OutputFormat.json,
        out_dir=Path("out"),
        benchmark=False,
    )

    assert config.input_paths == ("a.wav", "-")
    assert config.uses_stdin is True
    assert config.preset is Preset.auto
    assert config.runtime is Runtime.auto
    assert config.provider is Provider.cpu
    assert config.precision is Precision.int8
    assert config.output_format is OutputFormat.json
    assert config.out_dir == Path("out")
    assert config.benchmark is False
    assert config.stream is False


def test_build_batch_config_rejects_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="batch size must be at least 1"):
        build_batch_config(
            input_paths=["a.wav"],
            backend=Backend.mock,
            model_family=ModelFamily.parakeet,
            model_path=None,
            runtime=Runtime.auto,
            provider=Provider.auto,
            precision=Precision.fp32,
            batch_size=0,
            output_format=OutputFormat.text,
            out_dir=None,
            benchmark=False,
        )


def test_live_safe_preset_maps_to_cpu_runtime_and_provider() -> None:
    config = build_batch_config(
        input_paths=["a.wav"],
        backend=Backend.mock,
        model_family=ModelFamily.parakeet,
        model_path=None,
        preset=Preset.live_safe,
    )

    assert config.preset is Preset.live_safe
    assert config.runtime is Runtime.cpu
    assert config.provider is Provider.cpu


def test_explicit_parakeet_ort_vulkan_preset_pins_family_runtime_and_provider() -> None:
    config = build_batch_config(
        input_paths=["a.wav"],
        backend=Backend.mock,
        model_family=ModelFamily.nemotron_streaming,
        model_path=None,
        preset=Preset.parakeet_ort_vulkan,
    )

    assert config.preset is Preset.parakeet_ort_vulkan
    assert config.model_family is ModelFamily.parakeet
    assert config.runtime is Runtime.ort_vulkan
    assert config.provider is Provider.vulkan


def test_explicit_nemotron_no_ort_cpu_preset_pins_family_runtime_and_provider() -> None:
    config = build_batch_config(
        input_paths=["a.wav"],
        backend=Backend.mock,
        model_family=ModelFamily.parakeet,
        model_path=None,
        preset=Preset.nemotron_no_ort_cpu,
    )

    assert config.preset is Preset.nemotron_no_ort_cpu
    assert config.model_family is ModelFamily.nemotron_streaming
    assert config.runtime is Runtime.nemotron_no_ort
    assert config.provider is Provider.cpu


def test_live_best_preset_maps_nemotron_to_no_ort_cpu() -> None:
    config = build_batch_config(
        input_paths=["a.wav"],
        backend=Backend.mock,
        model_family=ModelFamily.nemotron_streaming,
        model_path=None,
        preset=Preset.live_best,
    )

    assert config.preset is Preset.live_best
    assert config.runtime is Runtime.nemotron_no_ort
    assert config.provider is Provider.cpu
    assert config.runtime_config.nemotron_torch_num_threads == 1
    assert config.runtime_config.nemotron_torch_num_interop_threads == 1
    assert config.runtime_config.nemotron_ort_intra_op_threads == 4
    assert config.runtime_config.nemotron_ort_inter_op_threads == 1
    assert config.runtime_config.nemotron_ort_execution_mode == "sequential"
    assert config.runtime_config.nemotron_ort_graph_optimization == "all"
    assert config.runtime_config.nemotron_no_ort_vulkan_enabled is False
    assert "probe skipped" in (config.runtime_config.selection_reason or "")


def test_preset_conflict_rejects_incompatible_runtime() -> None:
    with pytest.raises(ValueError, match="--preset live-safe conflicts with --runtime ort-vulkan"):
        build_batch_config(
            input_paths=["a.wav"],
            backend=Backend.mock,
            model_family=ModelFamily.parakeet,
            model_path=None,
            preset=Preset.live_safe,
            runtime=Runtime.ort_vulkan,
        )


def test_batch_cli_logs_preset_and_resolved_runtime(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    write_synthetic_wav(fixture)

    result = runner.invoke(batch_app, [str(fixture), "--backend", "mock", "--preset", "live-safe"])

    assert result.exit_code == 0
    assert "starting parakeet-batch preset=live-safe" in result.stderr
    assert "runtime=cpu provider=cpu" in result.stderr


def _probe_result(*, no_ort_cpu_available: bool, no_ort_vulkan_available: bool) -> NemotronRuntimeProbeResult:
    base_available = RuntimeProbe(key="runtime_dir_compatible", status="available", detail="ok")
    artifact = RuntimeProbe(key="no_ort_artifact_dir", status="available", detail="ok")
    extension = RuntimeProbe(key="no_ort_extension_build_dir", status="available", detail="ok")
    decoder = RuntimeProbe(key="no_ort_decoder_joint_artifact_dir", status="available", detail="ok")
    if not no_ort_cpu_available:
        artifact = RuntimeProbe(key="no_ort_artifact_dir", status="unavailable", detail="missing artifact")
    vulkan_lib = RuntimeProbe(
        key="vulkan_q4_lib",
        status=("available" if no_ort_vulkan_available else "unavailable"),
        detail=("ok" if no_ort_vulkan_available else "missing lib"),
    )
    vulkan_runtime = RuntimeProbe(
        key="vulkan_runtime",
        status=("available" if no_ort_vulkan_available else "unsupported"),
        detail=("ok" if no_ort_vulkan_available else "skipped"),
    )
    return NemotronRuntimeProbeResult(
        runtime_dir_compatible=base_available,
        no_ort_artifact_dir=artifact,
        no_ort_extension_build_dir=extension,
        no_ort_decoder_joint_artifact_dir=decoder,
        vulkan_q4_lib=vulkan_lib,
        vulkan_runtime=vulkan_runtime,
    )


def test_build_resolved_runtime_config_prefers_env_over_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARAKEET_NEMOTRON_TORCH_NUM_THREADS", "3")
    monkeypatch.setenv("PARAKEET_NEMOTRON_VULKAN", "0")

    runtime_config = build_resolved_runtime_config(
        preset=Preset.live_best,
        model_family=ModelFamily.nemotron_streaming,
        runtime=Runtime.auto,
        provider=Provider.auto,
    )

    assert runtime_config.nemotron_torch_num_threads == 3
    assert runtime_config.source_for("PARAKEET_NEMOTRON_TORCH_NUM_THREADS") == "override"
    assert runtime_config.nemotron_no_ort_vulkan_enabled is False
    assert runtime_config.source_for("PARAKEET_NEMOTRON_VULKAN") == "override"


def test_auto_preset_uses_probe_to_select_no_ort_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "parakeet_run.config.probe_nemotron_runtime_support",
        lambda **kwargs: _probe_result(no_ort_cpu_available=True, no_ort_vulkan_available=False),
    )

    runtime_config = build_resolved_runtime_config(
        preset=Preset.auto,
        model_family=ModelFamily.nemotron_streaming,
        runtime=Runtime.auto,
        provider=Provider.auto,
        model_path=Path("model"),
    )

    assert runtime_config.runtime is Runtime.nemotron_no_ort
    assert runtime_config.provider is Provider.cpu
    assert runtime_config.selection_reason == "auto selected no-ORT CPU live path"
    assert runtime_config.nemotron_no_ort_vulkan_enabled is False


def test_live_best_preset_degrades_to_no_ort_cpu_when_vulkan_probe_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "parakeet_run.config.probe_nemotron_runtime_support",
        lambda **kwargs: _probe_result(no_ort_cpu_available=True, no_ort_vulkan_available=False),
    )

    runtime_config = build_resolved_runtime_config(
        preset=Preset.live_best,
        model_family=ModelFamily.nemotron_streaming,
        runtime=Runtime.auto,
        provider=Provider.auto,
        model_path=Path("model"),
    )

    assert runtime_config.runtime is Runtime.nemotron_no_ort
    assert runtime_config.provider is Provider.cpu
    assert "degraded fallback" in (runtime_config.selection_reason or "")
    assert runtime_config.nemotron_no_ort_vulkan_enabled is False


def test_explicit_nemotron_no_ort_vulkan_preset_does_not_fallback_family(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "parakeet_run.config.probe_nemotron_runtime_support",
        lambda **kwargs: _probe_result(no_ort_cpu_available=True, no_ort_vulkan_available=False),
    )

    runtime_config = build_resolved_runtime_config(
        preset=Preset.nemotron_no_ort_vulkan,
        model_family=ModelFamily.parakeet,
        runtime=Runtime.auto,
        provider=Provider.auto,
        model_path=Path("model"),
    )

    assert runtime_config.model_family is ModelFamily.nemotron_streaming
    assert runtime_config.runtime is Runtime.nemotron_no_ort
    assert runtime_config.provider is Provider.cpu
    assert runtime_config.nemotron_no_ort_vulkan_enabled is True
    assert "requested no-ORT Vulkan+CPU but local probe reported unavailable" in (runtime_config.selection_reason or "")


def test_explicit_ort_vulkan_preset_reports_provider_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "parakeet_run.config.probe_ort_vulkan_support",
        lambda: RuntimeProbe(
            key="ort_vulkan_provider",
            status="unavailable",
            detail="VulkanExecutionProvider not available",
        ),
    )

    runtime_config = build_resolved_runtime_config(
        preset=Preset.parakeet_ort_vulkan,
        model_family=ModelFamily.parakeet,
        runtime=Runtime.auto,
        provider=Provider.auto,
    )

    assert runtime_config.model_family is ModelFamily.parakeet
    assert runtime_config.runtime is Runtime.ort_vulkan
    assert runtime_config.provider is Provider.vulkan
    assert "requested ORT Vulkan but provider probe reported unavailable" in (runtime_config.selection_reason or "")


def test_batch_cli_passes_runtime_config_to_transcriber(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from parakeet_run.onnx_backend import OnnxTranscription

    fixture = tmp_path / "fixture.wav"
    runtime_dir = tmp_path / "nemotron-runtime"
    write_synthetic_wav(fixture)
    runtime_dir.mkdir()
    captured: dict[str, object] = {}

    def fake_transcribe(**kwargs) -> OnnxTranscription:
        captured.update(kwargs)
        return OnnxTranscription(
            input=kwargs["input_path"],
            text="nemotron preset transcript",
            model_path=kwargs["model_path"],
            precision=kwargs["precision"],
            provider="CPUExecutionProvider",
            requested_provider=kwargs["provider"],
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    monkeypatch.setattr(
        "parakeet_run.config.probe_nemotron_runtime_support",
        lambda **kwargs: _probe_result(no_ort_cpu_available=True, no_ort_vulkan_available=True),
    )
    monkeypatch.setattr("parakeet_run.cli_batch.validate_model_family_selection", lambda **kwargs: None)
    monkeypatch.setattr("parakeet_run.cli_batch.transcribe_file", fake_transcribe)

    result = runner.invoke(
        batch_app,
        [
            str(fixture),
            "--model-path",
            str(runtime_dir),
            "--model-family",
            "nemotron-streaming",
            "--preset",
            "live-best",
        ],
    )

    assert result.exit_code == 0
    runtime_config = captured["runtime_config"]
    assert captured["runtime"] is Runtime.nemotron_no_ort
    assert runtime_config.nemotron_no_ort_vulkan_enabled is True
    assert runtime_config.nemotron_no_ort_vulkan_ffn_mode == "both"


def test_batch_cli_explicit_nemotron_preset_overrides_model_family(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parakeet_run.onnx_backend import OnnxTranscription

    fixture = tmp_path / "fixture.wav"
    runtime_dir = tmp_path / "nemotron-runtime"
    write_synthetic_wav(fixture)
    runtime_dir.mkdir()
    captured: dict[str, object] = {}

    def fake_transcribe(**kwargs) -> OnnxTranscription:
        captured.update(kwargs)
        return OnnxTranscription(
            input=kwargs["input_path"],
            text="explicit preset transcript",
            model_path=kwargs["model_path"],
            precision=kwargs["precision"],
            provider="CPUExecutionProvider",
            requested_provider=kwargs["provider"],
            available_providers=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    monkeypatch.setattr(
        "parakeet_run.config.probe_nemotron_runtime_support",
        lambda **kwargs: _probe_result(no_ort_cpu_available=True, no_ort_vulkan_available=False),
    )
    monkeypatch.setattr("parakeet_run.cli_batch.validate_model_family_selection", lambda **kwargs: None)
    monkeypatch.setattr("parakeet_run.cli_batch.transcribe_file", fake_transcribe)

    result = runner.invoke(
        batch_app,
        [
            str(fixture),
            "--model-path",
            str(runtime_dir),
            "--preset",
            "nemotron-no-ort-cpu",
        ],
    )

    assert result.exit_code == 0
    assert captured["model_family"] is ModelFamily.nemotron_streaming
    assert captured["runtime"] is Runtime.nemotron_no_ort
