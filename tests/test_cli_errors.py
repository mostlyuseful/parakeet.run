from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from typer.testing import CliRunner

from parakeet_run.cli_batch import app as batch_app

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


def test_missing_model_path_reports_download_guidance() -> None:
    result = runner.invoke(batch_app, ["audio.wav"])

    assert result.exit_code != 0
    assert "A model path is required for the ONNX backend" in result.output
    assert "hf download" in result.output
    assert "istupakov/parakeet-tdt-0.6b-v3-onnx" in result.output
    assert "PARAKEET_MODEL_PATH" in result.output
    assert "Traceback" not in result.output


def test_invalid_model_path_reports_expected_files(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    model_dir = tmp_path / "model"
    write_synthetic_wav(fixture)
    model_dir.mkdir()

    result = runner.invoke(batch_app, [str(fixture), "--model-path", str(model_dir)])

    assert result.exit_code != 0
    assert "invalid model path" in result.output
    assert "encoder-model.onnx" in result.output
    assert "decoder_joint-model.onnx" in result.output
    assert "Traceback" not in result.output


def test_describe_model_invalid_path_reports_download_guidance(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing-model"

    result = runner.invoke(batch_app, ["--model-path", str(missing_path), "--describe-model"])

    assert result.exit_code != 0
    assert "model path does not exist" in result.output
    assert "hf download" in result.output
    assert "istupakov/parakeet-tdt-0.6b-v3-onnx" in result.output
    assert "Traceback" not in result.output


def test_mock_unsupported_audio_format_suggests_ffmpeg(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.mp3"
    fixture.write_bytes(b"not really audio")

    result = runner.invoke(batch_app, [str(fixture), "--backend", "mock"])

    assert result.exit_code != 0
    assert "unsupported or corrupt audio file" in result.output
    assert "ffmpeg" in result.output
    assert "output.wav" in result.output
    assert "Traceback" not in result.output


def test_mock_empty_audio_returns_structured_error(tmp_path: Path) -> None:
    fixture = tmp_path / "empty.wav"
    fixture.write_bytes(b"")

    result = runner.invoke(batch_app, [str(fixture), "--backend", "mock"])

    assert result.exit_code != 0
    assert "unsupported or corrupt audio file" in result.output
    assert "Traceback" not in result.output


def test_invalid_provider_choice_fails_clearly(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    write_synthetic_wav(fixture)

    result = runner.invoke(batch_app, [str(fixture), "--provider", "banana"])

    assert result.exit_code != 0
    assert "Invalid value" in result.output
    assert "auto" in result.output
    assert "cpu" in result.output
    assert "vulkan" in result.output


def test_invalid_precision_choice_fails_clearly(tmp_path: Path) -> None:
    fixture = tmp_path / "fixture.wav"
    write_synthetic_wav(fixture)

    result = runner.invoke(batch_app, [str(fixture), "--precision", "bf16"])

    assert result.exit_code != 0
    assert "Invalid value" in result.output
    assert "fp32" in result.output
    assert "int8" in result.output
