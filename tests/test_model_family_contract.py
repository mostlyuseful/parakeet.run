from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from parakeet_run.cli_batch import app as batch_app
from parakeet_run.cli_server import app as server_app

runner = CliRunner()


def _write_nemotron_runtime_dir(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "encoder-model.onnx").write_bytes(b"encoder")
    (root / "decoder_joint-model.onnx").write_bytes(b"decoder")
    (root / "tokenizer.model").write_bytes(b"tok")
    (root / "vocab.txt").write_text("vocab", encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps({"model_type": "nemo-conformer-rnnt", "features_size": 128, "subsampling_factor": 8}),
        encoding="utf-8",
    )
    (root / "model_config.yaml").write_text("sample_rate: 16000\n", encoding="utf-8")
    (root / "prompt_dictionary.json").write_text(json.dumps({"auto": 101, "en-US": 0}), encoding="utf-8")
    (root / "nemotron-runtime-manifest.json").write_text(
        json.dumps(
            {
                "checkpoint": "/tmp/sample.nemo",
                "cache_support": True,
                "exported_files": [
                    "encoder-model.onnx",
                    "decoder_joint-model.onnx",
                    "tokenizer.model",
                    "vocab.txt",
                    "config.json",
                    "model_config.yaml",
                    "prompt_dictionary.json",
                ],
                "prompt_dictionary_size": 2,
            }
        ),
        encoding="utf-8",
    )


def test_batch_describe_model_supports_explicit_nemotron_family(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "nemotron-runtime"
    _write_nemotron_runtime_dir(runtime_dir)

    result = runner.invoke(
        batch_app,
        ["--model-family", "nemotron-streaming", "--model-path", str(runtime_dir), "--describe-model"],
    )

    assert result.exit_code == 0
    assert "model_family: nemotron-streaming" in result.output
    assert "cache_support: true" in result.output
    assert "prompt_dictionary_size: 2" in result.output


def test_batch_rejects_nemotron_runtime_when_family_is_parakeet(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "nemotron-runtime"
    audio = tmp_path / "audio.wav"
    _write_nemotron_runtime_dir(runtime_dir)
    audio.write_bytes(b"RIFF")

    result = runner.invoke(batch_app, [str(audio), "--model-path", str(runtime_dir), "--model-family", "parakeet"])

    assert result.exit_code != 0
    assert "does not match selected family parakeet" in result.output


def test_server_accepts_explicit_nemotron_family_with_valid_runtime_dir(tmp_path: Path, monkeypatch) -> None:
    runtime_dir = tmp_path / "nemotron-runtime"
    _write_nemotron_runtime_dir(runtime_dir)
    called: dict[str, object] = {}

    def fake_run(app, host: str, port: int, log_level: str) -> None:
        called.update({"host": host, "port": port, "log_level": log_level})

    monkeypatch.setattr("parakeet_run.cli_server.uvicorn.run", fake_run)

    result = runner.invoke(
        server_app,
        ["--model-family", "nemotron-streaming", "--model-path", str(runtime_dir), "--provider", "cpu"],
    )

    assert result.exit_code == 0
    assert called == {"host": "127.0.0.1", "port": 8765, "log_level": "info"}
    assert "model_family=nemotron-streaming" in result.stderr
