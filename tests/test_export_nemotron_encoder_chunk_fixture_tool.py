from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "export_nemotron_encoder_chunk_fixture.py"
SPEC = importlib.util.spec_from_file_location("export_nemotron_encoder_chunk_fixture", TOOL_PATH)
export_nemotron_encoder_chunk_fixture = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = export_nemotron_encoder_chunk_fixture
assert SPEC.loader is not None
SPEC.loader.exec_module(export_nemotron_encoder_chunk_fixture)


class _StubExporter:
    def __init__(self, runtime_dir: Path) -> None:
        self.runtime_dir = runtime_dir

    def export_chunk(self, *, audio_path: Path, chunk_index: int):
        if chunk_index < 0:
            raise ValueError("chunk_index must be non-negative")
        return export_nemotron_encoder_chunk_fixture.ChunkFixture(
            chunk_index=chunk_index,
            is_first_chunk=(chunk_index == 0),
            encoder_model_path=self.runtime_dir
            / ("encoder-step0/encoder-model.onnx" if chunk_index == 0 else "encoder-model.onnx"),
            feeds={
                "audio_signal": np.zeros((1, 128, 41), dtype=np.float32),
                "length": np.array([41], dtype=np.int64),
            },
            outputs={
                "outputs": np.zeros((1, 1024, 4), dtype=np.float32),
                "encoded_lengths": np.array([4], dtype=np.int64),
            },
            chunk_samples=5120,
            sample_rate=16000,
            feature_buffer_frames=41,
        )


def test_export_fixture_writes_npz_and_json(tmp_path: Path, monkeypatch) -> None:
    runtime_dir = tmp_path / "runtime"
    audio_path = tmp_path / "audio.wav"
    npz_path = tmp_path / "fixture.npz"
    json_path = tmp_path / "fixture.json"
    runtime_dir.mkdir()
    audio_path.write_bytes(b"fake")

    monkeypatch.setattr(export_nemotron_encoder_chunk_fixture, "NemotronEncoderChunkReferenceExporter", _StubExporter)

    report = export_nemotron_encoder_chunk_fixture.export_fixture(
        runtime_dir=runtime_dir,
        audio_path=audio_path,
        chunk_index=0,
        output_npz=npz_path,
        output_json=json_path,
    )

    payload = np.load(npz_path)
    metadata = json.loads(json_path.read_text())

    assert report.is_first_chunk is True
    assert payload["audio_signal"].shape == (1, 128, 41)
    assert payload["outputs"].shape == (1, 1024, 4)
    assert metadata["chunk_index"] == 0
    assert metadata["encoder_model_path"].endswith("encoder-step0/encoder-model.onnx")


def test_stub_exporter_rejects_negative_chunk_index(tmp_path: Path) -> None:
    exporter = _StubExporter(tmp_path)
    try:
        exporter.export_chunk(audio_path=tmp_path / "audio.wav", chunk_index=-1)
    except ValueError as exc:
        assert "chunk_index must be non-negative" in str(exc)
    else:
        raise AssertionError("expected ValueError")
