from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from onnxruntime.quantization import QuantType

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "quantize_nemotron_onnx.py"
SPEC = importlib.util.spec_from_file_location("quantize_nemotron_onnx", TOOL_PATH)
quantize_nemotron_onnx = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = quantize_nemotron_onnx
assert SPEC.loader is not None
SPEC.loader.exec_module(quantize_nemotron_onnx)


def _write_runtime(path: Path) -> None:
    (path / "encoder-step0").mkdir(parents=True)
    (path / "encoder-model.onnx").write_bytes(b"encoder")
    (path / "decoder_joint-model.onnx").write_bytes(b"decoder")
    (path / "encoder-step0" / "encoder-model.onnx").write_bytes(b"step0")
    (path / "tokenizer.model").write_text("keep me")


def test_quantize_runtime_copies_tree_and_quantizes_selected_parts(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    output = tmp_path / "quantized"
    source.mkdir()
    _write_runtime(source)
    calls: list[dict[str, object]] = []

    def fake_quantize_dynamic(**kwargs: object) -> None:
        calls.append(kwargs)
        model_output = kwargs["model_output"]
        assert isinstance(model_output, Path)
        model_output.write_bytes(b"quantized")

    monkeypatch.setattr(quantize_nemotron_onnx, "quantize_dynamic", fake_quantize_dynamic)

    report = quantize_nemotron_onnx.quantize_runtime(
        source_dir=source,
        output_dir=output,
        parts=("encoder", "decoder"),
        op_types=("MatMul", "Gemm"),
        weight_type=QuantType.QUInt8,
    )

    assert output.joinpath("tokenizer.model").read_text() == "keep me"
    assert output.joinpath("encoder-model.onnx").read_bytes() == b"quantized"
    assert output.joinpath("decoder_joint-model.onnx").read_bytes() == b"quantized"
    assert output.joinpath("encoder-step0", "encoder-model.onnx").read_bytes() == b"step0"
    assert [call["op_types_to_quantize"] for call in calls] == [["MatMul", "Gemm"], ["MatMul", "Gemm"]]
    assert all(call["weight_type"] is QuantType.QUInt8 for call in calls)
    assert report.parts == ("encoder", "decoder")
    assert report.weight_type == "QUInt8"
    assert len(report.files) == 2


def test_quantize_runtime_refuses_existing_output_without_overwrite(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    output = tmp_path / "quantized"
    source.mkdir()
    output.mkdir()
    _write_runtime(source)
    monkeypatch.setattr(quantize_nemotron_onnx, "quantize_dynamic", lambda **_: None)

    try:
        quantize_nemotron_onnx.quantize_runtime(
            source_dir=source,
            output_dir=output,
            parts=("encoder",),
        )
    except FileExistsError as exc:
        assert "output directory already exists" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("expected FileExistsError")


def test_parse_weight_type_accepts_quant_type_names() -> None:
    assert quantize_nemotron_onnx._parse_weight_type("QInt8") is QuantType.QInt8
    assert quantize_nemotron_onnx._parse_weight_type("quint8") is QuantType.QUInt8


def test_load_calibration_manifest_resolves_relative_audio_paths(tmp_path: Path) -> None:
    manifest_path = tmp_path / "calibration.json"
    manifest_path.write_text(
        json.dumps({"audio": ["audio/a.wav", str(tmp_path / "absolute.wav")], "max_chunks_per_audio": 3})
    )

    manifest = quantize_nemotron_onnx._load_calibration_manifest(manifest_path)

    assert manifest.audio_paths == (tmp_path / "audio" / "a.wav", tmp_path / "absolute.wav")
    assert manifest.max_chunks_per_audio == 3


def test_qdq_with_manifest_uses_audio_encoder_and_decoder_calibrators(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    output = tmp_path / "quantized"
    source.mkdir()
    _write_runtime(source)
    manifest_path = tmp_path / "calibration.json"
    manifest = quantize_nemotron_onnx.CalibrationManifest(audio_paths=(tmp_path / "a.wav",), max_chunks_per_audio=1)
    calibrators: list[str] = []

    class FakeAudioReader:
        def __init__(self, *_: object, **__: object) -> None:
            calibrators.append("audio")

    class FakeDecoderReader:
        def __init__(self, *_: object, **__: object) -> None:
            calibrators.append("decoder")

    def fake_quantize_static(**kwargs: object) -> None:
        model_output = kwargs["model_output"]
        assert isinstance(model_output, Path)
        model_output.write_bytes(b"qdq")

    monkeypatch.setattr(quantize_nemotron_onnx, "_load_calibration_manifest", lambda _: manifest)
    monkeypatch.setattr(quantize_nemotron_onnx, "_AudioEncoderCalibrationDataReader", FakeAudioReader)
    monkeypatch.setattr(quantize_nemotron_onnx, "_SyntheticDecoderCalibrationDataReader", FakeDecoderReader)
    monkeypatch.setattr(quantize_nemotron_onnx, "quantize_static", fake_quantize_static)

    report = quantize_nemotron_onnx.quantize_runtime(
        source_dir=source,
        output_dir=output,
        parts=("encoder", "encoder-step0", "decoder"),
        quant_format="qdq",
        calibration_manifest=manifest_path,
    )

    assert calibrators == ["audio", "audio", "decoder"]
    assert report.calibration_manifest == str(manifest_path)


def test_build_arg_parser_defaults_to_encoder_and_decoder(tmp_path: Path, monkeypatch, capsys) -> None:
    source = tmp_path / "source"
    output = tmp_path / "quantized"
    source.mkdir()
    _write_runtime(source)

    def fake_quantize_dynamic(**kwargs: object) -> None:
        model_output = kwargs["model_output"]
        assert isinstance(model_output, Path)
        model_output.write_bytes(b"quantized")

    monkeypatch.setattr(quantize_nemotron_onnx, "quantize_dynamic", fake_quantize_dynamic)

    assert quantize_nemotron_onnx.main(["--source-dir", str(source), "--output-dir", str(output)]) == 0

    captured = capsys.readouterr().out
    assert '"parts": [' in captured
    assert '"encoder"' in captured
    assert '"decoder"' in captured
