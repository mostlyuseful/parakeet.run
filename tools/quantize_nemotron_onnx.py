#!/usr/bin/env python3
"""Create measurement-only quantized Nemotron ONNX runtime directories."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# ORT static quantization uses tempfile internally; default to repo-local .tmp/
# instead of /tmp (which is often RAM-backed tmpfs and can OOM on large models).
_TMP_DIR = REPO_ROOT / ".tmp" / "ort-tmp"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(_TMP_DIR))

# ruff: noqa: E402
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.calibrate import CalibrationDataReader

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir
from parakeet_run.nemotron_onnx_backend import (
    NemotronStreamingConfig,
    _load_pcm_wav,
    _read_runtime_audio_contract,
    _StandaloneNemoLogMelPreprocessor,
    _StreamingFeatureBuffer,
)

ModelPart = Literal["encoder", "decoder", "encoder-step0"]
QuantizeFormat = Literal["dynamic", "qdq"]

MODEL_FILES: dict[ModelPart, Path] = {
    "encoder": Path("encoder-model.onnx"),
    "decoder": Path("decoder_joint-model.onnx"),
    "encoder-step0": Path("encoder-step0/encoder-model.onnx"),
}


@dataclass(frozen=True)
class QuantizedFile:
    part: ModelPart
    source: str
    destination: str
    source_bytes: int
    destination_bytes: int


@dataclass(frozen=True)
class QuantizeReport:
    source_dir: str
    output_dir: str
    parts: tuple[ModelPart, ...]
    op_types: tuple[str, ...]
    weight_type: str
    quant_format: QuantizeFormat = "dynamic"
    per_channel: bool = False
    reduce_range: bool = False
    calibration_manifest: str | None = None
    files: tuple[QuantizedFile, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _parse_part(raw: str) -> ModelPart:
    if raw not in MODEL_FILES:
        choices = ", ".join(MODEL_FILES)
        raise argparse.ArgumentTypeError(f"unknown model part {raw!r}; choose one of: {choices}")
    return raw  # type: ignore[return-value]


def _parse_weight_type(raw: str) -> QuantType:
    for member in QuantType:
        if raw == member.name or raw.lower() == member.name.lower():
            return member
    choices = ", ".join(member.name for member in QuantType)
    raise argparse.ArgumentTypeError(f"unknown weight type {raw!r}; choose one of: {choices}")


def _shape_overrides(runtime_dir: Path | None) -> dict[str, tuple[int, ...]]:
    if runtime_dir is None:
        return {}
    manifest_path = runtime_dir / "nemotron-runtime-manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    streaming = manifest.get("streaming", {})
    chunk = streaming.get("chunk_size", [25, 32])
    pre_encode = streaming.get("pre_encode_cache_size", [0, 9])
    feature_buffer_frames = int(chunk[-1]) + int(pre_encode[-1])
    last_channel_cache_size = int(streaming.get("last_channel_cache_size", 56))
    pre_encode_tail = int(pre_encode[-1]) if pre_encode else 9
    cache_time_tail = max(pre_encode_tail - 1, 0)
    return {
        "audio_signal": (1, 128, feature_buffer_frames),
        "length": (1,),
        "cache_last_channel": (1, 24, last_channel_cache_size, 1024),
        "cache_last_time": (1, 24, 1024, cache_time_tail),
        "cache_last_channel_len": (1,),
    }


def _input_dtype(input_type: str) -> np.dtype:
    if input_type == "tensor(float)":
        return np.dtype(np.float32)
    if input_type == "tensor(int32)":
        return np.dtype(np.int32)
    return np.dtype(np.int64)


def _input_shape(inp: object, overrides: dict[str, tuple[int, ...]]) -> tuple[int, ...]:
    name = getattr(inp, "name")
    if name in overrides:
        return overrides[name]
    shape = getattr(inp, "shape")
    return tuple(1 if isinstance(dim, str) or dim in {"batch", "time", None} else int(dim) for dim in shape)


class _TrivialCalibrationDataReader(CalibrationDataReader):
    """Return a single zero-filled batch with proper Nemotron shapes."""

    def __init__(self, model_path: str | Path, *, runtime_dir: Path | None = None) -> None:
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._inputs = list(session.get_inputs())
        self._done = False
        self._overrides = _shape_overrides(runtime_dir)

    def get_next(self) -> dict[str, np.ndarray] | None:  # type: ignore[override]
        if self._done:
            return None
        self._done = True
        return {
            inp.name: np.zeros(_input_shape(inp, self._overrides), dtype=_input_dtype(inp.type)) for inp in self._inputs
        }


@dataclass(frozen=True)
class CalibrationManifest:
    audio_paths: tuple[Path, ...]
    max_chunks_per_audio: int | None = None


def _load_calibration_manifest(path: Path) -> CalibrationManifest:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_audio = payload.get("audio") or payload.get("audio_paths")
    if not isinstance(raw_audio, list) or not raw_audio:
        raise ValueError(f"calibration manifest must contain non-empty 'audio' list: {path}")
    base = path.parent
    audio_paths = tuple((base / item).resolve() if not Path(item).is_absolute() else Path(item) for item in raw_audio)
    max_chunks = payload.get("max_chunks_per_audio")
    if max_chunks is not None:
        max_chunks = int(max_chunks)
        if max_chunks < 1:
            raise ValueError("max_chunks_per_audio must be positive")
    return CalibrationManifest(audio_paths=audio_paths, max_chunks_per_audio=max_chunks)


class _AudioEncoderCalibrationDataReader(CalibrationDataReader):
    """Yield representative cache-aware encoder feeds from calibration audio."""

    def __init__(self, model_path: str | Path, *, runtime_dir: Path, manifest: CalibrationManifest) -> None:
        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._inputs = {inp.name: inp for inp in self._session.get_inputs()}
        runtime = validate_nemotron_runtime_dir(runtime_dir)
        self._streaming = NemotronStreamingConfig.from_manifest(runtime)
        self._sample_rate, self._window_stride = _read_runtime_audio_contract(runtime)
        self._manifest = manifest
        self._feeds = self._build_feeds()
        self._index = 0

    def _empty_cache(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        channel = np.zeros(
            (
                1,
                int(self._inputs["cache_last_channel"].shape[1]),
                self._streaming.last_channel_cache_size,
                int(self._inputs["cache_last_channel"].shape[3]),
            ),
            dtype=np.float32,
        )
        time = np.zeros(
            (
                1,
                int(self._inputs["cache_last_time"].shape[1]),
                int(self._inputs["cache_last_time"].shape[2]),
                max(self._streaming.pre_encode_cache_size[-1] - 1, 0),
            ),
            dtype=np.float32,
        )
        length = np.zeros((1,), dtype=np.int64)
        return channel, time, length

    def _build_feeds(self) -> list[dict[str, np.ndarray]]:
        feeds: list[dict[str, np.ndarray]] = []
        output_names = [
            "outputs",
            "encoded_lengths",
            "cache_last_channel_next",
            "cache_last_time_next",
            "cache_last_channel_next_len",
        ]
        for audio_path in self._manifest.audio_paths:
            feature_buffer = _StreamingFeatureBuffer(
                preprocessor=_StandaloneNemoLogMelPreprocessor(features_size=128, sample_rate=self._sample_rate),
                sample_rate=self._sample_rate,
                window_stride=self._window_stride,
                features_size=128,
                buffer_size_in_secs=(self._streaming.chunk_size[-1] + self._streaming.pre_encode_cache_size[-1])
                * self._window_stride,
                chunk_size_in_secs=self._streaming.chunk_size[-1] * self._window_stride,
            )
            chunk_samples = feature_buffer.chunk_size_samples
            feature_buffer_length = np.array([feature_buffer.feature_buffer_frames], dtype=np.int64)
            audio = _load_pcm_wav(audio_path, sample_rate=self._sample_rate)
            cache_channel, cache_time, cache_len = self._empty_cache()
            chunks_seen = 0
            for start in range(0, audio.size, chunk_samples):
                if (
                    self._manifest.max_chunks_per_audio is not None
                    and chunks_seen >= self._manifest.max_chunks_per_audio
                ):
                    break
                chunk = audio[start : start + chunk_samples]
                if chunk.size < chunk_samples:
                    chunk = np.pad(chunk, (0, chunk_samples - chunk.size))
                feature_buffer.update(chunk)
                feed = {
                    "audio_signal": feature_buffer.get_feature_buffer(),
                    "length": feature_buffer_length.copy(),
                    "cache_last_channel": cache_channel,
                    "cache_last_time": cache_time,
                    "cache_last_channel_len": cache_len,
                }
                feeds.append({key: value.copy() for key, value in feed.items()})
                _, _, cache_channel, cache_time, cache_len = self._session.run(output_names, feed)
                chunks_seen += 1
        if not feeds:
            raise ValueError("calibration manifest produced no encoder feeds")
        return feeds

    def get_next(self) -> dict[str, np.ndarray] | None:  # type: ignore[override]
        if self._index >= len(self._feeds):
            return None
        feed = self._feeds[self._index]
        self._index += 1
        return feed


class _SyntheticDecoderCalibrationDataReader(CalibrationDataReader):
    """Small decoder/joint calibrator with non-zero representative shapes."""

    def __init__(self, model_path: str | Path, *, samples: int = 8) -> None:
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._inputs = list(session.get_inputs())
        self._samples = samples
        self._index = 0
        self._rng = np.random.default_rng(0)

    def get_next(self) -> dict[str, np.ndarray] | None:  # type: ignore[override]
        if self._index >= self._samples:
            return None
        self._index += 1
        batch: dict[str, np.ndarray] = {}
        for inp in self._inputs:
            shape = _input_shape(inp, {})
            dtype = _input_dtype(inp.type)
            if np.issubdtype(dtype, np.floating):
                batch[inp.name] = self._rng.normal(0.0, 0.25, size=shape).astype(dtype)
            elif inp.name == "target_length":
                batch[inp.name] = np.ones(shape, dtype=dtype)
            else:
                batch[inp.name] = np.zeros(shape, dtype=dtype)
        return batch


def _copy_runtime_tree(source_dir: Path, output_dir: Path, *, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"output directory already exists: {output_dir}")
        shutil.rmtree(output_dir)
    shutil.copytree(source_dir, output_dir)


def _remove_external_data_for_model(model_path: Path) -> None:
    """Remove old external data files referenced by an ONNX model before re-quantizing."""
    try:
        import onnx

        model = onnx.load(str(model_path), load_external_data=False)
    except Exception:
        return
    for initializer in model.graph.initializer:
        for entry in initializer.external_data:
            if entry.key in ("filename", "location"):
                external_file = model_path.parent / entry.value
                if external_file.is_file() and external_file != model_path:
                    external_file.unlink(missing_ok=True)


def quantize_runtime(
    *,
    source_dir: Path,
    output_dir: Path,
    parts: tuple[ModelPart, ...],
    op_types: tuple[str, ...] = ("MatMul",),
    weight_type: QuantType = QuantType.QInt8,
    quant_format: QuantizeFormat = "dynamic",
    per_channel: bool = False,
    reduce_range: bool = False,
    overwrite: bool = False,
    calibration_manifest: Path | None = None,
) -> QuantizeReport:
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    if not source_dir.exists():
        raise FileNotFoundError(f"source runtime directory does not exist: {source_dir}")
    _copy_runtime_tree(source_dir, output_dir, overwrite=overwrite)
    manifest = _load_calibration_manifest(calibration_manifest) if calibration_manifest is not None else None

    quantized_files: list[QuantizedFile] = []
    for part in parts:
        relative_model_path = MODEL_FILES[part]
        source_model = source_dir / relative_model_path
        output_model = output_dir / relative_model_path
        if not source_model.exists():
            raise FileNotFoundError(f"missing {part} model: {source_model}")
        source_bytes = source_model.stat().st_size
        # Remove old external data files for this model part before quantizing
        # so the quantized output does not inherit fp32 weight tensors.
        _remove_external_data_for_model(output_model)
        if quant_format == "dynamic":
            quantize_dynamic(
                model_input=source_model,
                model_output=output_model,
                op_types_to_quantize=list(op_types),
                per_channel=per_channel,
                reduce_range=reduce_range,
                weight_type=weight_type,
                use_external_data_format=True,
            )
        else:
            if manifest is not None and part in {"encoder", "encoder-step0"}:
                calibrator = _AudioEncoderCalibrationDataReader(source_model, runtime_dir=source_dir, manifest=manifest)
            elif manifest is not None and part == "decoder":
                calibrator = _SyntheticDecoderCalibrationDataReader(source_model)
            else:
                calibrator = _TrivialCalibrationDataReader(source_model, runtime_dir=source_dir)
            quantize_static(
                model_input=source_model,
                model_output=output_model,
                calibration_data_reader=calibrator,
                quant_format=ort.quantization.QuantFormat.QDQ,
                op_types_to_quantize=list(op_types),
                per_channel=per_channel,
                reduce_range=reduce_range,
                weight_type=weight_type,
                use_external_data_format=True,
            )
        quantized_files.append(
            QuantizedFile(
                part=part,
                source=str(source_model),
                destination=str(output_model),
                source_bytes=source_bytes,
                destination_bytes=output_model.stat().st_size,
            )
        )
    return QuantizeReport(
        source_dir=str(source_dir),
        output_dir=str(output_dir),
        parts=parts,
        op_types=op_types,
        weight_type=weight_type.name,
        quant_format=quant_format,
        per_channel=per_channel,
        reduce_range=reduce_range,
        calibration_manifest=str(calibration_manifest) if calibration_manifest is not None else None,
        files=tuple(quantized_files),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="source Nemotron ONNX runtime directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="output quantized runtime directory")
    parser.add_argument(
        "--part",
        type=_parse_part,
        action="append",
        dest="parts",
        help="model part to quantize; may be repeated; default quantizes encoder and decoder",
    )
    parser.add_argument(
        "--op-type",
        action="append",
        dest="op_types",
        help="ONNX op type to quantize; may be repeated; default: MatMul",
    )
    parser.add_argument("--weight-type", type=_parse_weight_type, default=QuantType.QInt8)
    parser.add_argument(
        "--quant-format",
        choices=["dynamic", "qdq"],
        default="dynamic",
        help="quantization format: dynamic (default) or qdq (static weight-only QDQ)",
    )
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--calibration-manifest",
        type=Path,
        help="JSON manifest with public calibration audio paths for QDQ/static quantization",
    )
    parser.add_argument("--report-json", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    parts = tuple(args.parts or ("encoder", "decoder"))
    op_types = tuple(args.op_types or ("MatMul",))
    report = quantize_runtime(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        parts=parts,
        op_types=op_types,
        weight_type=args.weight_type,
        quant_format=args.quant_format,
        per_channel=args.per_channel,
        reduce_range=args.reduce_range,
        overwrite=args.overwrite,
        calibration_manifest=args.calibration_manifest,
    )

    rendered = json.dumps(report.to_dict(), indent=2)
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
