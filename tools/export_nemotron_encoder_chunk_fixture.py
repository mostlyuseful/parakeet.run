#!/usr/bin/env python3
"""Export a deterministic Nemotron cache-aware encoder chunk fixture and ONNX CPU reference outputs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# ruff: noqa: E402
import numpy as np
import onnxruntime as ort

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir
from parakeet_run.nemotron_onnx_backend import (
    NemotronStreamingConfig,
    _load_pcm_wav,
    _read_runtime_audio_contract,
    _StandaloneNemoLogMelPreprocessor,
    _StreamingFeatureBuffer,
)


@dataclass(frozen=True)
class FixtureReport:
    runtime_dir: str
    audio_path: str
    chunk_index: int
    is_first_chunk: bool
    encoder_model_path: str
    fixture_npz: str
    fixture_json: str
    chunk_samples: int
    sample_rate: int
    feature_buffer_frames: int
    input_shapes: dict[str, tuple[int, ...]]
    output_shapes: dict[str, tuple[int, ...]]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ChunkFixture:
    chunk_index: int
    is_first_chunk: bool
    encoder_model_path: Path
    feeds: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]
    chunk_samples: int
    sample_rate: int
    feature_buffer_frames: int


TensorRole = Literal["input", "output"]


@dataclass(frozen=True)
class FixtureTensorManifest:
    name: str
    role: TensorRole
    dtype: str
    shape: tuple[int, ...]
    path: str


class NemotronEncoderChunkReferenceExporter:
    def __init__(self, runtime_dir: Path) -> None:
        self._runtime = validate_nemotron_runtime_dir(runtime_dir)
        self._streaming = NemotronStreamingConfig.from_manifest(self._runtime)
        self._sample_rate, self._window_stride = _read_runtime_audio_contract(self._runtime)
        self._feature_buffer = _StreamingFeatureBuffer(
            preprocessor=_StandaloneNemoLogMelPreprocessor(features_size=128, sample_rate=self._sample_rate),
            sample_rate=self._sample_rate,
            window_stride=self._window_stride,
            features_size=128,
            buffer_size_in_secs=(self._streaming.chunk_size[-1] + self._streaming.pre_encode_cache_size[-1])
            * self._window_stride,
            chunk_size_in_secs=self._streaming.chunk_size[-1] * self._window_stride,
        )
        self._encoder_session = ort.InferenceSession(
            str(self._runtime.encoder_model),
            providers=["CPUExecutionProvider"],
        )
        self._encoder_step0_session = (
            ort.InferenceSession(str(self._runtime.encoder_model_step0), providers=["CPUExecutionProvider"])
            if self._runtime.encoder_model_step0 is not None
            else self._encoder_session
        )
        self._encoder_inputs = {value.name: value for value in self._encoder_session.get_inputs()}

    def _empty_cache(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cache_last_channel = np.zeros(
            (
                1,
                int(self._encoder_inputs["cache_last_channel"].shape[1]),
                self._streaming.last_channel_cache_size,
                int(self._encoder_inputs["cache_last_channel"].shape[3]),
            ),
            dtype=np.float32,
        )
        cache_last_time = np.zeros(
            (
                1,
                int(self._encoder_inputs["cache_last_time"].shape[1]),
                int(self._encoder_inputs["cache_last_time"].shape[2]),
                max(self._streaming.pre_encode_cache_size[-1] - 1, 0),
            ),
            dtype=np.float32,
        )
        cache_last_channel_len = np.zeros((1,), dtype=np.int64)
        return cache_last_channel, cache_last_time, cache_last_channel_len

    def export_chunk(self, *, audio_path: Path, chunk_index: int) -> ChunkFixture:
        if chunk_index < 0:
            raise ValueError("chunk_index must be non-negative")
        audio = _load_pcm_wav(audio_path, sample_rate=self._sample_rate)
        chunk_samples = self._feature_buffer.chunk_size_samples
        feature_buffer_length = np.array([self._feature_buffer.feature_buffer_frames], dtype=np.int64)
        cache_last_channel, cache_last_time, cache_last_channel_len = self._empty_cache()

        total_chunks = max(1, (audio.size + chunk_samples - 1) // chunk_samples)
        if chunk_index >= total_chunks:
            raise ValueError(
                f"chunk_index {chunk_index} is out of range for {audio_path} (total_chunks={total_chunks})"
            )

        output_names = [
            "outputs",
            "encoded_lengths",
            "cache_last_channel_next",
            "cache_last_time_next",
            "cache_last_channel_next_len",
        ]
        final_feeds: dict[str, np.ndarray] | None = None
        final_outputs: dict[str, np.ndarray] | None = None
        for current_chunk_index, start in enumerate(range(0, audio.size, chunk_samples)):
            chunk = audio[start : start + chunk_samples]
            if chunk.size < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - chunk.size))
            self._feature_buffer.update(chunk)
            feeds = {
                "audio_signal": self._feature_buffer.get_feature_buffer(),
                "length": feature_buffer_length.copy(),
                "cache_last_channel": cache_last_channel,
                "cache_last_time": cache_last_time,
                "cache_last_channel_len": cache_last_channel_len,
            }
            session = self._encoder_step0_session if current_chunk_index == 0 else self._encoder_session
            outputs = session.run(output_names, feeds)
            if current_chunk_index == chunk_index:
                final_feeds = {key: value.copy() for key, value in feeds.items()}
                final_outputs = {
                    name: np.asarray(value).copy() for name, value in zip(output_names, outputs, strict=True)
                }
                break
            _, _, cache_last_channel, cache_last_time, cache_last_channel_len = outputs
        assert final_feeds is not None
        assert final_outputs is not None
        return ChunkFixture(
            chunk_index=chunk_index,
            is_first_chunk=(chunk_index == 0),
            encoder_model_path=(self._runtime.encoder_model_step0 or self._runtime.encoder_model)
            if chunk_index == 0
            else self._runtime.encoder_model,
            feeds=final_feeds,
            outputs=final_outputs,
            chunk_samples=chunk_samples,
            sample_rate=self._sample_rate,
            feature_buffer_frames=self._feature_buffer.feature_buffer_frames,
        )


def _write_fixture_bundle(output_dir: Path, fixture: ChunkFixture) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors: list[FixtureTensorManifest] = []
    for role, mapping in (("input", fixture.feeds), ("output", fixture.outputs)):
        for name, value in mapping.items():
            array = np.ascontiguousarray(np.asarray(value))
            file_name = f"{role}-{name}.bin"
            (output_dir / file_name).write_bytes(array.tobytes(order="C"))
            tensors.append(
                FixtureTensorManifest(
                    name=name,
                    role=role,
                    dtype=str(array.dtype),
                    shape=tuple(int(dim) for dim in array.shape),
                    path=file_name,
                )
            )
    manifest = {
        "chunk_index": fixture.chunk_index,
        "is_first_chunk": fixture.is_first_chunk,
        "encoder_model_path": str(fixture.encoder_model_path),
        "chunk_samples": fixture.chunk_samples,
        "sample_rate": fixture.sample_rate,
        "feature_buffer_frames": fixture.feature_buffer_frames,
        "tensors": [asdict(tensor) for tensor in tensors],
    }
    manifest_path = output_dir / "fixture-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def export_fixture(
    *,
    runtime_dir: Path,
    audio_path: Path,
    chunk_index: int,
    output_npz: Path,
    output_json: Path,
    output_bundle_dir: Path | None = None,
) -> FixtureReport:
    exporter = NemotronEncoderChunkReferenceExporter(runtime_dir)
    fixture = exporter.export_chunk(audio_path=audio_path, chunk_index=chunk_index)
    payload = {**fixture.feeds, **fixture.outputs}
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_npz, **payload)
    if output_bundle_dir is not None:
        _write_fixture_bundle(output_bundle_dir, fixture)
    report = FixtureReport(
        runtime_dir=str(runtime_dir),
        audio_path=str(audio_path),
        chunk_index=fixture.chunk_index,
        is_first_chunk=fixture.is_first_chunk,
        encoder_model_path=str(fixture.encoder_model_path),
        fixture_npz=str(output_npz),
        fixture_json=str(output_json),
        chunk_samples=fixture.chunk_samples,
        sample_rate=fixture.sample_rate,
        feature_buffer_frames=fixture.feature_buffer_frames,
        input_shapes={key: tuple(value.shape) for key, value in fixture.feeds.items()},
        output_shapes={key: tuple(value.shape) for key, value in fixture.outputs.items()},
    )
    output_json.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--chunk-index", type=int, default=0)
    parser.add_argument("--output-npz", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-bundle-dir", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = export_fixture(
        runtime_dir=args.runtime_dir,
        audio_path=args.audio_path,
        chunk_index=args.chunk_index,
        output_npz=args.output_npz,
        output_json=args.output_json,
        output_bundle_dir=args.output_bundle_dir,
    )
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
