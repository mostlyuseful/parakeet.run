#!/usr/bin/env python3
"""Compare the exported Nemotron cache-aware encoder against the direct NeMo reference."""

from __future__ import annotations

import argparse
import json
import sys
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir
from parakeet_run.nemotron_nemo_backend import load_nemotron_nemo_model
from parakeet_run.nemotron_onnx_backend import NemotronStreamingConfig

DEFAULT_AUDIO_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"


@dataclass(frozen=True)
class EncoderStepParity:
    step: int
    actual_frames: int
    nemo_encoded_length: int
    onnx_encoded_length: int
    output_shape: tuple[int, ...]
    max_abs_diff: float
    mean_abs_diff: float
    cache_last_channel_next_max_abs_diff: float
    cache_last_time_next_max_abs_diff: float
    cache_last_channel_next_len_diff: int


@dataclass(frozen=True)
class EncoderParityReport:
    audio_path: str
    step_count: int
    max_output_abs_diff: float
    max_cache_channel_abs_diff: float
    max_cache_time_abs_diff: float
    max_cache_len_diff: int
    steps: list[EncoderStepParity]


class _AudioBufferer:
    def __init__(self, *, sample_rate: int, buffer_size_in_secs: float) -> None:
        self.buffer_size = int(round(buffer_size_in_secs * sample_rate))
        self.sample_buffer = torch.zeros(self.buffer_size, dtype=torch.float32)

    def update(self, audio: np.ndarray) -> None:
        audio_tensor = torch.from_numpy(audio)
        audio_size = int(audio_tensor.shape[0])
        if audio_size > self.buffer_size:
            raise ValueError(f"frame size ({audio_size}) exceeds buffer size ({self.buffer_size})")
        self.sample_buffer[:-audio_size] = self.sample_buffer[audio_size:].clone()
        self.sample_buffer[-audio_size:] = audio_tensor.clone()

    def get_buffer(self) -> torch.Tensor:
        return self.sample_buffer.clone()


class _FeatureBufferer:
    def __init__(
        self,
        *,
        model: object,
        sample_rate: int,
        buffer_size_in_secs: float,
        chunk_size_in_secs: float,
    ) -> None:
        from omegaconf import OmegaConf

        preprocessor_cfg = OmegaConf.to_container(model.cfg.preprocessor, resolve=True)
        if not isinstance(preprocessor_cfg, dict):
            raise ValueError("unexpected NeMo preprocessor config shape")
        self._n_feat = int(preprocessor_cfg["features"])
        self._timestep_duration = float(preprocessor_cfg["window_stride"])
        self._n_chunk_look_back = int(round(self._timestep_duration * sample_rate))
        self._chunk_size = int(round(chunk_size_in_secs * sample_rate))
        self._sample_buffer = _AudioBufferer(sample_rate=sample_rate, buffer_size_in_secs=buffer_size_in_secs)
        self._feature_buffer_len = int(round(buffer_size_in_secs / self._timestep_duration))
        self._feature_chunk_len = int(round(chunk_size_in_secs / self._timestep_duration))
        self._feature_buffer = torch.full(
            [self._n_feat, self._feature_buffer_len],
            -16.635,
            dtype=torch.float32,
            device=model.device,
        )
        preprocessor_cfg["dither"] = 0.0
        preprocessor_cfg["pad_to"] = 0
        preprocessor_cfg["normalize"] = "None"
        self._preprocessor = model.from_config_dict(preprocessor_cfg).to(model.device)
        self._device = model.device

    @property
    def chunk_size_samples(self) -> int:
        return self._chunk_size

    def update(self, audio: np.ndarray) -> None:
        self._sample_buffer.update(audio)
        samples = self._sample_buffer.get_buffer()[-(self._n_chunk_look_back + self._chunk_size) :]
        samples = samples.unsqueeze(0).to(self._device)
        sample_lengths = torch.tensor([samples.shape[1]], device=self._device)
        features, _ = self._preprocessor(input_signal=samples, length=sample_lengths)
        features = features.squeeze(0)
        if (diff := features.shape[1] - self._feature_chunk_len - 1) > 0:
            features = features[:, :-diff]
        self._feature_buffer[:, : -self._feature_chunk_len] = self._feature_buffer[:, self._feature_chunk_len :].clone()
        self._feature_buffer[:, -self._feature_chunk_len :] = features[:, -self._feature_chunk_len :].clone()

    def get_feature_buffer(self) -> torch.Tensor:
        return self._feature_buffer.clone()


def _load_pcm_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav_file:
        pcm = wav_file.readframes(wav_file.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _initial_onnx_caches(
    session: object, streaming: NemotronStreamingConfig, batch_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    encoder_inputs = {value.name: value for value in session.get_inputs()}
    cache_last_channel = np.zeros(
        (
            batch_size,
            int(encoder_inputs["cache_last_channel"].shape[1]),
            streaming.last_channel_cache_size,
            int(encoder_inputs["cache_last_channel"].shape[3]),
        ),
        dtype=np.float32,
    )
    cache_last_time = np.zeros(
        (
            batch_size,
            int(encoder_inputs["cache_last_time"].shape[1]),
            int(encoder_inputs["cache_last_time"].shape[2]),
            max(streaming.pre_encode_cache_size[-1] - 1, 0),
        ),
        dtype=np.float32,
    )
    cache_last_channel_len = np.zeros((batch_size,), dtype=np.int64)
    return cache_last_channel, cache_last_time, cache_last_channel_len


def run_encoder_parity(*, model_path: Path, audio_path: Path) -> EncoderParityReport:
    import onnxruntime as ort

    runtime_dir = validate_nemotron_runtime_dir(model_path)
    adapter = load_nemotron_nemo_model(model_path=model_path)
    streaming = NemotronStreamingConfig.from_manifest(runtime_dir)
    model = adapter.model
    sample_rate = 16_000
    window_stride = float(model.cfg.preprocessor.window_stride)
    model_chunk_size = streaming.chunk_size[-1]
    pre_encode_cache_size = streaming.pre_encode_cache_size[-1]
    feature_buffer = _FeatureBufferer(
        model=model,
        sample_rate=sample_rate,
        buffer_size_in_secs=(model_chunk_size + pre_encode_cache_size) * window_stride,
        chunk_size_in_secs=model_chunk_size * window_stride,
    )
    chunk_size_samples = feature_buffer.chunk_size_samples
    session = ort.InferenceSession(str(runtime_dir.encoder_model), providers=["CPUExecutionProvider"])
    audio = _load_pcm_wav(audio_path)
    pending_samples = audio
    nemo_cache_last_channel, nemo_cache_last_time, nemo_cache_last_channel_len = model.encoder.get_initial_cache_state(
        batch_size=1
    )
    onnx_cache_last_channel, onnx_cache_last_time, onnx_cache_last_channel_len = _initial_onnx_caches(
        session, streaming, 1
    )
    steps: list[EncoderStepParity] = []
    step = 0
    while pending_samples.size > 0:
        if pending_samples.size >= chunk_size_samples:
            audio_chunk = pending_samples[:chunk_size_samples]
            pending_samples = pending_samples[chunk_size_samples:]
            keep_all_outputs = False
            actual_frames = chunk_size_samples
        else:
            actual_frames = int(pending_samples.size)
            audio_chunk = np.pad(pending_samples, (0, chunk_size_samples - pending_samples.size))
            pending_samples = np.array([], dtype=np.float32)
            keep_all_outputs = True
        feature_buffer.update(audio_chunk)
        features = feature_buffer.get_feature_buffer().unsqueeze(0)
        feature_lengths = torch.tensor([features.shape[-1]], device=model.device)
        drop_extra_pre_encoded = streaming.drop_extra_pre_encoded if step != 0 else 0
        with adapter.lock, torch.no_grad():
            (
                nemo_outputs,
                nemo_encoded_lengths,
                nemo_cache_last_channel_next,
                nemo_cache_last_time_next,
                nemo_cache_last_channel_next_len,
            ) = model.encoder.cache_aware_stream_step(
                processed_signal=features,
                processed_signal_length=feature_lengths,
                cache_last_channel=nemo_cache_last_channel,
                cache_last_time=nemo_cache_last_time,
                cache_last_channel_len=nemo_cache_last_channel_len,
                keep_all_outputs=keep_all_outputs,
                drop_extra_pre_encoded=drop_extra_pre_encoded,
            )
        (
            onnx_outputs,
            onnx_encoded_lengths,
            onnx_cache_last_channel_next,
            onnx_cache_last_time_next,
            onnx_cache_last_channel_next_len,
        ) = session.run(
            [
                "outputs",
                "encoded_lengths",
                "cache_last_channel_next",
                "cache_last_time_next",
                "cache_last_channel_next_len",
            ],
            {
                "audio_signal": features.cpu().numpy(),
                "length": feature_lengths.cpu().numpy(),
                "cache_last_channel": onnx_cache_last_channel,
                "cache_last_time": onnx_cache_last_time,
                "cache_last_channel_len": onnx_cache_last_channel_len,
            },
        )
        nemo_outputs_np = nemo_outputs.detach().cpu().numpy()
        nemo_encoded_lengths_np = nemo_encoded_lengths.detach().cpu().numpy()
        nemo_cache_last_channel_np = nemo_cache_last_channel_next.detach().cpu().numpy()
        nemo_cache_last_time_np = nemo_cache_last_time_next.detach().cpu().numpy()
        nemo_cache_last_channel_len_np = nemo_cache_last_channel_next_len.detach().cpu().numpy()
        output_diff = np.abs(nemo_outputs_np - onnx_outputs)
        channel_cache_diff = np.abs(nemo_cache_last_channel_np - onnx_cache_last_channel_next)
        time_cache_diff = np.abs(nemo_cache_last_time_np - onnx_cache_last_time_next)
        cache_len_diff = int(np.max(np.abs(nemo_cache_last_channel_len_np - onnx_cache_last_channel_next_len)))
        steps.append(
            EncoderStepParity(
                step=step,
                actual_frames=actual_frames,
                nemo_encoded_length=int(nemo_encoded_lengths_np[0]),
                onnx_encoded_length=int(onnx_encoded_lengths[0]),
                output_shape=tuple(int(dim) for dim in nemo_outputs_np.shape),
                max_abs_diff=float(output_diff.max(initial=0.0)),
                mean_abs_diff=float(output_diff.mean()) if output_diff.size else 0.0,
                cache_last_channel_next_max_abs_diff=float(channel_cache_diff.max(initial=0.0)),
                cache_last_time_next_max_abs_diff=float(time_cache_diff.max(initial=0.0)),
                cache_last_channel_next_len_diff=cache_len_diff,
            )
        )
        nemo_cache_last_channel = nemo_cache_last_channel_next
        nemo_cache_last_time = nemo_cache_last_time_next
        nemo_cache_last_channel_len = nemo_cache_last_channel_next_len
        onnx_cache_last_channel = onnx_cache_last_channel_next
        onnx_cache_last_time = onnx_cache_last_time_next
        onnx_cache_last_channel_len = onnx_cache_last_channel_next_len
        step += 1
    return EncoderParityReport(
        audio_path=str(audio_path),
        step_count=len(steps),
        max_output_abs_diff=max((item.max_abs_diff for item in steps), default=0.0),
        max_cache_channel_abs_diff=max((item.cache_last_channel_next_max_abs_diff for item in steps), default=0.0),
        max_cache_time_abs_diff=max((item.cache_last_time_next_max_abs_diff for item in steps), default=0.0),
        max_cache_len_diff=max((item.cache_last_channel_next_len_diff for item in steps), default=0),
        steps=steps,
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--audio-path", type=Path, default=DEFAULT_AUDIO_PATH)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    report = run_encoder_parity(model_path=args.model_path, audio_path=args.audio_path)
    if args.json:
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
    else:
        print(json.dumps(asdict(report), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
