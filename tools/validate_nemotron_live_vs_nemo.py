#!/usr/bin/env python3
"""Validate the Nemotron live session against a direct NeMo cache-aware streaming reference."""

from __future__ import annotations

import argparse
import json
import sys
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from parakeet_run.audio import load_wav_info
from parakeet_run.config import Precision, Provider
from parakeet_run.nemotron_nemo_backend import load_nemotron_nemo_model
from parakeet_run.power import detect_power_status, detect_system_power_context
from parakeet_run.streaming import NemotronCacheAwareStreamingSession
from parakeet_run.text_metrics import character_error_rate, word_error_rate

DEFAULT_AUDIO_PATHS = (
    Path(__file__).resolve().parents[1] / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav",
    Path(__file__).resolve().parents[1] / "tests/fixtures/librispeech_dummy_1272-128104-0004.wav",
)


@dataclass(frozen=True)
class NemotronLiveParityReport:
    audio_path: str
    runtime_text: str
    nemo_streaming_text: str
    exact_match: bool
    normalized_wer: float
    normalized_cer: float
    runtime_rtf: float
    audio_seconds: float
    elapsed_seconds: float
    power_source: str | None
    cpu_scaling_governor: str | None
    platform_profile: str | None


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


class _ReferenceCacheFeatureBufferer:
    def __init__(
        self, *, model: object, sample_rate: int, buffer_size_in_secs: float, chunk_size_in_secs: float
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


def transcribe_with_nemo_streaming_reference(*, model_path: Path, audio_path: Path) -> str:
    adapter = load_nemotron_nemo_model(model_path=model_path)
    model = adapter.model
    encoder = model.encoder
    streaming_cfg = encoder.streaming_cfg
    sample_rate = 16_000
    window_stride = float(model.cfg.preprocessor.window_stride)
    model_chunk_size = (
        streaming_cfg.chunk_size[1] if isinstance(streaming_cfg.chunk_size, list) else int(streaming_cfg.chunk_size)
    )
    pre_encode_cache_size = (
        streaming_cfg.pre_encode_cache_size[1]
        if isinstance(streaming_cfg.pre_encode_cache_size, list)
        else int(streaming_cfg.pre_encode_cache_size)
    )
    feature_buffer = _ReferenceCacheFeatureBufferer(
        model=model,
        sample_rate=sample_rate,
        buffer_size_in_secs=(model_chunk_size + pre_encode_cache_size) * window_stride,
        chunk_size_in_secs=model_chunk_size * window_stride,
    )
    chunk_size_samples = feature_buffer.chunk_size_samples
    pending_samples = _load_pcm_wav(audio_path)
    cache_last_channel, cache_last_time, cache_last_channel_len = encoder.get_initial_cache_state(batch_size=1)
    previous_hypotheses = None
    model_step = 0
    while pending_samples.size > 0:
        if pending_samples.size >= chunk_size_samples:
            audio_chunk = pending_samples[:chunk_size_samples]
            pending_samples = pending_samples[chunk_size_samples:]
            keep_all_outputs = False
        else:
            audio_chunk = np.pad(pending_samples, (0, chunk_size_samples - pending_samples.size))
            pending_samples = np.array([], dtype=np.float32)
            keep_all_outputs = True
        feature_buffer.update(audio_chunk)
        features = feature_buffer.get_feature_buffer().unsqueeze(0)
        feature_lengths = torch.tensor([features.shape[-1]], device=model.device)
        drop_extra_pre_encoded = streaming_cfg.drop_extra_pre_encoded if model_step != 0 else 0
        with adapter.lock, torch.no_grad():
            result = model.conformer_stream_step(
                processed_signal=features,
                processed_signal_length=feature_lengths,
                cache_last_channel=cache_last_channel,
                cache_last_time=cache_last_time,
                cache_last_channel_len=cache_last_channel_len,
                keep_all_outputs=keep_all_outputs,
                previous_hypotheses=previous_hypotheses,
                drop_extra_pre_encoded=drop_extra_pre_encoded,
                return_transcription=True,
            )
        _, transcribed, cache_last_channel, cache_last_time, cache_last_channel_len, previous_hypotheses = result
        model_step += 1
    if not isinstance(transcribed, list) or not transcribed:
        return ""
    text = getattr(transcribed[0], "text", None)
    return text if isinstance(text, str) else ""


def run_live_parity(
    *, model_path: Path, audio_path: Path, provider: Provider = Provider.cpu
) -> NemotronLiveParityReport:
    power = detect_power_status()
    power.update(detect_system_power_context())
    runtime = NemotronCacheAwareStreamingSession(
        model_path=model_path,
        precision=Precision.fp32,
        provider=provider,
    )
    data = audio_path.read_bytes()
    chunk_bytes = 32_768
    import time

    started = time.perf_counter()
    for offset in range(0, len(data), chunk_bytes):
        runtime.feed(data[offset : offset + chunk_bytes])
    completed = runtime.finalize()
    elapsed = time.perf_counter() - started
    runtime.close()
    nemo_streaming_text = transcribe_with_nemo_streaming_reference(model_path=model_path, audio_path=audio_path)
    audio_seconds = load_wav_info(audio_path).duration_seconds
    return NemotronLiveParityReport(
        audio_path=str(audio_path),
        runtime_text=completed.text,
        nemo_streaming_text=nemo_streaming_text,
        exact_match=completed.text == nemo_streaming_text,
        normalized_wer=word_error_rate(nemo_streaming_text, completed.text),
        normalized_cer=character_error_rate(nemo_streaming_text, completed.text),
        runtime_rtf=elapsed / audio_seconds,
        audio_seconds=audio_seconds,
        elapsed_seconds=elapsed,
        power_source=power.get("power_source"),
        cpu_scaling_governor=power.get("cpu_scaling_governor"),
        platform_profile=power.get("platform_profile"),
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("audio_paths", nargs="*", type=Path, default=list(DEFAULT_AUDIO_PATHS))
    parser.add_argument("--provider", choices=[provider.value for provider in Provider], default=Provider.cpu.value)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    reports = [
        run_live_parity(model_path=args.model_path, audio_path=audio_path, provider=Provider(args.provider))
        for audio_path in args.audio_paths
    ]
    if args.json:
        print(json.dumps([asdict(report) for report in reports], indent=2, sort_keys=True))
    else:
        for report in reports:
            print(json.dumps(asdict(report), sort_keys=True))
    return 0 if all(report.exact_match for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
