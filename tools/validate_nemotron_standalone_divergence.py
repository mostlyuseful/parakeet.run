#!/usr/bin/env python3
"""Locate the first standalone-vs-NeMo streaming divergence and isolate its boundary."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from validate_nemotron_live_vs_nemo import _ReferenceCacheFeatureBufferer

from parakeet_run.nemotron_nemo_backend import load_nemotron_nemo_model
from parakeet_run.nemotron_onnx_backend import _load_pcm_wav, load_nemotron_onnx_asr_model


@dataclass(frozen=True)
class DivergenceReport:
    audio_path: str
    first_divergence_index: int
    expected_token: int
    expected_frame: int
    standalone_token: int
    standalone_frame: int
    pred_with_onnx_frame: int
    pred_with_nemo_frame: int
    feature_buffer_max_abs_diff: float
    feature_buffer_mean_abs_diff: float
    pre_prompt_frame_max_abs_diff: float
    pre_prompt_frame_mean_abs_diff: float
    post_prompt_frame_max_abs_diff: float
    post_prompt_frame_mean_abs_diff: float
    prompt_impl_max_abs_diff: float
    prompt_impl_mean_abs_diff: float


def _collect_nemo_reference(*, model_path: Path, audio_path: Path):
    adapter = load_nemotron_nemo_model(model_path=model_path)
    model = adapter.model
    streaming_cfg = model.encoder.streaming_cfg
    sample_rate = 16_000
    window_stride = float(model.cfg.preprocessor.window_stride)
    model_chunk_size = streaming_cfg.chunk_size[1]
    pre_encode_cache_size = streaming_cfg.pre_encode_cache_size[1]
    feature_buffer = _ReferenceCacheFeatureBufferer(
        model=model,
        sample_rate=sample_rate,
        buffer_size_in_secs=(model_chunk_size + pre_encode_cache_size) * window_stride,
        chunk_size_in_secs=model_chunk_size * window_stride,
    )
    chunk_size_samples = feature_buffer.chunk_size_samples
    pending = _load_pcm_wav(audio_path, sample_rate=sample_rate)
    cache_last_channel, cache_last_time, cache_last_channel_len = model.encoder.get_initial_cache_state(batch_size=1)
    previous_hypotheses = None
    model_step = 0
    feature_buffers: list[np.ndarray] = []
    pre_prompt_frames: list[np.ndarray] = []
    post_prompt_frames: list[np.ndarray] = []
    while pending.size > 0:
        if pending.size >= chunk_size_samples:
            audio_chunk = pending[:chunk_size_samples]
            pending = pending[chunk_size_samples:]
            keep_all_outputs = False
        else:
            audio_chunk = np.pad(pending, (0, chunk_size_samples - pending.size))
            pending = np.array([], dtype=np.float32)
            keep_all_outputs = True
        feature_buffer.update(audio_chunk)
        features = feature_buffer.get_feature_buffer().unsqueeze(0)
        feature_buffers.append(features.detach().cpu().numpy())
        feature_lengths = torch.tensor([features.shape[-1]], device=model.device)
        drop_extra_pre_encoded = streaming_cfg.drop_extra_pre_encoded if model_step != 0 else 0
        with adapter.lock, torch.no_grad():
            encoded, encoded_lengths, cache_last_channel, cache_last_time, cache_last_channel_len = (
                model.encoder.cache_aware_stream_step(
                    processed_signal=features,
                    processed_signal_length=feature_lengths,
                    cache_last_channel=cache_last_channel,
                    cache_last_time=cache_last_time,
                    cache_last_channel_len=cache_last_channel_len,
                    keep_all_outputs=keep_all_outputs,
                    drop_extra_pre_encoded=drop_extra_pre_encoded,
                )
            )
            prompt_encoded = model._apply_prompt_to_encoded(encoded)
            _, _, cache_last_channel, cache_last_time, cache_last_channel_len, previous_hypotheses = (
                model.conformer_stream_step(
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
            )
        encoded_np = encoded.detach().cpu().numpy().transpose(0, 2, 1)
        prompt_np = prompt_encoded.detach().cpu().numpy().transpose(0, 2, 1)
        valid_frames = int(encoded_lengths[0])
        pre_prompt_frames.extend([encoded_np[0, i] for i in range(valid_frames)])
        post_prompt_frames.extend([prompt_np[0, i] for i in range(valid_frames)])
        model_step += 1
    if previous_hypotheses is None:
        raise RuntimeError("NeMo reference did not produce hypotheses")
    emitted_pairs = [
        (int(token), int(frame))
        for token, frame in zip(previous_hypotheses[0].y_sequence, previous_hypotheses[0].timestamp)
    ]
    return {
        "feature_buffers": feature_buffers,
        "pre_prompt_frames": pre_prompt_frames,
        "post_prompt_frames": post_prompt_frames,
        "pairs": emitted_pairs,
    }


def _collect_standalone(*, model_path: Path, audio_path: Path):
    runtime = load_nemotron_onnx_asr_model(model_path=model_path, providers=["CPUExecutionProvider"])
    audio = _load_pcm_wav(audio_path, sample_rate=runtime._sample_rate)
    chunk_size_samples = runtime._streaming_feature_buffer.chunk_size_samples
    cache_last_channel = np.zeros(
        (
            1,
            int(runtime._encoder_inputs["cache_last_channel"].shape[1]),
            runtime._streaming.last_channel_cache_size,
            int(runtime._encoder_inputs["cache_last_channel"].shape[3]),
        ),
        dtype=np.float32,
    )
    cache_last_time = np.zeros(
        (
            1,
            int(runtime._encoder_inputs["cache_last_time"].shape[1]),
            int(runtime._encoder_inputs["cache_last_time"].shape[2]),
            max(runtime._streaming.pre_encode_cache_size[-1] - 1, 0),
        ),
        dtype=np.float32,
    )
    cache_last_channel_len = np.zeros((1,), dtype=np.int64)
    pending = audio
    feature_buffers: list[np.ndarray] = []
    pre_prompt_frames: list[np.ndarray] = []
    post_prompt_frames: list[np.ndarray] = []
    emitted_pairs: list[tuple[int, int]] = []
    state = runtime._model._create_state()
    tokens: list[int] = []
    blank = runtime._model._blank_idx
    frame_offset = 0
    while pending.size > 0:
        if pending.size >= chunk_size_samples:
            audio_chunk = pending[:chunk_size_samples]
            pending = pending[chunk_size_samples:]
        else:
            audio_chunk = np.pad(pending, (0, chunk_size_samples - pending.size))
            pending = np.array([], dtype=np.float32)
        runtime._streaming_feature_buffer.update(audio_chunk)
        features = runtime._streaming_feature_buffer.get_feature_buffer()
        feature_buffers.append(features.copy())
        encoder_session = runtime._encoder_session_step0 if frame_offset == 0 else runtime._encoder_session
        encoded, encoded_lengths, cache_last_channel, cache_last_time, cache_last_channel_len = encoder_session.run(
            [
                "outputs",
                "encoded_lengths",
                "cache_last_channel_next",
                "cache_last_time_next",
                "cache_last_channel_next_len",
            ],
            {
                "audio_signal": features,
                "length": np.array([features.shape[-1]], dtype=np.int64),
                "cache_last_channel": cache_last_channel,
                "cache_last_time": cache_last_time,
                "cache_last_channel_len": cache_last_channel_len,
            },
        )
        prompt_encoded = runtime._apply_prompt_conditioning(encoded.transpose(0, 2, 1))
        pre_encoded = encoded.transpose(0, 2, 1)
        valid_frames = int(encoded_lengths[0])
        pre_prompt_frames.extend([pre_encoded[0, i] for i in range(valid_frames)])
        post_prompt_frames.extend([prompt_encoded[0, i] for i in range(valid_frames)])
        for local_t in range(valid_frames):
            emitted = 0
            while True:
                logits, _, next_state = runtime._decode_impl(
                    runtime._decoder_joint_session,
                    blank,
                    tokens,
                    state,
                    prompt_encoded[0, local_t],
                )
                token = int(logits.argmax())
                if token == blank:
                    break
                state = next_state
                tokens.append(token)
                emitted_pairs.append((token, frame_offset + local_t))
                emitted += 1
                if emitted >= int(runtime._model.config.get("max_tokens_per_step", 10)):
                    break
        frame_offset += valid_frames
    return {
        "runtime": runtime,
        "feature_buffers": feature_buffers,
        "pre_prompt_frames": pre_prompt_frames,
        "post_prompt_frames": post_prompt_frames,
        "pairs": emitted_pairs,
    }


def build_report(*, model_path: Path, audio_path: Path) -> DivergenceReport:
    nemo = _collect_nemo_reference(model_path=model_path, audio_path=audio_path)
    standalone = _collect_standalone(model_path=model_path, audio_path=audio_path)
    nemo_pairs = nemo["pairs"]
    standalone_pairs = standalone["pairs"]
    if not nemo_pairs:
        raise RuntimeError("NeMo reference emitted no tokens")
    nemo_tokens = [token for token, _ in nemo_pairs]
    standalone_tokens = [token for token, _ in standalone_pairs]
    first_divergence = min(len(nemo_tokens), len(standalone_tokens))
    for idx in range(first_divergence):
        if nemo_tokens[idx] != standalone_tokens[idx]:
            first_divergence = idx
            break
    if first_divergence >= len(nemo_tokens):
        raise RuntimeError("No standalone token divergence found on this audio")
    expected_token, expected_frame = nemo_pairs[first_divergence]
    standalone_token, standalone_frame = standalone_pairs[first_divergence]
    runtime = standalone["runtime"]
    blank = runtime._model._blank_idx
    state = runtime._model._create_state()
    consumed: list[int] = []
    for token, frame in nemo_pairs[:first_divergence]:
        _, _, state = runtime._decode_impl(
            runtime._decoder_joint_session,
            blank,
            consumed,
            state,
            standalone["post_prompt_frames"][frame],
        )
        consumed.append(token)
    logits_onnx, _, _ = runtime._decode_impl(
        runtime._decoder_joint_session,
        blank,
        consumed,
        state,
        standalone["post_prompt_frames"][expected_frame],
    )
    logits_nemo, _, _ = runtime._decode_impl(
        runtime._decoder_joint_session,
        blank,
        consumed,
        state,
        nemo["post_prompt_frames"][expected_frame],
    )
    feature_chunk = expected_frame // runtime._streaming.valid_out_len
    feature_diff = np.abs(nemo["feature_buffers"][feature_chunk] - standalone["feature_buffers"][feature_chunk])
    pre_prompt_diff = np.abs(
        nemo["pre_prompt_frames"][expected_frame] - standalone["pre_prompt_frames"][expected_frame]
    )
    post_prompt_diff = np.abs(
        nemo["post_prompt_frames"][expected_frame] - standalone["post_prompt_frames"][expected_frame]
    )
    prompt_impl = runtime._apply_prompt_conditioning(nemo["pre_prompt_frames"][expected_frame][None, None, :])[0, 0]
    prompt_impl_diff = np.abs(prompt_impl - nemo["post_prompt_frames"][expected_frame])
    return DivergenceReport(
        audio_path=str(audio_path),
        first_divergence_index=first_divergence,
        expected_token=expected_token,
        expected_frame=expected_frame,
        standalone_token=standalone_token,
        standalone_frame=standalone_frame,
        pred_with_onnx_frame=int(logits_onnx.argmax()),
        pred_with_nemo_frame=int(logits_nemo.argmax()),
        feature_buffer_max_abs_diff=float(feature_diff.max()),
        feature_buffer_mean_abs_diff=float(feature_diff.mean()),
        pre_prompt_frame_max_abs_diff=float(pre_prompt_diff.max()),
        pre_prompt_frame_mean_abs_diff=float(pre_prompt_diff.mean()),
        post_prompt_frame_max_abs_diff=float(post_prompt_diff.max()),
        post_prompt_frame_mean_abs_diff=float(post_prompt_diff.mean()),
        prompt_impl_max_abs_diff=float(prompt_impl_diff.max()),
        prompt_impl_mean_abs_diff=float(prompt_impl_diff.mean()),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("audio_path", type=Path)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = build_report(model_path=args.model_path, audio_path=args.audio_path)
    if args.json:
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
    else:
        print(json.dumps(asdict(report), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
