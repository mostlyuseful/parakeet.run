#!/usr/bin/env python3
"""Evaluate a no-ORT-encoder Nemotron live prototype with direct C++ chunks.

This is an experimental runtime harness. It does not construct ORT encoder
sessions: encoder chunks are produced by the no-ORT C++ direct step0/steady
experiments, while decoder/joint remains ONNX Runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir
from parakeet_run.nemotron_onnx_backend import (
    NemotronPromptKernel,
    NemotronStreamingConfig,
    _apply_nemotron_torch_thread_env,
    _load_prompt_kernel_from_checkpoint,
    _load_prompt_kernel_from_npz,
    _make_nemotron_ort_session_options_from_env,
    _NemotronDecoderStepInputs,
    _normalize_nemotron_output_text,
    _read_runtime_audio_contract,
    _StandaloneNemoLogMelPreprocessor,
    _StreamingFeatureBuffer,
)

_WORD_RE = re.compile(r"[A-Z0-9]+(?:'[A-Z0-9]+)?")
_DECODE_SPACE_PATTERN = re.compile(r" (?=( |$))")
_OUTPUT_NAMES = ["outputs", "encoded_lengths", "cache_last_channel_next_len"]


def _memory_status_mb() -> dict[str, float | None]:
    values: dict[str, float | None] = {"rss_mb": None, "hwm_mb": None}
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                values["rss_mb"] = int(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                values["hwm_mb"] = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return values


def _normalize_for_error_rate(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.upper()))


def _edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    previous = list(range(len(b) + 1))
    for i, ai in enumerate(a, start=1):
        current = [i]
        for j, bj in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (0 if ai == bj else 1),
                )
            )
        previous = current
    return previous[-1]


def _wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_norm = _normalize_for_error_rate(reference)
    hyp_norm = _normalize_for_error_rate(hypothesis)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = _edit_distance(ref_words, hyp_words) / max(1, len(ref_words))
    ref_chars = ref_norm.replace(" ", "")
    hyp_chars = hyp_norm.replace(" ", "")
    cer = _edit_distance(ref_chars, hyp_chars) / max(1, len(ref_chars))
    return wer, cer


def _load_pcm_wav_with_duration(path: Path, *, sample_rate: int) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2 or wav_file.getframerate() != sample_rate:
            raise ValueError(f"Nemotron direct live prototype requires 16-bit mono {sample_rate}Hz PCM WAV: {path}")
        frames = wav_file.getnframes()
        pcm = wav_file.readframes(frames)
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, frames / float(sample_rate)


def _load_vocab(vocab_path: Path) -> tuple[dict[int, str], int]:
    vocab: dict[int, str] = {}
    with vocab_path.open("rt", encoding="utf-8") as handle:
        for line in handle:
            token, raw_id = line.rstrip("\n").split(" ")
            vocab[int(raw_id)] = token.replace("▁", " ")
    blank_idx = next((idx for idx, token in vocab.items() if token == "<blk>"), None)
    if blank_idx is None:
        raise ValueError(f"Nemotron vocab has no <blk> token: {vocab_path}")
    return vocab, blank_idx


def _decode_tokens(vocab: dict[int, str], token_ids: list[int]) -> str:
    tokens = [vocab[token_id] for token_id in token_ids]
    text = re.sub(_DECODE_SPACE_PATTERN, lambda match: " " if match.group(1) else "", "".join(tokens))
    return _normalize_nemotron_output_text(text)


def _load_cpp_extension(extension_build_dir: Path):
    sys.path.insert(0, str(extension_build_dir))
    try:
        import _nemotron_int4_encoder as ext  # type: ignore[import-not-found]
    finally:
        try:
            sys.path.remove(str(extension_build_dir))
        except ValueError:
            pass
    return ext


def _create_decoder_state_from_shapes(hidden_size: int, layers: int = 2) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.zeros(shape=(layers, 1, hidden_size), dtype=np.float32),
        np.zeros(shape=(layers, 1, hidden_size), dtype=np.float32),
    )


def _create_decoder_state(decoder_joint_session: Any) -> tuple[np.ndarray, np.ndarray]:
    shapes = {item.name: item.shape for item in decoder_joint_session.get_inputs()}
    return _create_decoder_state_from_shapes(int(shapes["input_states_1"][2]), int(shapes["input_states_1"][0]))


def _decode_step_ort(
    decoder_joint_session: Any,
    *,
    blank_idx: int,
    prev_tokens: list[int],
    prev_state: tuple[np.ndarray, np.ndarray],
    encoder_out: np.ndarray,
    decoder_inputs: _NemotronDecoderStepInputs,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    outputs, state1, state2 = decoder_joint_session.run(
        ["outputs", "output_states_1", "output_states_2"],
        decoder_inputs.feeds(
            blank_idx=blank_idx,
            prev_tokens=prev_tokens,
            prev_state=prev_state,
            encoder_out=encoder_out,
        ),
    )
    return np.squeeze(outputs), (state1, state2)


def _decode_step_native_full_logits(
    decoder_joint_step: Any,
    *,
    blank_idx: int,
    prev_tokens: list[int],
    prev_state: tuple[np.ndarray, np.ndarray],
    encoder_out: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    targets = np.array([[prev_tokens[-1] if prev_tokens else blank_idx]], dtype=np.int32)
    target_length = np.array([1 if prev_tokens else 0], dtype=np.int32)
    outputs = decoder_joint_step.run(
        np.ascontiguousarray(encoder_out.reshape(1, int(encoder_out.shape[0]), 1), dtype=np.float32),
        targets,
        target_length,
        np.ascontiguousarray(prev_state[0], dtype=np.float32),
        np.ascontiguousarray(prev_state[1], dtype=np.float32),
    )
    return np.squeeze(np.asarray(outputs["outputs"])), (
        np.asarray(outputs["output_states_1"]),
        np.asarray(outputs["output_states_2"]),
    )


def _decode_step_native_argmax(
    decoder_joint_step: Any,
    *,
    blank_idx: int,
    prev_tokens: list[int],
    prev_state: tuple[np.ndarray, np.ndarray],
    encoder_out: np.ndarray,
) -> tuple[int, float, tuple[np.ndarray, np.ndarray]]:
    targets = np.array([[prev_tokens[-1] if prev_tokens else blank_idx]], dtype=np.int32)
    target_length = np.array([1 if prev_tokens else 0], dtype=np.int32)
    outputs = decoder_joint_step.run_argmax(
        np.ascontiguousarray(encoder_out.reshape(1, int(encoder_out.shape[0]), 1), dtype=np.float32),
        targets,
        target_length,
        np.ascontiguousarray(prev_state[0], dtype=np.float32),
        np.ascontiguousarray(prev_state[1], dtype=np.float32),
    )
    return (
        int(outputs["argmax"]),
        float(outputs["top_logit"]),
        (
            np.asarray(outputs["output_states_1"]),
            np.asarray(outputs["output_states_2"]),
        ),
    )


def _load_prompt_kernel(runtime_dir: Any) -> NemotronPromptKernel | None:
    if runtime_dir.prompt_kernel is not None:
        return _load_prompt_kernel_from_npz(str(runtime_dir.prompt_kernel), str(runtime_dir.prompt_dictionary))
    if runtime_dir.source_checkpoint is not None:
        return _load_prompt_kernel_from_checkpoint(runtime_dir.source_checkpoint, str(runtime_dir.prompt_dictionary))
    return None


class DirectCppNoOrtEncoderLivePrototype:
    """Minimal live loop with direct C++ encoder chunks and ORT/native decoder-joint."""

    def __init__(
        self,
        *,
        model_path: Path,
        artifact_path: Path,
        extension_build_dir: Path,
        weight_mode: str,
        decoder_providers: list[str] | None = None,
        native_decoder_joint_artifact_dir: Path | None = None,
        native_decoder_joint_return_mode: str = "argmax",
    ) -> None:
        _apply_nemotron_torch_thread_env()
        self.memory_after_start = _memory_status_mb()
        self.runtime_dir = validate_nemotron_runtime_dir(model_path)
        self.streaming = NemotronStreamingConfig.from_manifest(self.runtime_dir)
        self.config = json.loads(self.runtime_dir.adapter_config.read_text(encoding="utf-8"))
        self.sample_rate, self.window_stride = _read_runtime_audio_contract(self.runtime_dir)
        self.vocab, self.blank_idx = _load_vocab(self.runtime_dir.vocab)
        self.decoder_joint_session: Any | None = None
        self.decoder_joint_step: Any | None = None
        self.decoder_joint_mode = "ort"
        ext = _load_cpp_extension(extension_build_dir)
        if native_decoder_joint_artifact_dir is not None:
            self.decoder_joint_step = ext.DirectDecoderJointStep(str(native_decoder_joint_artifact_dir))
            self.native_decoder_joint_return_mode = native_decoder_joint_return_mode
            self.decoder_state_shape = _create_decoder_state_from_shapes(
                int(self.decoder_joint_step.info()["hidden_size"]),
                2,
            )
            self.decoder_joint_mode = "native"
        else:
            self.native_decoder_joint_return_mode = "full_logits"
            import onnxruntime as ort

            self.decoder_joint_session = ort.InferenceSession(
                str(self.runtime_dir.decoder_joint_model),
                sess_options=_make_nemotron_ort_session_options_from_env(),
                providers=decoder_providers or ["CPUExecutionProvider"],
            )
            self.decoder_state_shape = _create_decoder_state(self.decoder_joint_session)
        self.memory_after_decoder = _memory_status_mb()
        self.prompt_kernel = _load_prompt_kernel(self.runtime_dir)
        self.prompt_weight1_encoded_torch: torch.Tensor | None = None
        self.prompt_bias1_with_prompt_torch: torch.Tensor | None = None
        self.prompt_weight2_torch: torch.Tensor | None = None
        self.prompt_bias2_torch: torch.Tensor | None = None
        if self.prompt_kernel is not None:
            self.prompt_weight1_encoded_torch = torch.from_numpy(
                self.prompt_kernel.weight1[:, : self.prompt_kernel.enc_hidden].T.copy()
            )
            self.prompt_bias1_with_prompt_torch = torch.from_numpy(
                (
                    self.prompt_kernel.bias1
                    + self.prompt_kernel.weight1[:, self.prompt_kernel.enc_hidden + self.prompt_kernel.prompt_id]
                ).copy()
            )
            self.prompt_weight2_torch = torch.from_numpy(self.prompt_kernel.weight2.T.copy())
            self.prompt_bias2_torch = torch.from_numpy(self.prompt_kernel.bias2.copy())
        features_size = int(self.config.get("features_size", 128))
        self.feature_buffer = _StreamingFeatureBuffer(
            preprocessor=_StandaloneNemoLogMelPreprocessor(features_size=features_size, sample_rate=self.sample_rate),
            sample_rate=self.sample_rate,
            window_stride=self.window_stride,
            features_size=features_size,
            buffer_size_in_secs=(self.streaming.chunk_size[-1] + self.streaming.pre_encode_cache_size[-1])
            * self.window_stride,
            chunk_size_in_secs=self.streaming.chunk_size[-1] * self.window_stride,
        )
        self.direct_encoder = ext.DirectMixedEncoderStreamingSession(str(artifact_path), weight_mode)
        self.weight_mode = weight_mode
        self.memory_after_direct_encoder = _memory_status_mb()

    def _apply_prompt_conditioning_to_valid_frames(
        self,
        encoded: np.ndarray,
        encoded_lengths: np.ndarray,
    ) -> np.ndarray:
        valid_frames = max(0, int(np.max(encoded_lengths, initial=0)))
        encoded = encoded[:, :valid_frames, :]
        kernel = self.prompt_kernel
        if kernel is None:
            return encoded
        if encoded.ndim != 3 or encoded.shape[2] != kernel.enc_hidden:
            raise RuntimeError(f"unexpected Nemotron encoder output shape before prompt conditioning: {encoded.shape}")
        if (
            self.prompt_weight1_encoded_torch is not None
            and self.prompt_bias1_with_prompt_torch is not None
            and self.prompt_weight2_torch is not None
            and self.prompt_bias2_torch is not None
        ):
            encoded_torch = torch.from_numpy(encoded.astype(np.float32, copy=False))
            hidden_torch = torch.matmul(encoded_torch, self.prompt_weight1_encoded_torch)
            hidden_torch = hidden_torch + self.prompt_bias1_with_prompt_torch
            hidden_torch = torch.relu(hidden_torch)
            output_torch = torch.matmul(hidden_torch, self.prompt_weight2_torch)
            output_torch = output_torch + self.prompt_bias2_torch
            return output_torch.numpy()
        batch_size, time_steps, _ = encoded.shape
        prompt = np.zeros((batch_size, time_steps, kernel.num_prompts), dtype=np.float32)
        prompt[:, :, kernel.prompt_id] = 1.0
        concat = np.concatenate((encoded.astype(np.float32, copy=False), prompt), axis=2)
        hidden = np.matmul(concat, kernel.weight1.T) + kernel.bias1
        np.maximum(hidden, 0.0, out=hidden)
        return np.matmul(hidden, kernel.weight2.T) + kernel.bias2

    def _run_direct_encoder(self, *, features: np.ndarray) -> dict[str, Any]:
        raw_outputs = self.direct_encoder.run(features)
        return {name: np.asarray(raw_outputs[name]) for name in _OUTPUT_NAMES} | {
            "is_first_chunk": bool(raw_outputs["is_first_chunk"]),
            "encoder_ms": float(raw_outputs["encoder_ms"]),
        }

    def recognize(self, audio_path: Path) -> dict[str, Any]:
        audio, audio_seconds = _load_pcm_wav_with_duration(audio_path, sample_rate=self.sample_rate)
        chunk_samples = self.feature_buffer.chunk_size_samples
        self.direct_encoder.reset()
        state = (
            np.array(self.decoder_state_shape[0], copy=True),
            np.array(self.decoder_state_shape[1], copy=True),
        )
        decoder_inputs = _NemotronDecoderStepInputs() if self.decoder_joint_mode == "ort" else None
        pending = audio
        frame_offset = 0
        tokens: list[int] = []
        timestamps: list[int] = []
        observations: list[dict[str, Any]] = []
        first_partial_seconds: float | None = None
        running_text = ""
        started = time.perf_counter()
        chunk_index = 0
        while pending.size > 0:
            if pending.size >= chunk_samples:
                chunk = pending[:chunk_samples]
                pending = pending[chunk_samples:]
            else:
                chunk = np.pad(pending, (0, chunk_samples - pending.size))
                pending = np.array([], dtype=np.float32)
            self.feature_buffer.update(chunk)
            features = self.feature_buffer.get_feature_buffer()
            chunk_index += 1
            encoded_result = self._run_direct_encoder(features=features)
            is_first_chunk = bool(encoded_result["is_first_chunk"])
            encoder_seconds = float(encoded_result["encoder_ms"]) / 1000.0
            encoded = encoded_result["outputs"]
            encoded_lengths = encoded_result["encoded_lengths"]
            prompt_started = time.perf_counter()
            prompt_encoded = self._apply_prompt_conditioning_to_valid_frames(
                encoded.transpose(0, 2, 1),
                encoded_lengths,
            )
            prompt_seconds = time.perf_counter() - prompt_started
            tokens_before_chunk = len(tokens)
            decoder_joint_calls = 0
            decoder_joint_seconds = 0.0
            for local_t in range(int(encoded_lengths[0])):
                if self.decoder_joint_step is not None:
                    self.decoder_joint_step.clear_enc_proj_cache()
                emitted = 0
                while True:
                    decoder_started = time.perf_counter()
                    if self.decoder_joint_mode == "native":
                        if self.native_decoder_joint_return_mode == "argmax":
                            token, _top_logit, next_state = _decode_step_native_argmax(
                                self.decoder_joint_step,
                                blank_idx=self.blank_idx,
                                prev_tokens=tokens,
                                prev_state=state,
                                encoder_out=prompt_encoded[0, local_t],
                            )
                        else:
                            logits, next_state = _decode_step_native_full_logits(
                                self.decoder_joint_step,
                                blank_idx=self.blank_idx,
                                prev_tokens=tokens,
                                prev_state=state,
                                encoder_out=prompt_encoded[0, local_t],
                            )
                            token = int(logits.argmax())
                    else:
                        logits, next_state = _decode_step_ort(
                            self.decoder_joint_session,
                            blank_idx=self.blank_idx,
                            prev_tokens=tokens,
                            prev_state=state,
                            encoder_out=prompt_encoded[0, local_t],
                            decoder_inputs=decoder_inputs,
                        )
                        token = int(logits.argmax())
                    decoder_joint_seconds += time.perf_counter() - decoder_started
                    decoder_joint_calls += 1
                    if token == self.blank_idx:
                        break
                    state = next_state
                    tokens.append(token)
                    timestamps.append(frame_offset + local_t)
                    emitted += 1
                    if emitted >= int(self.config.get("max_tokens_per_step", 10)):
                        break
            frame_offset += int(encoded_lengths[0])
            text = _decode_tokens(self.vocab, tokens)
            if first_partial_seconds is None and text:
                first_partial_seconds = time.perf_counter() - started
            running_text = text
            observations.append(
                {
                    "model_chunk_index": chunk_index,
                    "is_first_chunk": is_first_chunk,
                    "encoder_wall_seconds": encoder_seconds,
                    "encoded_lengths": tuple(int(value) for value in encoded_lengths.reshape(-1)),
                    "prompt_conditioning_wall_seconds": prompt_seconds,
                    "decoder_joint_calls": decoder_joint_calls,
                    "decoder_joint_wall_seconds": decoder_joint_seconds,
                    "new_tokens": len(tokens) - tokens_before_chunk,
                    "cumulative_tokens": len(tokens),
                    "rendered_text_chars": len(running_text),
                }
            )
        wall_seconds = time.perf_counter() - started
        return {
            "transcript": running_text,
            "audio_seconds": audio_seconds,
            "wall_seconds": wall_seconds,
            "rtf": wall_seconds / audio_seconds if audio_seconds > 0 else None,
            "first_partial_seconds": first_partial_seconds,
            "chunk_count": chunk_index,
            "observations": observations,
            "memory_after_run": _memory_status_mb(),
        }


@dataclass(frozen=True)
class ManifestItem:
    utterance_id: str
    audio_path: Path
    transcript: str


@dataclass(frozen=True)
class NoOrtLiveEvalResult:
    utterance_id: str
    mode: str
    decoder_joint_mode: str
    audio_path: str
    reference: str
    hypothesis: str
    normalized_reference: str
    normalized_hypothesis: str
    wer: float
    cer: float
    audio_seconds: float
    wall_seconds: float
    rtf: float | None
    first_partial_seconds: float | None
    chunk_count: int
    encoder_seconds_total: float
    encoder_seconds_mean: float | None
    encoder_seconds_max: float | None
    first_chunk_seconds: float | None
    steady_chunk_seconds_mean: float | None
    prompt_conditioning_seconds_total: float
    decoder_joint_seconds_total: float
    decoder_joint_calls: int
    memory_after_start: dict[str, float | None]
    memory_after_decoder: dict[str, float | None]
    memory_after_direct_encoder: dict[str, float | None]
    memory_after_run: dict[str, float | None]
    notes: list[str]
    observations: list[dict[str, Any]]


def _load_manifest(path: Path) -> list[ManifestItem]:
    base = path.parent
    items: list[ManifestItem] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            audio_path = Path(payload["audio_path"])
            if not audio_path.is_absolute():
                audio_path = base / audio_path
            items.append(
                ManifestItem(
                    utterance_id=str(payload.get("utterance_id") or audio_path.stem),
                    audio_path=audio_path,
                    transcript=str(payload["transcript"]),
                )
            )
    return items


def _run_one(
    *,
    item: ManifestItem,
    model_path: Path,
    artifact_path: Path,
    extension_build_dir: Path,
    mode: str,
    native_decoder_joint_artifact_dir: Path | None = None,
    native_decoder_joint_return_mode: str = "argmax",
) -> NoOrtLiveEvalResult:
    prototype = DirectCppNoOrtEncoderLivePrototype(
        model_path=model_path,
        artifact_path=artifact_path,
        extension_build_dir=extension_build_dir,
        weight_mode=mode,
        native_decoder_joint_artifact_dir=native_decoder_joint_artifact_dir,
        native_decoder_joint_return_mode=native_decoder_joint_return_mode,
    )
    run = prototype.recognize(item.audio_path)
    hypothesis = str(run["transcript"])
    wer, cer = _wer_cer(item.transcript, hypothesis)
    observations = list(run["observations"])
    encoder_seconds = [float(obs["encoder_wall_seconds"]) for obs in observations]
    steady_seconds = [float(obs["encoder_wall_seconds"]) for obs in observations if not bool(obs["is_first_chunk"])]
    return NoOrtLiveEvalResult(
        utterance_id=item.utterance_id,
        mode=mode,
        decoder_joint_mode=prototype.decoder_joint_mode,
        audio_path=str(item.audio_path),
        reference=item.transcript,
        hypothesis=hypothesis,
        normalized_reference=_normalize_for_error_rate(item.transcript),
        normalized_hypothesis=_normalize_for_error_rate(hypothesis),
        wer=wer,
        cer=cer,
        audio_seconds=float(run["audio_seconds"]),
        wall_seconds=float(run["wall_seconds"]),
        rtf=run["rtf"],
        first_partial_seconds=run["first_partial_seconds"],
        chunk_count=int(run["chunk_count"]),
        encoder_seconds_total=sum(encoder_seconds),
        encoder_seconds_mean=(sum(encoder_seconds) / len(encoder_seconds) if encoder_seconds else None),
        encoder_seconds_max=(max(encoder_seconds) if encoder_seconds else None),
        first_chunk_seconds=(encoder_seconds[0] if encoder_seconds else None),
        steady_chunk_seconds_mean=(sum(steady_seconds) / len(steady_seconds) if steady_seconds else None),
        prompt_conditioning_seconds_total=sum(float(obs["prompt_conditioning_wall_seconds"]) for obs in observations),
        decoder_joint_seconds_total=sum(float(obs["decoder_joint_wall_seconds"]) for obs in observations),
        decoder_joint_calls=sum(int(obs["decoder_joint_calls"]) for obs in observations),
        memory_after_start=prototype.memory_after_start,
        memory_after_decoder=prototype.memory_after_decoder,
        memory_after_direct_encoder=prototype.memory_after_direct_encoder,
        memory_after_run=run["memory_after_run"],
        notes=[
            "no ORT encoder sessions are constructed by this prototype",
            (
                "decoder/joint runs via native C++ artifact"
                if prototype.decoder_joint_mode == "native"
                else "decoder/joint remains ONNX Runtime CPUExecutionProvider"
            ),
            "direct step0 uses newest 33 frames from the 41-frame live feature buffer",
            "direct C++ streaming encoder owns cache tensors and does not return cache tensors to Python",
        ],
        observations=observations,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(os.environ.get("PARAKEET_TEST_NEMOTRON_MODEL_PATH", ".tmp/nemotron-dual-export-fresh")),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("tests/fixtures/librispeech_dummy_eval_manifest.jsonl"),
    )
    parser.add_argument(
        "--artifact-path",
        type=Path,
        default=Path(".tmp/nemotron-cpp-int4-graph-plan/artifact"),
    )
    parser.add_argument(
        "--extension-build-dir",
        type=Path,
        default=Path(".tmp/nemotron-int4-mixed-release-extension-build"),
    )
    parser.add_argument(
        "--native-decoder-joint-artifact-dir",
        type=Path,
        help=(
            "Optional no-ORT decoder/joint artifact dir exported by tools/export_nemotron_decoder_joint_cpp_artifact.py"
        ),
    )
    parser.add_argument(
        "--native-decoder-joint-return-mode",
        default="argmax",
        choices=("argmax", "full_logits"),
        help="Whether the native decoder/joint returns only argmax or the full logits array.",
    )
    parser.add_argument(
        "--mode",
        default="ffn1_s4_ffn2_fp32",
        choices=(
            "ffn_predequant",
            "ffn1_s4_ffn2_fp32",
            "ffn1_s4_ffn2_fp32_attn_kvout_predequant",
            "ffn1_s4_ffn2_fp32_attn_qkvout_predequant",
            "ffn1_s4_ffn2_fp32_attn_qkvout_predequant_conv_fp16_storage",
            "ffn1_s4_ffn2_fp32_attn_qkvout_predequant_conv_fp16_storage_kvfused",
            "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant",
            "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant_conv_fp16_storage",
            "ffn1_s4_ffn2_fp32_attn_qkvout_q4fused",
        ),
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    items = _load_manifest(args.manifest)
    results = [
        _run_one(
            item=item,
            model_path=args.model_path,
            artifact_path=args.artifact_path,
            extension_build_dir=args.extension_build_dir,
            mode=args.mode,
            native_decoder_joint_artifact_dir=args.native_decoder_joint_artifact_dir,
            native_decoder_joint_return_mode=args.native_decoder_joint_return_mode,
        )
        for item in items
    ]
    payload = {
        "model_path": str(args.model_path),
        "manifest": str(args.manifest),
        "artifact_path": str(args.artifact_path),
        "extension_build_dir": str(args.extension_build_dir),
        "mode": args.mode,
        "native_decoder_joint_artifact_dir": (
            str(args.native_decoder_joint_artifact_dir) if args.native_decoder_joint_artifact_dir is not None else None
        ),
        "native_decoder_joint_return_mode": args.native_decoder_joint_return_mode,
        "results": [asdict(result) for result in results],
    }
    text = json.dumps(payload, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
