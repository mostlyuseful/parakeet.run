from __future__ import annotations

import gc
import json
import os
import re
import tarfile
import wave
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import as_file, files
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from parakeet_run.config import ResolvedRuntimeConfig
from parakeet_run.errors import ModelInputError
from parakeet_run.nemotron_model import NemotronRuntimeDir, validate_nemotron_runtime_dir

NEMOTRON_TORCH_NUM_THREADS_ENV = "PARAKEET_NEMOTRON_TORCH_NUM_THREADS"
NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV = "PARAKEET_NEMOTRON_TORCH_NUM_INTEROP_THREADS"
NEMOTRON_ORT_INTRA_OP_THREADS_ENV = "PARAKEET_NEMOTRON_ORT_INTRA_OP_THREADS"
NEMOTRON_ORT_INTER_OP_THREADS_ENV = "PARAKEET_NEMOTRON_ORT_INTER_OP_THREADS"
NEMOTRON_ORT_EXECUTION_MODE_ENV = "PARAKEET_NEMOTRON_ORT_EXECUTION_MODE"
NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV = "PARAKEET_NEMOTRON_ORT_GRAPH_OPTIMIZATION"
NEMOTRON_ORT_MEM_PATTERN_ENV = "PARAKEET_NEMOTRON_ORT_MEM_PATTERN"
NEMOTRON_ORT_CPU_MEM_ARENA_ENV = "PARAKEET_NEMOTRON_ORT_CPU_MEM_ARENA"
NEMOTRON_ORT_DISABLE_PREPACKING_ENV = "PARAKEET_NEMOTRON_ORT_DISABLE_PREPACKING"
_NEMOTRON_TORCH_THREAD_ENV_APPLIED: tuple[int | None, int | None] | None = None
_PROMPT_CONDITIONING_ORT_INPUT = "encoded"
_PROMPT_CONDITIONING_ORT_OUTPUT = "prompt_encoded"
_NEMOTRON_LANGUAGE_TAG_RE = re.compile(r"\s*<[a-z]{2,3}(?:-[A-Za-z]{2,8})?>\s*")
torch: ModuleType | None = None


def _require_nemotron_torch() -> ModuleType:
    global torch
    if torch is None:
        from parakeet_run.optional_deps import require_torch

        torch = require_torch(purpose="Nemotron runtime")
    return torch


@dataclass(frozen=True)
class _NemotronTorchThreadEnvConfig:
    num_threads: int | None = None
    num_interop_threads: int | None = None


@dataclass(frozen=True)
class _NemotronOrtEnvConfig:
    intra_op_num_threads: int | None = None
    inter_op_num_threads: int | None = None
    execution_mode: str | None = None
    graph_optimization: str | None = None
    mem_pattern: bool | None = None
    cpu_mem_arena: bool | None = None
    disable_prepacking: bool | None = None

    @property
    def enabled(self) -> bool:
        return any(value is not None for value in self.__dict__.values())


@dataclass(frozen=True)
class NemotronStreamingConfig:
    chunk_size: tuple[int, ...]
    shift_size: tuple[int, ...]
    last_channel_cache_size: int
    valid_out_len: int
    pre_encode_cache_size: tuple[int, ...]
    drop_extra_pre_encoded: int
    initial_cache_len_values: tuple[int, ...]

    @classmethod
    def from_manifest(cls, runtime_dir: NemotronRuntimeDir) -> "NemotronStreamingConfig":
        payload = json.loads(runtime_dir.manifest.read_text(encoding="utf-8"))
        streaming = payload.get("streaming")
        if not isinstance(streaming, dict):
            raise ModelInputError(
                f"Nemotron runtime manifest is missing streaming metadata: {runtime_dir.manifest}. "
                "Re-export with --cache-support."
            )

        def _int_tuple(key: str) -> tuple[int, ...]:
            value = streaming.get(key)
            if not isinstance(value, list) or not all(isinstance(item, int) for item in value):
                raise ModelInputError(f"invalid Nemotron streaming metadata {key} in {runtime_dir.manifest}")
            return tuple(value)

        def _int_value(key: str) -> int:
            value = streaming.get(key)
            if not isinstance(value, int):
                raise ModelInputError(f"invalid Nemotron streaming metadata {key} in {runtime_dir.manifest}")
            return value

        return cls(
            chunk_size=_int_tuple("chunk_size"),
            shift_size=_int_tuple("shift_size"),
            last_channel_cache_size=_int_value("last_channel_cache_size"),
            valid_out_len=_int_value("valid_out_len"),
            pre_encode_cache_size=_int_tuple("pre_encode_cache_size"),
            drop_extra_pre_encoded=_int_value("drop_extra_pre_encoded"),
            initial_cache_len_values=_int_tuple("initial_cache_len_values"),
        )


@dataclass(frozen=True)
class NemotronPromptKernel:
    prompt_id: int
    num_prompts: int
    enc_hidden: int
    weight1: np.ndarray
    bias1: np.ndarray
    weight2: np.ndarray
    bias2: np.ndarray


class _NemotronPromptConditioningOrt:
    def __init__(self, *, kernel: NemotronPromptKernel) -> None:
        try:
            import onnx
            import onnx.helper as oh
            import onnx.numpy_helper as onh
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("optional onnx/onnxruntime prompt-conditioning graph support is unavailable") from exc

        weight1_encoded = kernel.weight1[:, : kernel.enc_hidden].T.astype(np.float32, copy=False)
        bias1_with_prompt = kernel.bias1.astype(np.float32, copy=True)
        bias1_with_prompt += kernel.weight1[:, kernel.enc_hidden + kernel.prompt_id]
        weight2 = kernel.weight2.T.astype(np.float32, copy=False)
        graph = oh.make_graph(
            [
                oh.make_node("MatMul", [_PROMPT_CONDITIONING_ORT_INPUT, "weight1_encoded"], ["hidden_linear"]),
                oh.make_node("Add", ["hidden_linear", "bias1_with_prompt"], ["hidden_biased"]),
                oh.make_node("Relu", ["hidden_biased"], ["hidden"]),
                oh.make_node("MatMul", ["hidden", "weight2"], ["output_linear"]),
                oh.make_node("Add", ["output_linear", "bias2"], [_PROMPT_CONDITIONING_ORT_OUTPUT]),
            ],
            "nemotron_prompt_conditioning",
            [
                oh.make_tensor_value_info(
                    _PROMPT_CONDITIONING_ORT_INPUT,
                    onnx.TensorProto.FLOAT,
                    [1, "time", kernel.enc_hidden],
                )
            ],
            [
                oh.make_tensor_value_info(
                    _PROMPT_CONDITIONING_ORT_OUTPUT,
                    onnx.TensorProto.FLOAT,
                    [1, "time", kernel.enc_hidden],
                )
            ],
            initializer=[
                onh.from_array(weight1_encoded, name="weight1_encoded"),
                onh.from_array(bias1_with_prompt, name="bias1_with_prompt"),
                onh.from_array(weight2, name="weight2"),
                onh.from_array(kernel.bias2.astype(np.float32, copy=False), name="bias2"),
            ],
        )
        try:
            model = oh.make_model(graph, opset_imports=[oh.make_operatorsetid("", 17)])
            model.ir_version = 10
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                model.SerializeToString(),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeError("failed to initialize optional prompt-conditioning ORT graph") from exc

    def run(self, encoded: np.ndarray) -> np.ndarray:
        (prompt_encoded,) = self._session.run(
            [_PROMPT_CONDITIONING_ORT_OUTPUT],
            {_PROMPT_CONDITIONING_ORT_INPUT: encoded.astype(np.float32, copy=False)},
        )
        return prompt_encoded


class _NemotronDecoderStepInputs:
    def __init__(self) -> None:
        self.encoder_outputs: np.ndarray | None = None
        self.targets = np.empty((1, 1), dtype=np.int32)
        self.target_length = np.empty((1,), dtype=np.int32)

    def feeds(
        self,
        *,
        blank_idx: int,
        prev_tokens: list[int],
        prev_state: Any,
        encoder_out: np.ndarray,
    ) -> dict[str, np.ndarray]:
        encoder_out = encoder_out.astype(np.float32, copy=False)
        expected_shape = (1, int(encoder_out.shape[0]), 1)
        if self.encoder_outputs is None or self.encoder_outputs.shape != expected_shape:
            self.encoder_outputs = np.empty(expected_shape, dtype=np.float32)
        self.encoder_outputs[0, :, 0] = encoder_out
        self.targets[0, 0] = prev_tokens[-1] if prev_tokens else blank_idx
        self.target_length[0] = 1 if prev_tokens else 0
        return {
            "encoder_outputs": self.encoder_outputs,
            "targets": self.targets,
            "target_length": self.target_length,
            "input_states_1": prev_state[0],
            "input_states_2": prev_state[1],
        }


def _read_prompt_id(prompt_dictionary_path: str) -> int:
    prompt_dictionary = json.loads(Path(prompt_dictionary_path).read_text(encoding="utf-8"))
    if not isinstance(prompt_dictionary, dict) or "auto" not in prompt_dictionary:
        raise ModelInputError(
            f"Nemotron runtime directory is missing prompt_dictionary['auto']: {prompt_dictionary_path}"
        )
    return int(prompt_dictionary["auto"])


def _build_prompt_kernel(
    *,
    prompt_id: int,
    weight1: np.ndarray,
    bias1: np.ndarray,
    weight2: np.ndarray,
    bias2: np.ndarray,
    source: str,
) -> NemotronPromptKernel:
    weight1 = weight1.astype(np.float32, copy=False)
    bias1 = bias1.astype(np.float32, copy=False)
    weight2 = weight2.astype(np.float32, copy=False)
    bias2 = bias2.astype(np.float32, copy=False)
    enc_hidden = int(weight2.shape[0])
    num_prompts = int(weight1.shape[1] - enc_hidden)
    if num_prompts <= 0:
        raise ModelInputError(f"invalid Nemotron prompt kernel dimensions in {source}")
    return NemotronPromptKernel(
        prompt_id=prompt_id,
        num_prompts=num_prompts,
        enc_hidden=enc_hidden,
        weight1=weight1,
        bias1=bias1,
        weight2=weight2,
        bias2=bias2,
    )


@lru_cache(maxsize=4)
def _load_prompt_kernel_from_npz(prompt_kernel_path: str, prompt_dictionary_path: str) -> NemotronPromptKernel:
    path = Path(prompt_kernel_path)
    if not path.is_file():
        raise ModelInputError(f"Nemotron prompt kernel file does not exist: {path}")
    with np.load(path) as data:
        return _build_prompt_kernel(
            prompt_id=_read_prompt_id(prompt_dictionary_path),
            weight1=data["weight1"],
            bias1=data["bias1"],
            weight2=data["weight2"],
            bias2=data["bias2"],
            source=str(path),
        )


@lru_cache(maxsize=4)
def _load_prompt_kernel_from_checkpoint(source_checkpoint: str, prompt_dictionary_path: str) -> NemotronPromptKernel:
    checkpoint_path = Path(source_checkpoint)
    if not checkpoint_path.is_file():
        raise ModelInputError(f"Nemotron source checkpoint from runtime manifest does not exist: {checkpoint_path}")
    with tarfile.open(checkpoint_path, "r") as archive:
        checkpoint_member = archive.extractfile("model_weights.ckpt")
        if checkpoint_member is None:
            raise ModelInputError(f"Nemotron checkpoint is missing model_weights.ckpt: {checkpoint_path}")
        torch = _require_nemotron_torch()
        state = torch.load(checkpoint_member, map_location="cpu")
    return _build_prompt_kernel(
        prompt_id=_read_prompt_id(prompt_dictionary_path),
        weight1=state["prompt_kernel.0.weight"].detach().cpu().numpy(),
        bias1=state["prompt_kernel.0.bias"].detach().cpu().numpy(),
        weight2=state["prompt_kernel.2.weight"].detach().cpu().numpy(),
        bias2=state["prompt_kernel.2.bias"].detach().cpu().numpy(),
        source=str(checkpoint_path),
    )


def _read_runtime_audio_contract(runtime_dir: NemotronRuntimeDir) -> tuple[int, float]:
    try:
        import yaml
    except ImportError:
        return 16_000, 0.01
    payload = yaml.safe_load(runtime_dir.model_config.read_text(encoding="utf-8")) or {}
    sample_rate = int(payload.get("sample_rate", 16_000))
    preprocessor = payload.get("preprocessor") or {}
    window_stride = float(preprocessor.get("window_stride", 0.01))
    return sample_rate, window_stride


def _read_positive_int_env(name: str) -> int | None:
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value == "":
        return None
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ModelInputError(f"{name} must be a positive integer, got {raw_value!r}") from exc
    if value < 1:
        raise ModelInputError(f"{name} must be a positive integer, got {raw_value!r}")
    return value


def _read_bool_env(name: str) -> bool | None:
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value == "":
        return None
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ModelInputError(f"{name} must be a boolean value (on/off), got {raw_value!r}")


def _read_choice_env(name: str, choices: set[str]) -> str | None:
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value == "":
        return None
    normalized = raw_value.strip().lower()
    if normalized not in choices:
        rendered = ", ".join(sorted(choices))
        raise ModelInputError(f"{name} must be one of {rendered}, got {raw_value!r}")
    return normalized


def _read_nemotron_ort_env() -> _NemotronOrtEnvConfig:
    return _NemotronOrtEnvConfig(
        intra_op_num_threads=_read_positive_int_env(NEMOTRON_ORT_INTRA_OP_THREADS_ENV),
        inter_op_num_threads=_read_positive_int_env(NEMOTRON_ORT_INTER_OP_THREADS_ENV),
        execution_mode=_read_choice_env(NEMOTRON_ORT_EXECUTION_MODE_ENV, {"sequential", "parallel"}),
        graph_optimization=_read_choice_env(
            NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV,
            {"disable", "basic", "extended", "all"},
        ),
        mem_pattern=_read_bool_env(NEMOTRON_ORT_MEM_PATTERN_ENV),
        cpu_mem_arena=_read_bool_env(NEMOTRON_ORT_CPU_MEM_ARENA_ENV),
        disable_prepacking=_read_bool_env(NEMOTRON_ORT_DISABLE_PREPACKING_ENV),
    )


def _make_nemotron_ort_session_options(runtime_config: ResolvedRuntimeConfig | None = None):
    if runtime_config is None:
        config = _read_nemotron_ort_env()
    else:
        config = _NemotronOrtEnvConfig(
            intra_op_num_threads=runtime_config.nemotron_ort_intra_op_threads,
            inter_op_num_threads=runtime_config.nemotron_ort_inter_op_threads,
            execution_mode=runtime_config.nemotron_ort_execution_mode,
            graph_optimization=runtime_config.nemotron_ort_graph_optimization,
        )
    if not config.enabled:
        return None
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - import failure is environment-specific
        raise ModelInputError("onnxruntime is required for Nemotron ORT session option env vars") from exc
    options = ort.SessionOptions()
    if config.intra_op_num_threads is not None:
        options.intra_op_num_threads = config.intra_op_num_threads
    if config.inter_op_num_threads is not None:
        options.inter_op_num_threads = config.inter_op_num_threads
    if config.execution_mode == "sequential":
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    elif config.execution_mode == "parallel":
        options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
    if config.graph_optimization is not None:
        options.graph_optimization_level = {
            "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
        }[config.graph_optimization]
    if config.mem_pattern is not None:
        options.enable_mem_pattern = config.mem_pattern
    if config.cpu_mem_arena is not None:
        options.enable_cpu_mem_arena = config.cpu_mem_arena
    if config.disable_prepacking is not None:
        options.add_session_config_entry("session.disable_prepacking", "1" if config.disable_prepacking else "0")
    return options


def _read_nemotron_torch_thread_env() -> _NemotronTorchThreadEnvConfig:
    return _NemotronTorchThreadEnvConfig(
        num_threads=_read_positive_int_env(NEMOTRON_TORCH_NUM_THREADS_ENV),
        num_interop_threads=_read_positive_int_env(NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV),
    )


def _apply_nemotron_torch_thread_config(
    runtime_config: ResolvedRuntimeConfig | None = None,
) -> _NemotronTorchThreadEnvConfig:
    """Apply opt-in torch thread caps for Nemotron runtime work.

    PyTorch inter-op threads can be configured only once per process. Keep this helper
    idempotent for repeated Nemotron session construction with the same environment.
    """

    global _NEMOTRON_TORCH_THREAD_ENV_APPLIED
    config = (
        _read_nemotron_torch_thread_env()
        if runtime_config is None
        else _NemotronTorchThreadEnvConfig(
            num_threads=runtime_config.nemotron_torch_num_threads,
            num_interop_threads=runtime_config.nemotron_torch_num_interop_threads,
        )
    )
    applied = (config.num_threads, config.num_interop_threads)
    if applied == (None, None):
        return config
    if _NEMOTRON_TORCH_THREAD_ENV_APPLIED == applied:
        return config
    if _NEMOTRON_TORCH_THREAD_ENV_APPLIED is not None and _NEMOTRON_TORCH_THREAD_ENV_APPLIED != applied:
        raise ModelInputError(
            "Nemotron torch thread environment changed after it was already applied: "
            f"previous={_NEMOTRON_TORCH_THREAD_ENV_APPLIED} current={applied}. "
            "Set thread env vars once before starting the process."
        )
    torch = _require_nemotron_torch()
    try:
        if config.num_threads is not None:
            torch.set_num_threads(config.num_threads)
        if config.num_interop_threads is not None:
            torch.set_num_interop_threads(config.num_interop_threads)
    except RuntimeError as exc:
        raise ModelInputError(
            "failed to apply Nemotron torch thread environment; set "
            f"{NEMOTRON_TORCH_NUM_THREADS_ENV}/{NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV} before starting the process"
        ) from exc
    _NEMOTRON_TORCH_THREAD_ENV_APPLIED = applied
    return config


class _StandaloneNemoLogMelPreprocessor:
    _n_fft = 512
    _win_length = 400
    _hop_length = 160
    _preemph = 0.97
    _log_zero_guard_value = float(2**-24)

    def __init__(self, *, features_size: int, sample_rate: int):
        del sample_rate
        import onnx_asr.preprocessors

        self._torch = _require_nemotron_torch()
        self._window = self._torch.hann_window(self._win_length, periodic=False, dtype=self._torch.float32)
        bank_name = f"nemo{features_size}"
        with (
            as_file(files(onnx_asr.preprocessors).joinpath("data").joinpath("fbanks.npz")) as file,
            np.load(file) as data,
        ):
            fb = data[bank_name]
        self._fb = self._torch.tensor(fb.T, dtype=self._torch.float32).unsqueeze(0)

    def __call__(self, waveforms: np.ndarray, waveforms_lens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = self._torch
        x = torch.from_numpy(waveforms.astype(np.float32, copy=False))
        seq_len_time = torch.from_numpy(waveforms_lens.astype(np.int64, copy=False))
        seq_len = torch.div(seq_len_time, self._hop_length, rounding_mode="floor")
        if self._preemph is not None:
            timemask = torch.arange(x.shape[1]).unsqueeze(0) < seq_len_time.unsqueeze(1)
            x = torch.cat((x[:, 0].unsqueeze(1), x[:, 1:] - self._preemph * x[:, :-1]), dim=1)
            x = x.masked_fill(~timemask, 0.0)
        with torch.amp.autocast("cpu", enabled=False):
            x = torch.stft(
                x,
                n_fft=self._n_fft,
                hop_length=self._hop_length,
                win_length=self._win_length,
                center=True,
                window=self._window,
                return_complex=True,
                pad_mode="constant",
            )
        x = torch.view_as_real(x)
        x = torch.sqrt(x.pow(2).sum(-1))
        x = x.pow(2.0)
        with torch.amp.autocast("cpu", enabled=False):
            x = torch.matmul(self._fb.to(x.dtype), x)
        x = torch.log(x + self._log_zero_guard_value)
        max_len = x.size(-1)
        mask = torch.arange(max_len).repeat(x.size(0), 1) >= seq_len.unsqueeze(1)
        x = x.masked_fill(mask.unsqueeze(1), 0.0)
        return x.numpy(), seq_len.numpy()


class _StreamingFeatureBuffer:
    def __init__(
        self,
        *,
        preprocessor: Any,
        sample_rate: int,
        window_stride: float,
        features_size: int,
        buffer_size_in_secs: float,
        chunk_size_in_secs: float,
    ) -> None:
        self._preprocessor = preprocessor
        self._sample_rate = sample_rate
        self._window_stride = window_stride
        self._features_size = features_size
        self._chunk_size_samples = int(round(chunk_size_in_secs * sample_rate))
        self._look_back_samples = int(round(window_stride * sample_rate))
        # Feature extraction only consumes the current audio chunk plus one stride of look-back
        # samples. Keep that exact rolling window instead of shifting the full encoder feature-cache
        # duration through the audio sample buffer on every live chunk.
        self._sample_buffer = np.zeros(self._look_back_samples + self._chunk_size_samples, dtype=np.float32)
        self._sample_lengths = np.array([self._sample_buffer.shape[0]], dtype=np.int64)
        self._feature_buffer_len = int(round(buffer_size_in_secs / window_stride))
        self._feature_chunk_len = int(round(chunk_size_in_secs / window_stride))
        self._feature_buffer = np.full((1, features_size, self._feature_buffer_len), -16.635, dtype=np.float32)

    @property
    def chunk_size_samples(self) -> int:
        return self._chunk_size_samples

    @property
    def feature_buffer_frames(self) -> int:
        return self._feature_buffer_len

    def update(self, audio: np.ndarray) -> None:
        audio = np.asarray(audio, dtype=np.float32)
        if audio.shape[0] > self._sample_buffer.shape[0]:
            raise ValueError(f"audio chunk exceeds Nemotron streaming buffer: {audio.shape[0]}")
        shift = int(audio.shape[0])
        if shift == 0:
            return
        self._sample_buffer[:-shift] = self._sample_buffer[shift:]
        self._sample_buffer[-shift:] = audio
        features, _ = self._preprocessor(self._sample_buffer[None, :], self._sample_lengths)
        if (diff := features.shape[2] - self._feature_chunk_len - 1) > 0:
            features = features[:, :, :-diff]
        self._feature_buffer[:, :, : -self._feature_chunk_len] = self._feature_buffer[:, :, self._feature_chunk_len :]
        self._feature_buffer[:, :, -self._feature_chunk_len :] = features[:, :, -self._feature_chunk_len :]

    def get_feature_buffer(self) -> np.ndarray:
        return self._feature_buffer.copy()


def _load_pcm_wav(path: Path, *, sample_rate: int) -> np.ndarray:
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2 or wav_file.getframerate() != sample_rate:
            raise ModelInputError(f"Nemotron standalone runtime requires 16-bit mono {sample_rate}Hz PCM WAV: {path}")
        pcm = wav_file.readframes(wav_file.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _normalize_nemotron_output_text(text: str) -> str:
    text = re.sub(r"([.!?])(<[^>]+>)", r"\1 \2", text)
    text = _NEMOTRON_LANGUAGE_TAG_RE.sub(" ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


class NemotronConformerStreamingRnnt:
    def __init__(
        self,
        runtime_dir: NemotronRuntimeDir,
        *,
        encoder_providers: list[str],
        decoder_providers: list[str],
        encoder_session_options: Any | None = None,
        decoder_session_options: Any | None = None,
    ):
        import onnxruntime as ort
        from onnx_asr.adapters import TextResultsAsrAdapter
        from onnx_asr.loader import Manager
        from onnx_asr.models.nemo import NemoConformerRnnt

        torch = _require_nemotron_torch()
        self._runtime_dir = runtime_dir
        self._streaming = NemotronStreamingConfig.from_manifest(runtime_dir)
        self._manager = Manager(
            providers=decoder_providers,
            preprocessor_config={
                "providers": ["CPUExecutionProvider"],
                "provider_options": None,
                "sess_options": None,
                "max_concurrent_workers": 1,
                "use_numpy_preprocessors": True,
            },
            resampler_config={
                "providers": ["CPUExecutionProvider"],
                "provider_options": None,
                "sess_options": None,
            },
        )

        outer = self

        class _Model(NemoConformerRnnt):
            def _encode(self, features, features_lens):
                return outer._encode_impl(self._encoder, features, features_lens)

            def _decode(self, prev_tokens, prev_state, encoder_out):
                return outer._decode_impl(self._decoder_joint, self._blank_idx, prev_tokens, prev_state, encoder_out)

        self._model = _Model(
            {
                "encoder": runtime_dir.encoder_model,
                "decoder_joint": runtime_dir.decoder_joint_model,
                "vocab": runtime_dir.vocab,
                "config": runtime_dir.adapter_config,
            },
            self._manager._create_preprocessor,
            self._manager.default_onnx_config,
        )
        self._adapter = TextResultsAsrAdapter(self._model, self._manager._create_resampler(16000))
        # Keep only the regular encoder session resident. The step0 encoder graph
        # is behaviorally different, so exact parity requires using it for chunk 0;
        # load it transiently on demand instead of keeping a duplicate session in RSS.
        self._encoder_session_options = encoder_session_options
        self._encoder_providers = encoder_providers
        self._encoder_session = ort.InferenceSession(
            str(runtime_dir.encoder_model), sess_options=encoder_session_options, providers=encoder_providers
        )
        self._encoder_session_step0 = None
        self._encoder_session_step0_model_path = runtime_dir.encoder_model_step0
        self._decoder_joint_session = ort.InferenceSession(
            str(runtime_dir.decoder_joint_model), sess_options=decoder_session_options, providers=decoder_providers
        )
        self._encoder_inputs = {value.name: value for value in self._encoder_session.get_inputs()}
        self._prompt_kernel = None
        self._prompt_weight1_encoded_torch = None
        self._prompt_bias1_with_prompt_torch = None
        self._prompt_weight2_torch = None
        self._prompt_bias2_torch = None
        self._prompt_conditioning_ort = None
        if runtime_dir.prompt_kernel is not None:
            self._prompt_kernel = _load_prompt_kernel_from_npz(
                str(runtime_dir.prompt_kernel),
                str(runtime_dir.prompt_dictionary),
            )
        elif runtime_dir.source_checkpoint is not None:
            self._prompt_kernel = _load_prompt_kernel_from_checkpoint(
                runtime_dir.source_checkpoint,
                str(runtime_dir.prompt_dictionary),
            )
        if self._prompt_kernel is not None:
            self._prompt_weight1_encoded_torch = torch.from_numpy(
                self._prompt_kernel.weight1[:, : self._prompt_kernel.enc_hidden].T.copy()
            )
            self._prompt_bias1_with_prompt_torch = torch.from_numpy(
                (
                    self._prompt_kernel.bias1
                    + self._prompt_kernel.weight1[:, self._prompt_kernel.enc_hidden + self._prompt_kernel.prompt_id]
                ).copy()
            )
            self._prompt_weight2_torch = torch.from_numpy(self._prompt_kernel.weight2.T.copy())
            self._prompt_bias2_torch = torch.from_numpy(self._prompt_kernel.bias2.copy())
            try:
                self._prompt_conditioning_ort = _NemotronPromptConditioningOrt(kernel=self._prompt_kernel)
            except RuntimeError:
                self._prompt_conditioning_ort = None
        self._sample_rate, self._window_stride = _read_runtime_audio_contract(runtime_dir)
        features_size = int(self._model.config.get("features_size", 128))
        self._streaming_feature_buffer = _StreamingFeatureBuffer(
            preprocessor=_StandaloneNemoLogMelPreprocessor(features_size=features_size, sample_rate=self._sample_rate),
            sample_rate=self._sample_rate,
            window_stride=self._window_stride,
            features_size=features_size,
            buffer_size_in_secs=(self._streaming.chunk_size[-1] + self._streaming.pre_encode_cache_size[-1])
            * self._window_stride,
            chunk_size_in_secs=self._streaming.chunk_size[-1] * self._window_stride,
        )

    def _new_decoder_step_inputs(self) -> _NemotronDecoderStepInputs:
        return _NemotronDecoderStepInputs()

    def _run_encoder(
        self,
        output_names: list[str],
        feeds: dict[str, np.ndarray],
        *,
        is_first_chunk: bool,
        regular_session: Any | None = None,
    ) -> list[np.ndarray]:
        """Run the exact encoder graph for a chunk without keeping step0 resident.

        The regular and encoder-step0 ONNX graphs are behaviorally different even with
        zero caches, so exact parity requires using encoder-step0 for chunk 0. To avoid
        holding two full encoder sessions in RSS, the step0 session is constructed only
        for the first chunk and released immediately after the run.
        """
        if is_first_chunk:
            test_step0_session = getattr(self, "_encoder_session_step0", None)
            if test_step0_session is not None:
                return test_step0_session.run(output_names, feeds)
            step0_model_path = getattr(self, "_encoder_session_step0_model_path", None)
            if step0_model_path is not None:
                import onnxruntime as ort

                session = ort.InferenceSession(
                    str(step0_model_path),
                    sess_options=self._encoder_session_options,
                    providers=self._encoder_providers,
                )
                try:
                    return session.run(output_names, feeds)
                finally:
                    del session
                    gc.collect()
        return (regular_session or self._encoder_session).run(output_names, feeds)

    def recognize(self, input_path: str) -> str:
        audio = _load_pcm_wav(Path(input_path), sample_rate=self._sample_rate)
        chunk_samples = self._streaming_feature_buffer.chunk_size_samples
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
        feature_buffer_length = np.array([self._streaming_feature_buffer.feature_buffer_frames], dtype=np.int64)
        pending = audio
        frame_offset = 0
        encoded_chunks: list[np.ndarray] = []
        while pending.size > 0:
            if pending.size >= chunk_samples:
                chunk = pending[:chunk_samples]
                pending = pending[chunk_samples:]
            else:
                chunk = np.pad(pending, (0, chunk_samples - pending.size))
                pending = np.array([], dtype=np.float32)
            self._streaming_feature_buffer.update(chunk)
            features = self._streaming_feature_buffer.get_feature_buffer()
            encoded, encoded_lengths, cache_last_channel, cache_last_time, cache_last_channel_len = self._run_encoder(
                [
                    "outputs",
                    "encoded_lengths",
                    "cache_last_channel_next",
                    "cache_last_time_next",
                    "cache_last_channel_next_len",
                ],
                {
                    "audio_signal": features,
                    "length": feature_buffer_length,
                    "cache_last_channel": cache_last_channel,
                    "cache_last_time": cache_last_time,
                    "cache_last_channel_len": cache_last_channel_len,
                },
                is_first_chunk=(frame_offset == 0),
            )
            valid_frames = int(encoded_lengths[0])
            if valid_frames > 0:
                encoded_chunks.append(encoded.transpose(0, 2, 1)[:, :valid_frames, :])
            frame_offset += valid_frames

        if encoded_chunks:
            encoded_all = np.concatenate(encoded_chunks, axis=1)
            encoded_lengths = np.array([encoded_all.shape[1]], dtype=np.int64)
            prompt_encoded = self._apply_offline_prompt_conditioning(encoded_all, encoded_lengths)
        else:
            prompt_encoded = np.empty((1, 0, 0), dtype=np.float32)

        state = self._model._create_state()
        blank_idx = self._model._blank_idx
        decoder_inputs = _NemotronDecoderStepInputs()
        tokens: list[int] = []
        timestamps: list[int] = []
        for frame_index in range(int(prompt_encoded.shape[1])):
            emitted_tokens = 0
            while True:
                logits, _, next_state = self._decode_impl(
                    self._decoder_joint_session,
                    blank_idx,
                    tokens,
                    state,
                    prompt_encoded[0, frame_index],
                    decoder_inputs=decoder_inputs,
                )
                token = int(logits.argmax())
                if token == blank_idx:
                    break
                state = next_state
                tokens.append(token)
                timestamps.append(frame_index)
                emitted_tokens += 1
                if emitted_tokens >= int(self._model.config.get("max_tokens_per_step", 10)):
                    break
        return _normalize_nemotron_output_text(self._model._decode_tokens(tokens, timestamps, None).text)

    def _encode_impl(
        self,
        session: Any,
        features: np.ndarray,
        features_lens: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if features.ndim != 3:
            raise RuntimeError(f"expected Nemotron features rank 3, got {features.shape}")

        batch_size = int(features.shape[0])
        total_frames = int(features.shape[2])
        chunk_frames = self._streaming.chunk_size[-1]
        shift_frames = self._streaming.shift_size[-1]
        if chunk_frames <= 0 or shift_frames <= 0:
            raise RuntimeError(f"invalid Nemotron streaming chunk config: {self._streaming}")

        cache_last_channel = np.zeros(
            (
                batch_size,
                int(self._encoder_inputs["cache_last_channel"].shape[1]),
                self._streaming.last_channel_cache_size,
                int(self._encoder_inputs["cache_last_channel"].shape[3]),
            ),
            dtype=np.float32,
        )
        cache_last_time = np.zeros(
            (
                batch_size,
                int(self._encoder_inputs["cache_last_time"].shape[1]),
                int(self._encoder_inputs["cache_last_time"].shape[2]),
                max(self._streaming.pre_encode_cache_size[-1] - 1, 0),
            ),
            dtype=np.float32,
        )
        # The exported manifest records probe-time cache-len values, but the live NeMo runtime
        # starts with a zeroed cache-length state and grows it across steps. Seed the standalone
        # runtime the same way to avoid a systematic cache-state mismatch from step 0.
        cache_last_channel_len = np.zeros((batch_size,), dtype=np.int64)

        outputs: list[np.ndarray] = []
        encoded_lengths = np.zeros((batch_size,), dtype=np.int64)
        for start in range(0, total_frames, shift_frames):
            end = min(start + chunk_frames, total_frames)
            actual_frames = end - start
            chunk = features[:, :, start:end]
            if actual_frames < chunk_frames:
                pad = np.zeros((batch_size, features.shape[1], chunk_frames - actual_frames), dtype=features.dtype)
                chunk = np.concatenate((chunk, pad), axis=2)

            (
                chunk_outputs,
                chunk_lengths,
                cache_last_channel,
                cache_last_time,
                cache_last_channel_len,
            ) = self._run_encoder(
                [
                    "outputs",
                    "encoded_lengths",
                    "cache_last_channel_next",
                    "cache_last_time_next",
                    "cache_last_channel_next_len",
                ],
                {
                    "audio_signal": chunk,
                    "length": np.full((batch_size,), actual_frames, dtype=np.int64),
                    "cache_last_channel": cache_last_channel,
                    "cache_last_time": cache_last_time,
                    "cache_last_channel_len": cache_last_channel_len,
                },
                is_first_chunk=(start == 0),
                regular_session=session,
            )
            outputs.append(chunk_outputs)
            encoded_lengths += chunk_lengths.astype(np.int64, copy=False)
            if end == total_frames:
                break

        encoded = np.concatenate(outputs, axis=2).transpose(0, 2, 1)
        if self._prompt_kernel is not None:
            encoded = self._apply_prompt_conditioning_to_valid_frames(encoded, encoded_lengths)
        return encoded, encoded_lengths

    def _apply_offline_prompt_conditioning(self, encoded: np.ndarray, encoded_lengths: np.ndarray) -> np.ndarray:
        if self._prompt_kernel is None:
            return encoded[:, : max(0, int(np.max(encoded_lengths, initial=0))), :]
        valid_encoded = encoded[:, : max(0, int(np.max(encoded_lengths, initial=0))), :]
        prompt_conditioning_ort = getattr(self, "_prompt_conditioning_ort", None)
        if prompt_conditioning_ort is not None:
            return prompt_conditioning_ort.run(valid_encoded)
        return self._apply_prompt_conditioning(valid_encoded)

    def _apply_prompt_conditioning_to_valid_frames(
        self,
        encoded: np.ndarray,
        encoded_lengths: np.ndarray,
    ) -> np.ndarray:
        if encoded_lengths.size <= 0:
            return self._apply_prompt_conditioning(encoded[:, :0, :])
        valid_frames = max(0, int(np.max(encoded_lengths)))
        return self._apply_prompt_conditioning(encoded[:, :valid_frames, :])

    def _apply_prompt_conditioning(self, encoded: np.ndarray) -> np.ndarray:
        kernel = self._prompt_kernel
        if kernel is None:
            return encoded
        if encoded.ndim != 3 or encoded.shape[2] != kernel.enc_hidden:
            raise RuntimeError(f"unexpected Nemotron encoder output shape before prompt conditioning: {encoded.shape}")
        prompt_weight1_encoded_torch = getattr(self, "_prompt_weight1_encoded_torch", None)
        prompt_bias1_with_prompt_torch = getattr(self, "_prompt_bias1_with_prompt_torch", None)
        prompt_weight2_torch = getattr(self, "_prompt_weight2_torch", None)
        prompt_bias2_torch = getattr(self, "_prompt_bias2_torch", None)
        if (
            prompt_weight1_encoded_torch is not None
            and prompt_bias1_with_prompt_torch is not None
            and prompt_weight2_torch is not None
            and prompt_bias2_torch is not None
        ):
            encoded_torch = torch.from_numpy(encoded.astype(np.float32, copy=False))
            hidden_torch = torch.matmul(encoded_torch, prompt_weight1_encoded_torch)
            hidden_torch = hidden_torch + prompt_bias1_with_prompt_torch
            hidden_torch = torch.relu(hidden_torch)
            output_torch = torch.matmul(hidden_torch, prompt_weight2_torch)
            output_torch = output_torch + prompt_bias2_torch
            return output_torch.numpy()
        batch_size, time_steps, _ = encoded.shape
        prompt = np.zeros((batch_size, time_steps, kernel.num_prompts), dtype=np.float32)
        prompt[:, :, kernel.prompt_id] = 1.0
        concat = np.concatenate((encoded.astype(np.float32, copy=False), prompt), axis=2)
        hidden = np.matmul(concat, kernel.weight1.T) + kernel.bias1
        np.maximum(hidden, 0.0, out=hidden)
        return np.matmul(hidden, kernel.weight2.T) + kernel.bias2

    @staticmethod
    def _decode_impl(
        session: Any,
        blank_idx: int,
        prev_tokens: list[int],
        prev_state: Any,
        encoder_out: np.ndarray,
        *,
        decoder_inputs: _NemotronDecoderStepInputs | None = None,
    ):
        if decoder_inputs is None:
            decoder_inputs = _NemotronDecoderStepInputs()
        outputs, state1, state2 = session.run(
            ["outputs", "output_states_1", "output_states_2"],
            decoder_inputs.feeds(
                blank_idx=blank_idx,
                prev_tokens=prev_tokens,
                prev_state=prev_state,
                encoder_out=encoder_out,
            ),
        )
        return np.squeeze(outputs), -1, (state1, state2)


def _make_nemotron_ort_session_options_from_env():
    return _make_nemotron_ort_session_options()


def _apply_nemotron_torch_thread_env() -> _NemotronTorchThreadEnvConfig:
    return _apply_nemotron_torch_thread_config()


def load_nemotron_onnx_asr_model(
    *,
    model_path: Path,
    encoder_providers: list[str],
    decoder_providers: list[str] | None = None,
    encoder_session_options: Any | None = None,
    decoder_session_options: Any | None = None,
    runtime_config: ResolvedRuntimeConfig | None = None,
):
    _apply_nemotron_torch_thread_config(runtime_config)
    if encoder_session_options is None:
        encoder_session_options = _make_nemotron_ort_session_options(runtime_config)
    if decoder_session_options is None:
        decoder_session_options = _make_nemotron_ort_session_options(runtime_config)
    runtime_dir = validate_nemotron_runtime_dir(model_path)
    if not runtime_dir.cache_support:
        raise ModelInputError(
            f"Nemotron runtime directory is not cache-aware: {runtime_dir.root}. Re-export with --cache-support."
        )
    return NemotronConformerStreamingRnnt(
        runtime_dir=runtime_dir,
        encoder_providers=encoder_providers,
        decoder_providers=decoder_providers or ["CPUExecutionProvider"],
        encoder_session_options=encoder_session_options,
        decoder_session_options=decoder_session_options,
    )
