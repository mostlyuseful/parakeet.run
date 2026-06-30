from __future__ import annotations

import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import parakeet_run.nemotron_onnx_backend as nemotron_module
from parakeet_run.errors import ModelInputError
from parakeet_run.nemotron_onnx_backend import (
    NemotronConformerStreamingRnnt,
    NemotronStreamingConfig,
    _StreamingFeatureBuffer,
)


@dataclass
class _FakeInput:
    shape: tuple[object, ...]


class _FakeTorch:
    def __init__(self) -> None:
        self.num_threads: int | None = None
        self.num_interop_threads: int | None = None

    def set_num_threads(self, value: int) -> None:
        self.num_threads = value

    def set_num_interop_threads(self, value: int) -> None:
        self.num_interop_threads = value


class _FakeOrtSessionOptions:
    def __init__(self) -> None:
        self.intra_op_num_threads: int | None = None
        self.inter_op_num_threads: int | None = None
        self.execution_mode: object | None = None
        self.graph_optimization_level: object | None = None
        self.enable_mem_pattern: bool | None = None
        self.enable_cpu_mem_arena: bool | None = None
        self.session_config_entries: dict[str, str] = {}

    def add_session_config_entry(self, key: str, value: str) -> None:
        self.session_config_entries[key] = value


class _FakeOrt:
    class ExecutionMode:
        ORT_SEQUENTIAL = "sequential"
        ORT_PARALLEL = "parallel"

    class GraphOptimizationLevel:
        ORT_DISABLE_ALL = "disable"
        ORT_ENABLE_BASIC = "basic"
        ORT_ENABLE_EXTENDED = "extended"
        ORT_ENABLE_ALL = "all"

    SessionOptions = _FakeOrtSessionOptions


class _RecordingPreprocessor:
    def __init__(self, *, features_size: int, feature_frames: int) -> None:
        self.features_size = features_size
        self.feature_frames = feature_frames
        self.calls: list[tuple[np.ndarray, np.ndarray]] = []

    def __call__(self, samples: np.ndarray, sample_lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append((samples.copy(), sample_lengths.copy()))
        features = np.zeros((1, self.features_size, self.feature_frames), dtype=np.float32)
        return features, np.array([self.feature_frames], dtype=np.int64)


class _RecordingSession:
    def __init__(self, name: str, *, hidden: int = 3) -> None:
        self.name = name
        self.hidden = hidden
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, output_names: list[str], inputs: dict[str, np.ndarray]):
        del output_names
        copied = {key: value.copy() for key, value in inputs.items()}
        self.calls.append(copied)
        batch = int(inputs["audio_signal"].shape[0])
        actual_frames = int(inputs["length"][0])
        chunk_outputs = np.full((batch, self.hidden, 1), len(self.calls), dtype=np.float32)
        chunk_lengths = np.array([min(actual_frames, 1)], dtype=np.int64)
        cache_last_channel_next = np.full_like(inputs["cache_last_channel"], len(self.calls), dtype=np.float32)
        cache_last_time_next = np.full_like(inputs["cache_last_time"], len(self.calls), dtype=np.float32)
        cache_last_channel_next_len = inputs["cache_last_channel_len"] + 1
        return (
            chunk_outputs,
            chunk_lengths,
            cache_last_channel_next,
            cache_last_time_next,
            cache_last_channel_next_len,
        )


def test_normalize_nemotron_output_text_strips_language_tags() -> None:
    text = "Hello.<en-US> World <fr-FR> again <not-a-language>"

    assert nemotron_module._normalize_nemotron_output_text(text) == "Hello. World again <not-a-language>"


def test_load_prompt_kernel_from_npz_avoids_checkpoint_dependency(tmp_path) -> None:
    prompt_dictionary = tmp_path / "prompt_dictionary.json"
    prompt_dictionary.write_text('{"auto": 2}', encoding="utf-8")
    prompt_kernel = tmp_path / "prompt_kernel.npz"
    np.savez(
        prompt_kernel,
        weight1=np.arange(4 * 7, dtype=np.float32).reshape(4, 7),
        bias1=np.arange(4, dtype=np.float32),
        weight2=np.arange(3 * 4, dtype=np.float32).reshape(3, 4),
        bias2=np.arange(3, dtype=np.float32),
    )

    kernel = nemotron_module._load_prompt_kernel_from_npz(str(prompt_kernel), str(prompt_dictionary))

    assert kernel.prompt_id == 2
    assert kernel.enc_hidden == 3
    assert kernel.num_prompts == 4
    np.testing.assert_array_equal(kernel.weight1, np.arange(28, dtype=np.float32).reshape(4, 7))


def test_streaming_feature_buffer_keeps_only_logmel_input_window() -> None:
    preprocessor = _RecordingPreprocessor(features_size=2, feature_frames=11)
    buffer = _StreamingFeatureBuffer(
        preprocessor=preprocessor,
        sample_rate=100,
        window_stride=0.01,
        features_size=2,
        buffer_size_in_secs=1.0,
        chunk_size_in_secs=0.1,
    )

    buffer.update(np.arange(1, 11, dtype=np.float32))
    buffer.update(np.arange(11, 21, dtype=np.float32))

    assert buffer.chunk_size_samples == 10
    assert buffer.feature_buffer_frames == 100
    assert [call[0].shape for call in preprocessor.calls] == [(1, 11), (1, 11)]
    assert [call[1].tolist() for call in preprocessor.calls] == [[11], [11]]
    np.testing.assert_array_equal(preprocessor.calls[0][0][0], np.arange(0, 11, dtype=np.float32))
    np.testing.assert_array_equal(preprocessor.calls[1][0][0], np.arange(10, 21, dtype=np.float32))


def test_nemotron_torch_thread_env_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(nemotron_module.NEMOTRON_TORCH_NUM_THREADS_ENV, raising=False)
    monkeypatch.delenv(nemotron_module.NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV, raising=False)
    monkeypatch.setattr(nemotron_module, "_NEMOTRON_TORCH_THREAD_ENV_APPLIED", None)
    fake_torch = _FakeTorch()
    monkeypatch.setattr(nemotron_module, "torch", fake_torch)

    config = nemotron_module._apply_nemotron_torch_thread_env()

    assert config.num_threads is None
    assert config.num_interop_threads is None
    assert fake_torch.num_threads is None
    assert fake_torch.num_interop_threads is None


def test_nemotron_torch_thread_env_applies_positive_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nemotron_module.NEMOTRON_TORCH_NUM_THREADS_ENV, "1")
    monkeypatch.setenv(nemotron_module.NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV, "1")
    monkeypatch.setattr(nemotron_module, "_NEMOTRON_TORCH_THREAD_ENV_APPLIED", None)
    fake_torch = _FakeTorch()
    monkeypatch.setattr(nemotron_module, "torch", fake_torch)

    config = nemotron_module._apply_nemotron_torch_thread_env()
    second_config = nemotron_module._apply_nemotron_torch_thread_env()

    assert config.num_threads == 1
    assert config.num_interop_threads == 1
    assert second_config == config
    assert fake_torch.num_threads == 1
    assert fake_torch.num_interop_threads == 1


def test_nemotron_torch_thread_env_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nemotron_module.NEMOTRON_TORCH_NUM_THREADS_ENV, "0")
    monkeypatch.setattr(nemotron_module, "_NEMOTRON_TORCH_THREAD_ENV_APPLIED", None)

    with pytest.raises(ModelInputError, match="PARAKEET_NEMOTRON_TORCH_NUM_THREADS must be a positive integer"):
        nemotron_module._read_nemotron_torch_thread_env()


def test_nemotron_ort_session_options_env_is_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        nemotron_module.NEMOTRON_ORT_INTRA_OP_THREADS_ENV,
        nemotron_module.NEMOTRON_ORT_INTER_OP_THREADS_ENV,
        nemotron_module.NEMOTRON_ORT_EXECUTION_MODE_ENV,
        nemotron_module.NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV,
        nemotron_module.NEMOTRON_ORT_MEM_PATTERN_ENV,
        nemotron_module.NEMOTRON_ORT_CPU_MEM_ARENA_ENV,
        nemotron_module.NEMOTRON_ORT_DISABLE_PREPACKING_ENV,
    ):
        monkeypatch.delenv(name, raising=False)

    assert nemotron_module._make_nemotron_ort_session_options_from_env() is None


def test_nemotron_ort_session_options_env_builds_options(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", _FakeOrt)
    monkeypatch.setenv(nemotron_module.NEMOTRON_ORT_INTRA_OP_THREADS_ENV, "4")
    monkeypatch.setenv(nemotron_module.NEMOTRON_ORT_INTER_OP_THREADS_ENV, "1")
    monkeypatch.setenv(nemotron_module.NEMOTRON_ORT_EXECUTION_MODE_ENV, "sequential")
    monkeypatch.setenv(nemotron_module.NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV, "all")
    monkeypatch.setenv(nemotron_module.NEMOTRON_ORT_MEM_PATTERN_ENV, "off")
    monkeypatch.setenv(nemotron_module.NEMOTRON_ORT_CPU_MEM_ARENA_ENV, "on")
    monkeypatch.setenv(nemotron_module.NEMOTRON_ORT_DISABLE_PREPACKING_ENV, "true")

    options = nemotron_module._make_nemotron_ort_session_options_from_env()

    assert options is not None
    assert options.intra_op_num_threads == 4
    assert options.inter_op_num_threads == 1
    assert options.execution_mode == "sequential"
    assert options.graph_optimization_level == "all"
    assert options.enable_mem_pattern is False
    assert options.enable_cpu_mem_arena is True
    assert options.session_config_entries == {"session.disable_prepacking": "1"}


def test_nemotron_ort_session_options_env_rejects_invalid_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nemotron_module.NEMOTRON_ORT_EXECUTION_MODE_ENV, "sometimes")

    with pytest.raises(ModelInputError, match="PARAKEET_NEMOTRON_ORT_EXECUTION_MODE must be one of"):
        nemotron_module._make_nemotron_ort_session_options_from_env()


def _write_pcm_wav(path: Path, samples: np.ndarray, *, sample_rate: int = 16000) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


class _RecordingDecoderSession:
    def __init__(self) -> None:
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, output_names: list[str], inputs: dict[str, np.ndarray]):
        del output_names
        self.calls.append({key: value.copy() for key, value in inputs.items()})
        return (
            np.array([0.0, 1.0], dtype=np.float32),
            np.full_like(inputs["input_states_1"], len(self.calls), dtype=np.float32),
            np.full_like(inputs["input_states_2"], len(self.calls), dtype=np.float32),
        )


def test_decode_impl_can_reuse_preallocated_feed_arrays() -> None:
    session = _RecordingDecoderSession()
    scratch = nemotron_module._NemotronDecoderStepInputs()
    state = (np.zeros((1, 2), dtype=np.float32), np.zeros((1, 2), dtype=np.float32))

    NemotronConformerStreamingRnnt._decode_impl(
        session,
        0,
        [],
        state,
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
        decoder_inputs=scratch,
    )
    first_encoder_array = scratch.encoder_outputs
    NemotronConformerStreamingRnnt._decode_impl(
        session,
        0,
        [7],
        state,
        np.array([4.0, 5.0, 6.0], dtype=np.float32),
        decoder_inputs=scratch,
    )

    assert scratch.encoder_outputs is first_encoder_array
    np.testing.assert_array_equal(
        session.calls[0]["encoder_outputs"],
        np.array([[[1.0], [2.0], [3.0]]], dtype=np.float32),
    )
    np.testing.assert_array_equal(session.calls[0]["targets"], np.array([[0]], dtype=np.int32))
    np.testing.assert_array_equal(session.calls[0]["target_length"], np.array([0], dtype=np.int32))
    np.testing.assert_array_equal(
        session.calls[1]["encoder_outputs"],
        np.array([[[4.0], [5.0], [6.0]]], dtype=np.float32),
    )
    np.testing.assert_array_equal(session.calls[1]["targets"], np.array([[7]], dtype=np.int32))
    np.testing.assert_array_equal(session.calls[1]["target_length"], np.array([1], dtype=np.int32))


def test_recognize_batches_prompt_conditioning_after_streaming_encoder_schedule(tmp_path: Path) -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._sample_rate = 16000
    runtime._streaming_feature_buffer = _StreamingFeatureBuffer(
        preprocessor=_RecordingPreprocessor(features_size=2, feature_frames=4),
        sample_rate=16000,
        window_stride=0.01,
        features_size=2,
        buffer_size_in_secs=0.04,
        chunk_size_in_secs=0.01,
    )
    runtime._streaming = NemotronStreamingConfig(
        chunk_size=(25, 4),
        shift_size=(25, 2),
        last_channel_cache_size=3,
        valid_out_len=1,
        pre_encode_cache_size=(0, 5),
        drop_extra_pre_encoded=2,
        initial_cache_len_values=(29,),
    )
    runtime._encoder_inputs = {
        "cache_last_channel": _FakeInput(shape=("batch", 2, "time", 3)),
        "cache_last_time": _FakeInput(shape=("batch", 2, 3, "time")),
    }
    runtime._encoder_session_step0 = _RecordingSession("step0", hidden=2)
    runtime._encoder_session = _RecordingSession("regular", hidden=2)
    runtime._decoder_joint_session = _RecordingDecoderSession()
    runtime._prompt_kernel = None

    def create_state() -> tuple[np.ndarray, np.ndarray]:
        return (np.zeros((1, 2), dtype=np.float32), np.zeros((1, 2), dtype=np.float32))

    def decode_tokens(tokens: list[int], timestamps: list[int], _: object) -> object:
        return type("Decoded", (), {"text": f"{tokens}:{timestamps}"})()

    runtime._model = type(
        "Model",
        (),
        {
            "config": {"max_tokens_per_step": 1},
            "_blank_idx": 0,
            "_create_state": staticmethod(create_state),
            "_decode_tokens": staticmethod(decode_tokens),
        },
    )()
    prompt_calls: list[np.ndarray] = []

    def fake_prompt(encoded: np.ndarray, encoded_lengths: np.ndarray) -> np.ndarray:
        prompt_calls.append(encoded.copy())
        assert encoded_lengths.tolist() == [3]
        return encoded

    runtime._apply_offline_prompt_conditioning = fake_prompt
    wav_path = tmp_path / "audio.wav"
    _write_pcm_wav(wav_path, np.ones(160 * 3, dtype=np.float32) * 0.01)

    text = runtime.recognize(str(wav_path))

    assert len(runtime._encoder_session_step0.calls) == 1
    assert len(runtime._encoder_session.calls) == 2
    assert len(prompt_calls) == 1
    assert prompt_calls[0].shape == (1, 3, 2)
    assert len(runtime._decoder_joint_session.calls) == 3
    assert text == "[1, 1, 1]:[0, 1, 2]"


def test_encode_impl_uses_step0_then_regular_session_and_manifest_schedule() -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._streaming = NemotronStreamingConfig(
        chunk_size=(25, 4),
        shift_size=(25, 2),
        last_channel_cache_size=3,
        valid_out_len=1,
        pre_encode_cache_size=(0, 5),
        drop_extra_pre_encoded=2,
        initial_cache_len_values=(29,),
    )
    runtime._encoder_inputs = {
        "cache_last_channel": _FakeInput(shape=("batch", 2, "time", 7)),
        "cache_last_time": _FakeInput(shape=("batch", 2, 7, "time")),
    }
    runtime._encoder_session_step0 = _RecordingSession("step0")
    regular_session = _RecordingSession("regular")
    runtime._prompt_kernel = None

    features = np.arange(1 * 2 * 7, dtype=np.float32).reshape(1, 2, 7)
    encoded, encoded_lengths = NemotronConformerStreamingRnnt._encode_impl(
        runtime,
        regular_session,
        features,
        np.array([features.shape[2]], dtype=np.int64),
    )

    assert len(runtime._encoder_session_step0.calls) == 1
    assert len(regular_session.calls) == 2

    first_call = runtime._encoder_session_step0.calls[0]
    second_call = regular_session.calls[0]
    third_call = regular_session.calls[1]

    assert first_call["length"].tolist() == [4]
    assert second_call["length"].tolist() == [4]
    assert third_call["length"].tolist() == [3]

    assert first_call["audio_signal"].shape == (1, 2, 4)
    assert second_call["audio_signal"].shape == (1, 2, 4)
    assert third_call["audio_signal"].shape == (1, 2, 4)
    np.testing.assert_array_equal(third_call["audio_signal"][0, :, -1:], np.zeros((2, 1), dtype=np.float32))

    assert first_call["cache_last_channel"].shape == (1, 2, 3, 7)
    assert first_call["cache_last_time"].shape == (1, 2, 7, 4)
    np.testing.assert_array_equal(first_call["cache_last_channel_len"], np.array([0], dtype=np.int64))
    np.testing.assert_array_equal(second_call["cache_last_channel_len"], np.array([1], dtype=np.int64))
    np.testing.assert_array_equal(third_call["cache_last_channel_len"], np.array([2], dtype=np.int64))

    assert encoded.shape == (1, 3, 3)
    np.testing.assert_array_equal(encoded_lengths, np.array([3], dtype=np.int64))


def test_run_encoder_uses_step0_only_for_first_chunk() -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._encoder_session_step0 = _RecordingSession("step0")
    runtime._encoder_session = _RecordingSession("regular")
    feeds = {
        "audio_signal": np.zeros((1, 2, 4), dtype=np.float32),
        "length": np.array([4], dtype=np.int64),
        "cache_last_channel": np.zeros((1, 2, 3, 7), dtype=np.float32),
        "cache_last_time": np.zeros((1, 2, 7, 4), dtype=np.float32),
        "cache_last_channel_len": np.zeros((1,), dtype=np.int64),
    }

    runtime._run_encoder(["outputs"], feeds, is_first_chunk=True)
    runtime._run_encoder(["outputs"], feeds, is_first_chunk=False)

    assert len(runtime._encoder_session_step0.calls) == 1
    assert len(runtime._encoder_session.calls) == 1


def test_encode_impl_rejects_invalid_streaming_schedule() -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._streaming = NemotronStreamingConfig(
        chunk_size=(25, 0),
        shift_size=(25, 2),
        last_channel_cache_size=3,
        valid_out_len=1,
        pre_encode_cache_size=(0, 5),
        drop_extra_pre_encoded=2,
        initial_cache_len_values=(29,),
    )
    runtime._encoder_inputs = {
        "cache_last_channel": _FakeInput(shape=("batch", 2, "time", 7)),
        "cache_last_time": _FakeInput(shape=("batch", 2, 7, "time")),
    }
    runtime._encoder_session_step0 = _RecordingSession("step0")
    runtime._prompt_kernel = None

    try:
        NemotronConformerStreamingRnnt._encode_impl(
            runtime,
            _RecordingSession("regular"),
            np.zeros((1, 2, 6), dtype=np.float32),
            np.array([6], dtype=np.int64),
        )
    except RuntimeError as exc:
        assert "invalid Nemotron streaming chunk config" in str(exc)
    else:
        raise AssertionError("expected invalid streaming schedule to raise RuntimeError")
