"""Helpers for bridging standalone encoder outputs into onnx-asr decoding."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

from parakeet_run.config import Precision, Provider
from parakeet_run.encoder_floor import ConformerEncoder, _make_attn_mask, _make_conv_mask
from parakeet_run.onnx_backend import load_parakeet_onnx_asr_model
from parakeet_run.providers import resolve_onnxruntime_providers

_PRE_ENCODE_OUTPUT = "/pre_encode/out/Add_output_0"
_POS_ENC_OUTPUT = "/pos_enc/Slice_output_0"


@dataclass(frozen=True)
class EncoderBridgeInputs:
    """Real encoder-side tensors extracted from the ORT export."""

    mel_features: np.ndarray
    mel_lengths: np.ndarray
    subsampled_features: np.ndarray  # [B, T, 1024]
    pos_enc: np.ndarray  # [B, T_pos, 1024]
    encoder_outputs: np.ndarray  # [B, T, 1024]
    encoder_lengths: np.ndarray


@dataclass(frozen=True)
class BridgeTranscriptResult:
    transcript: str
    encoder_outputs: np.ndarray
    encoder_lengths: np.ndarray


@lru_cache(maxsize=8)
def _load_adapter(*, model_path: Path, precision: Precision, provider: Provider):
    provider_selection = resolve_onnxruntime_providers(provider)
    return load_parakeet_onnx_asr_model(
        model_path=model_path,
        precision=precision,
        providers=list(provider_selection.providers),
    )


def _clone_value_info(model: onnx.ModelProto, name: str) -> onnx.ValueInfoProto:
    for collection in (model.graph.value_info, model.graph.output, model.graph.input):
        for value in collection:
            if value.name == name:
                return helper.make_tensor_value_info(
                    value.name,
                    value.type.tensor_type.elem_type,
                    [
                        dim.dim_value if dim.HasField("dim_value") else dim.dim_param
                        for dim in value.type.tensor_type.shape.dim
                    ],
                )
    return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)


@lru_cache(maxsize=8)
def _materialize_augmented_encoder_model(model_dir: Path, extra_outputs: tuple[str, ...]) -> Path:
    src_model = model_dir / "encoder-model.onnx"
    dst_model = model_dir / "encoder-model.bridge.onnx"
    if dst_model.exists():
        return dst_model

    model = onnx.load(str(src_model), load_external_data=False)
    existing_outputs = {out.name for out in model.graph.output}
    for name in extra_outputs:
        if name not in existing_outputs:
            model.graph.output.append(_clone_value_info(model, name))

    onnx.save(model, str(dst_model))
    return dst_model


@lru_cache(maxsize=8)
def _load_augmented_encoder_session(model_dir: Path, provider: Provider, extra_outputs: tuple[str, ...]):
    augmented_model_path = _materialize_augmented_encoder_model(model_dir, extra_outputs)
    providers = resolve_onnxruntime_providers(provider).providers
    return ort.InferenceSession(str(augmented_model_path), providers=list(providers))


@lru_cache(maxsize=16)
def _extract_encoder_bridge_inputs_cached(
    audio_path_str: str,
    audio_mtime_ns: int,
    model_path_str: str,
    precision: Precision,
    provider: Provider,
    lightweight_only: bool,
) -> EncoderBridgeInputs:
    del audio_mtime_ns
    audio_path = Path(audio_path_str)
    model_path = Path(model_path_str)

    adapter = _load_adapter(model_path=model_path, precision=precision, provider=provider)
    from onnx_asr.utils import read_wav_files

    waveforms, waveforms_lens, sample_rate = read_wav_files(audio_path)
    waveforms, waveforms_lens = adapter.resampler(waveforms, waveforms_lens, sample_rate)
    mel_features, mel_lengths = adapter.asr._preprocessor(waveforms, waveforms_lens)

    session = _load_augmented_encoder_session(model_path, provider, (_PRE_ENCODE_OUTPUT, _POS_ENC_OUTPUT))
    if lightweight_only:
        subsampled_features, pos_enc = session.run(
            [_PRE_ENCODE_OUTPUT, _POS_ENC_OUTPUT],
            {"audio_signal": mel_features, "length": mel_lengths},
        )
        subsampled_features = np.asarray(subsampled_features)
        pos_enc = np.asarray(pos_enc)
        encoder_lengths = np.asarray([subsampled_features.shape[1]], dtype=np.int64)
        encoder_outputs = np.zeros(
            (subsampled_features.shape[0], subsampled_features.shape[1], subsampled_features.shape[2]),
            dtype=np.float32,
        )
    else:
        outputs = session.run(
            ["outputs", "encoded_lengths", _PRE_ENCODE_OUTPUT, _POS_ENC_OUTPUT],
            {"audio_signal": mel_features, "length": mel_lengths},
        )
        encoder_outputs_raw, encoder_lengths, subsampled_features, pos_enc = outputs
        subsampled_features = np.asarray(subsampled_features)
        pos_enc = np.asarray(pos_enc)
        encoder_outputs = np.asarray(encoder_outputs_raw).transpose(0, 2, 1)
    return EncoderBridgeInputs(
        mel_features=np.asarray(mel_features),
        mel_lengths=np.asarray(mel_lengths),
        subsampled_features=subsampled_features,
        pos_enc=pos_enc,
        encoder_outputs=encoder_outputs,
        encoder_lengths=np.asarray(encoder_lengths),
    )


def extract_encoder_bridge_inputs(
    *,
    audio_path: Path,
    model_path: Path,
    precision: Precision = Precision.fp32,
    provider: Provider = Provider.cpu,
    lightweight_only: bool = False,
    reuse_cached_inputs: bool = False,
) -> EncoderBridgeInputs:
    """Extract real subsampled features + positional encodings from the ORT export."""

    if reuse_cached_inputs:
        return _extract_encoder_bridge_inputs_cached(
            str(audio_path),
            audio_path.stat().st_mtime_ns,
            str(model_path),
            precision,
            provider,
            lightweight_only,
        )
    return _extract_encoder_bridge_inputs_cached.__wrapped__(
        str(audio_path),
        audio_path.stat().st_mtime_ns,
        str(model_path),
        precision,
        provider,
        lightweight_only,
    )


@contextlib.contextmanager
def install_fixed_encoder_outputs(
    asr: object,
    *,
    encoder_outputs: np.ndarray,
    encoder_lengths: np.ndarray,
) -> Iterator[None]:
    """Temporarily replace onnx-asr encoder execution with prepared outputs."""

    original_encode = asr._encode

    def _fixed_encode(features: np.ndarray, features_lens: np.ndarray):
        del features, features_lens
        return encoder_outputs, encoder_lengths

    asr._encode = _fixed_encode
    try:
        yield
    finally:
        asr._encode = original_encode


def decode_with_encoder_outputs(
    *,
    audio_path: Path,
    model_path: Path,
    encoder_outputs: np.ndarray,
    encoder_lengths: np.ndarray,
    precision: Precision = Precision.fp32,
    provider: Provider = Provider.cpu,
    direct_decode: bool = True,
) -> str:
    """Decode arbitrary standalone encoder outputs through onnx-asr's TDT loop."""

    adapter = _load_adapter(model_path=model_path, precision=precision, provider=provider)
    encoder_outputs = np.asarray(encoder_outputs, dtype=np.float32)
    encoder_lengths = np.asarray(encoder_lengths, dtype=np.int64)
    if direct_decode:
        items = list(adapter.asr._decoding(encoder_outputs, encoder_lengths))
        if len(items) != 1:
            raise RuntimeError(f"expected one decoding result, got {len(items)}")
        return str(adapter.asr._decode_tokens(*items[0]).text)
    with install_fixed_encoder_outputs(
        adapter.asr,
        encoder_outputs=encoder_outputs,
        encoder_lengths=encoder_lengths,
    ):
        return str(adapter.recognize(str(audio_path)))


def run_numpy_encoder_bridge(
    *,
    audio_path: Path,
    model_path: Path,
    weight_dir: Path,
    precision: Precision = Precision.fp32,
    provider: Provider = Provider.cpu,
) -> BridgeTranscriptResult:
    """Run the exact NumPy encoder, then decode with onnx-asr's own TDT loop."""

    bridge = extract_encoder_bridge_inputs(
        audio_path=audio_path,
        model_path=model_path,
        precision=precision,
        provider=provider,
    )
    encoder = ConformerEncoder.from_weight_dir(weight_dir)
    attn_mask = _make_attn_mask(bridge.subsampled_features.shape[1], bridge.encoder_lengths)
    conv_mask = _make_conv_mask(bridge.subsampled_features.shape[1], bridge.encoder_lengths)
    numpy_outputs, numpy_lengths = encoder.forward(
        bridge.subsampled_features,
        bridge.encoder_lengths,
        pos_enc=bridge.pos_enc,
        attn_mask=attn_mask,
        conv_mask=conv_mask,
    )
    numpy_outputs = np.asarray(numpy_outputs, dtype=np.float32)
    numpy_lengths = np.asarray(numpy_lengths, dtype=np.int64)
    transcript = decode_with_encoder_outputs(
        audio_path=audio_path,
        model_path=model_path,
        encoder_outputs=numpy_outputs,
        encoder_lengths=numpy_lengths,
        precision=precision,
        provider=provider,
    )
    return BridgeTranscriptResult(
        transcript=transcript,
        encoder_outputs=numpy_outputs,
        encoder_lengths=numpy_lengths,
    )


def run_vulkan_encoder_bridge(
    *,
    audio_path: Path,
    model_path: Path,
    weight_dir: Path,
    mapping_path: Path,
    precision: Precision = Precision.fp32,
    provider: Provider = Provider.cpu,
) -> BridgeTranscriptResult:
    """Run the current standalone Vulkan encoder, then decode via onnx-asr's TDT loop."""

    from parakeet_run.standalone_vulkan_backend import run_vulkan_encoder_outputs_exact_attention

    bridge = extract_encoder_bridge_inputs(
        audio_path=audio_path,
        model_path=model_path,
        precision=precision,
        provider=provider,
    )
    vulkan_outputs, vulkan_lengths = run_vulkan_encoder_outputs_exact_attention(
        subsampled_features=bridge.subsampled_features,
        encoder_lengths=bridge.encoder_lengths,
        pos_enc=bridge.pos_enc,
        weight_dir=weight_dir,
        mapping_path=mapping_path,
    )
    vulkan_outputs = np.asarray(vulkan_outputs, dtype=np.float32)
    vulkan_lengths = np.asarray(vulkan_lengths, dtype=np.int64)
    transcript = decode_with_encoder_outputs(
        audio_path=audio_path,
        model_path=model_path,
        encoder_outputs=vulkan_outputs,
        encoder_lengths=vulkan_lengths,
        precision=precision,
        provider=provider,
    )
    return BridgeTranscriptResult(
        transcript=transcript,
        encoder_outputs=vulkan_outputs,
        encoder_lengths=vulkan_lengths,
    )
