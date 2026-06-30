#!/usr/bin/env python3
"""Run a first hybrid Nemotron path that uses ggml for conv0 and ONNX for the remainder, then emit tokens/text."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# ruff: noqa: E402
import numpy as np
import onnx
import onnx.helper as oh
import onnxruntime as ort
from onnx import utils as onnx_utils

from parakeet_run.nemotron_onnx_backend import (
    _load_pcm_wav,
    _NemotronDecoderStepInputs,
    _normalize_nemotron_output_text,
    load_nemotron_onnx_asr_model,
)


def _build_conv0_probe_model(full_encoder_path: Path, output_path: Path) -> Path:
    onnx_utils.extract_model(
        str(full_encoder_path),
        str(output_path),
        ["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len"],
        ["/pre_encode/conv/conv.0/Pad_output_0", "/pre_encode/conv/Add_2_output_0"],
    )
    return output_path


def _build_conv0_seam_model(full_encoder_path: Path, output_path: Path) -> Path:
    onnx_utils.extract_model(
        str(full_encoder_path),
        str(output_path),
        ["/pre_encode/conv/conv.0/Pad_output_0"],
        ["/pre_encode/conv/conv.0/Conv_output_0"],
    )
    return output_path


def _build_remainder_model(full_encoder_path: Path, output_path: Path) -> Path:
    model = onnx.load(str(full_encoder_path), load_external_data=True)
    conv0_output = "/pre_encode/conv/conv.0/Conv_output_0"
    kept_nodes = [node for node in model.graph.node if node.name != "/pre_encode/conv/conv.0/Conv"]
    existing_inputs = list(model.graph.input)
    extra_input = oh.make_tensor_value_info(conv0_output, onnx.TensorProto.FLOAT, [1, 256, "height", "width"])
    graph = oh.make_graph(
        kept_nodes,
        "nemotron_encoder_remainder_after_conv0",
        [*existing_inputs, extra_input],
        list(model.graph.output),
        initializer=list(model.graph.initializer),
        value_info=list(model.graph.value_info),
    )
    new_model = oh.make_model(graph, opset_imports=list(model.opset_import))
    new_model.ir_version = model.ir_version
    new_model.producer_name = "run_nemotron_ggml_hybrid_tokens.py"
    onnx.save_model(
        new_model,
        str(output_path),
        save_as_external_data=True,
        all_tensors_to_one_file=False,
        location=".",
        size_threshold=1024,
    )
    return output_path


def _write_input_only_fixture(manifest_path: Path, *, input_name: str, input_array: np.ndarray) -> Path:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    input_bin = manifest_path.parent / "input.bin"
    np.asarray(input_array, dtype=np.float32).tofile(input_bin)
    payload = {
        "encoder_model_path": "",
        "tensors": [
            {
                "name": input_name,
                "role": "input",
                "dtype": "float32",
                "shape": list(input_array.shape),
                "path": input_bin.name,
            }
        ],
    }
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def _run_ggml_conv0(
    *,
    bench_binary: Path,
    conv0_nggb: Path,
    pad_output: np.ndarray,
    work_dir: Path,
) -> np.ndarray:
    fixture_manifest = _write_input_only_fixture(
        work_dir / "fixture-manifest.json",
        input_name="/pre_encode/conv/conv.0/Pad_output_0",
        input_array=pad_output,
    )
    output_bin = work_dir / "conv0-output.bin"
    output_json = work_dir / "conv0-output.json"
    subprocess.run(
        [
            str(bench_binary),
            "--model",
            str(conv0_nggb),
            "--fixture-manifest",
            str(fixture_manifest),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-output-bin",
            str(output_bin),
            "--dump-output-json",
            str(output_json),
        ],
        check=True,
        cwd=REPO_ROOT,
    )
    meta = json.loads(output_json.read_text(encoding="utf-8"))
    shape = tuple(int(dim) for dim in meta["shape"])
    return np.fromfile(output_bin, dtype=np.float32).reshape(shape)


def run_hybrid_tokens(
    *,
    runtime_dir: Path,
    audio_path: Path,
    bench_binary: Path,
    conv0_nggb: Path,
    output_json: Path,
) -> dict[str, object]:
    runtime = load_nemotron_onnx_asr_model(model_path=runtime_dir, encoder_providers=["CPUExecutionProvider"])
    full_encoder = runtime_dir / "encoder-step0" / "encoder-model.onnx"
    work_dir = output_json.parent / "hybrid-artifacts"
    work_dir.mkdir(parents=True, exist_ok=True)
    probe_model = _build_conv0_probe_model(full_encoder, work_dir / "conv0-probe.onnx")
    remainder_model = _build_remainder_model(full_encoder, work_dir / "conv0-remainder.onnx")
    _build_conv0_seam_model(full_encoder, work_dir / "conv0-seam.onnx")

    audio = _load_pcm_wav(audio_path, sample_rate=runtime._sample_rate)
    chunk_samples = runtime._streaming_feature_buffer.chunk_size_samples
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
    feature_buffer_length = np.array([runtime._streaming_feature_buffer.feature_buffer_frames], dtype=np.int64)
    probe_session = ort.InferenceSession(str(probe_model), providers=["CPUExecutionProvider"])
    remainder_session = ort.InferenceSession(str(remainder_model), providers=["CPUExecutionProvider"])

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
        runtime._streaming_feature_buffer.update(chunk)
        features = runtime._streaming_feature_buffer.get_feature_buffer()
        base_feeds = {
            "audio_signal": features,
            "length": feature_buffer_length,
            "cache_last_channel": cache_last_channel,
            "cache_last_time": cache_last_time,
            "cache_last_channel_len": cache_last_channel_len,
        }
        pad_output, _ = probe_session.run(None, base_feeds)
        conv0_output = _run_ggml_conv0(
            bench_binary=bench_binary,
            conv0_nggb=conv0_nggb,
            pad_output=pad_output,
            work_dir=work_dir / f"chunk-{frame_offset}",
        )
        remainder_outputs = remainder_session.run(
            [
                "outputs",
                "encoded_lengths",
                "cache_last_channel_next",
                "cache_last_time_next",
                "cache_last_channel_next_len",
            ],
            {**base_feeds, "/pre_encode/conv/conv.0/Conv_output_0": conv0_output},
        )
        encoded, encoded_lengths, cache_last_channel, cache_last_time, cache_last_channel_len = remainder_outputs
        valid_frames = int(encoded_lengths[0])
        if valid_frames > 0:
            encoded_chunks.append(encoded.transpose(0, 2, 1)[:, :valid_frames, :])
        frame_offset += valid_frames

    if encoded_chunks:
        encoded_all = np.concatenate(encoded_chunks, axis=1)
        encoded_lengths = np.array([encoded_all.shape[1]], dtype=np.int64)
        prompt_encoded = runtime._apply_offline_prompt_conditioning(encoded_all, encoded_lengths)
    else:
        prompt_encoded = np.empty((1, 0, 0), dtype=np.float32)

    state = runtime._model._create_state()
    blank_idx = runtime._model._blank_idx
    decoder_inputs = _NemotronDecoderStepInputs()
    tokens: list[int] = []
    timestamps: list[int] = []
    for frame_index in range(int(prompt_encoded.shape[1])):
        emitted_tokens = 0
        while True:
            logits, _, next_state = runtime._decode_impl(
                runtime._decoder_joint_session,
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
            if emitted_tokens >= int(runtime._model.config.get("max_tokens_per_step", 10)):
                break
    text = _normalize_nemotron_output_text(runtime._model._decode_tokens(tokens, timestamps, None).text)
    result = {
        "runtime_dir": str(runtime_dir),
        "audio_path": str(audio_path),
        "bench_binary": str(bench_binary),
        "conv0_nggb": str(conv0_nggb),
        "token_count": len(tokens),
        "tokens": tokens,
        "timestamps": timestamps,
        "text": text,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--bench-binary", type=Path, required=True)
    parser.add_argument("--conv0-nggb", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_hybrid_tokens(
        runtime_dir=args.runtime_dir,
        audio_path=args.audio_path,
        bench_binary=args.bench_binary,
        conv0_nggb=args.conv0_nggb,
        output_json=args.output_json,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
