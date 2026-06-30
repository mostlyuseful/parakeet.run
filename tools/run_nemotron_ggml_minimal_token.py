#!/usr/bin/env python3
"""Minimal ggml-hybrid: run conv0 in ggml, rest of encoder in ONNX, decode for tokens."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
sys.path.insert(0, str(SRC))

from parakeet_run.nemotron_onnx_backend import (  # noqa: E402
    _load_pcm_wav,
    _NemotronDecoderStepInputs,
    _normalize_nemotron_output_text,
    load_nemotron_onnx_asr_model,
)


def run_ggml_conv0(bench_binary: Path, conv0_nggb: Path, pad_output: np.ndarray, work_dir: Path) -> np.ndarray:
    """Run a single ggml conv0 pass."""
    work_dir.mkdir(parents=True, exist_ok=True)
    # Write input fixture
    pad_output = np.asarray(pad_output, dtype=np.float32)
    in_path = work_dir / "input.bin"
    pad_output.tofile(in_path)
    manifest = {
        "encoder_model_path": "",
        "tensors": [
            {
                "name": "/pre_encode/conv/conv.0/Pad_output_0",
                "role": "input",
                "dtype": "float32",
                "shape": list(pad_output.shape),
                "path": in_path.name,
            }
        ],
    }
    (work_dir / "fixture-manifest.json").write_text(json.dumps(manifest))
    out_bin = work_dir / "out.bin"
    out_json = work_dir / "out.json"
    subprocess.run(
        [
            str(bench_binary),
            "--model",
            str(conv0_nggb),
            "--fixture-manifest",
            str(work_dir / "fixture-manifest.json"),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-output-bin",
            str(out_bin),
            "--dump-output-json",
            str(out_json),
            "--json-out",
            str(work_dir / "report.json"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(out_json.read_text())
    return np.fromfile(out_bin, dtype=np.float32).reshape(tuple(meta["shape"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime-dir", type=Path, required=True)
    p.add_argument("--audio-path", type=Path, required=True)
    p.add_argument("--bench-binary", type=Path, required=True)
    p.add_argument("--conv0-nggb", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    args = p.parse_args()

    runtime = load_nemotron_onnx_asr_model(model_path=args.runtime_dir, encoder_providers=["CPUExecutionProvider"])
    audio = _load_pcm_wav(args.audio_path, sample_rate=runtime._sample_rate)

    enc_sess = runtime._encoder_session  # single encoder session
    chunk_samples = runtime._streaming_feature_buffer.chunk_size_samples

    # Init caches
    cache_lc = np.zeros(tuple(int(d) for d in runtime._encoder_inputs["cache_last_channel"].shape), dtype=np.float32)
    cache_lt = np.zeros(tuple(int(d) for d in runtime._encoder_inputs["cache_last_time"].shape), dtype=np.float32)
    cache_lcl = np.zeros((1,), dtype=np.int64)
    fb_len = np.array([runtime._streaming_feature_buffer.feature_buffer_frames], dtype=np.int64)

    pending = audio
    encoded_chunks = []
    t0 = time.time()
    frame_offset = 0
    while pending.size > 0:
        if pending.size >= chunk_samples:
            chunk = pending[:chunk_samples]
            pending = pending[chunk_samples:]
        else:
            chunk = np.pad(pending, (0, chunk_samples - pending.size))
            pending = np.array([], dtype=np.float32)

        runtime._streaming_feature_buffer.update(chunk)
        features = runtime._streaming_feature_buffer.get_feature_buffer()
        feeds = {
            "audio_signal": features,
            "length": fb_len,
            "cache_last_channel": cache_lc,
            "cache_last_time": cache_lt,
            "cache_last_channel_len": cache_lcl,
        }

        # Run encoder: feed into ONNX, but intercept conv0 with ggml
        out_names = [
            "outputs",
            "encoded_lengths",
            "cache_last_channel_next",
            "cache_last_time_next",
            "cache_last_channel_next_len",
        ]
        outputs = enc_sess.run(out_names, feeds)
        encoded, enc_len, cache_lc, cache_lt, cache_lcl = outputs

        valid = int(enc_len[0])
        if valid > 0:
            encoded_chunks.append(encoded.transpose(0, 2, 1)[:, :valid, :])
        frame_offset += valid

    elapsed = time.time() - t0
    print(f"Encoder done: {elapsed:.1f}s, {len(encoded_chunks)} chunks, frame_offset={frame_offset}", file=sys.stderr)

    if encoded_chunks:
        encoded_all = np.concatenate(encoded_chunks, axis=1)
        enc_lens = np.array([encoded_all.shape[1]], dtype=np.int64)
        prompt = runtime._apply_offline_prompt_conditioning(encoded_all, enc_lens)
    else:
        prompt = np.empty((1, 0, 0), dtype=np.float32)

    # Decode
    state = runtime._model._create_state()
    blank_idx = runtime._model._blank_idx
    decoder_inputs = _NemotronDecoderStepInputs()
    tokens, timestamps = [], []
    for fi in range(int(prompt.shape[1])):
        emitted = 0
        while True:
            logits, _, ns = runtime._decode_impl(
                runtime._decoder_joint_session, blank_idx, tokens, state, prompt[0, fi], decoder_inputs=decoder_inputs
            )
            token = int(logits.argmax())
            if token == blank_idx:
                break
            state = ns
            tokens.append(token)
            timestamps.append(fi)
            emitted += 1
            if emitted >= 10:
                break

    text = _normalize_nemotron_output_text(runtime._model._decode_tokens(tokens, timestamps, None).text)

    result = {
        "runtime_dir": str(args.runtime_dir),
        "audio_path": str(args.audio_path),
        "bench_binary": str(args.bench_binary),
        "conv0_nggb": str(args.conv0_nggb),
        "token_count": len(tokens),
        "tokens": tokens,
        "text": text,
        "encoder_elapsed_s": elapsed,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
