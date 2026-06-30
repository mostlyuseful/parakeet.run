#!/usr/bin/env python3
"""ggml-hybrid-tokens: real Nemotron encoder with ggml conv0, ORT remainder, decoder."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnx.helper as oh
import onnxruntime as ort
from onnx import utils as onnx_utils

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

BENCH = REPO / ".tmp" / "build-nemotron-ggml-encoder-bench-test" / "nemotron-ggml-encoder-bench"
CONVERTER = REPO / "tools" / "convert_nemotron_encoder_to_ggml.py"
RUNTIME = REPO / ".tmp" / "nemotron-dual-export-fresh"
WORK = Path(".tmp/ggml-real-tokens-run")
FULL = RUNTIME / "encoder-step0" / "encoder-model.onnx"

from parakeet_run.nemotron_onnx_backend import (  # noqa: E402
    _load_pcm_wav,
    _normalize_nemotron_output_text,
    load_nemotron_onnx_asr_model,
)


def run_ggml_node(nggb_path, input_dict, out_name, work_dir):
    """Run a single node through ggml bench and return output array."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tensors, idx = [], 0
    for name, arr in input_dict.items():
        arr = np.asarray(arr, dtype=np.float32)
        p = f"in-{idx}.bin"
        idx += 1
        arr.tofile(work_dir / p)
        tensors.append({"name": name, "role": "input", "dtype": "float32", "shape": list(arr.shape), "path": p})
    out_bin = work_dir / "out.bin"
    out_json = work_dir / "out.json"
    (work_dir / "fixture-manifest.json").write_text(
        json.dumps({"encoder_model_path": "", "tensors": tensors}, indent=2) + "\n"
    )
    subprocess.run(
        [
            str(BENCH),
            "--model",
            str(nggb_path),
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
        check=True,
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    meta = json.loads(out_json.read_text())
    return np.fromfile(out_bin, dtype=np.float32).reshape(tuple(meta["shape"]))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Load audio and extract features
    audio = _load_pcm_wav(Path("tests/fixtures/librispeech_dummy_1272-128104-0000.wav"), sample_rate=16000)

    # Use existing streaming setup
    runtime = load_nemotron_onnx_asr_model(model_path=RUNTIME, encoder_providers=["CPUExecutionProvider"])
    model_cls = runtime._model
    fb = runtime._streaming_feature_buffer

    # Setup initial caches
    cache_lc = np.zeros((1, 24, 56, 1024), dtype=np.float32)
    cache_lt = np.zeros((1, 24, 1024, 8), dtype=np.float32)
    cache_lcl = np.zeros((1,), dtype=np.int64)
    fb_len = np.array([fb.feature_buffer_frames], dtype=np.int64)

    # 2. Build ggml conv0 model
    conv0_nggb = WORK / "conv0-seam.nggb"
    if not conv0_nggb.exists():
        conv0_seam = WORK / "conv0-seam.onnx"
        onnx_utils.extract_model(
            str(FULL),
            str(conv0_seam),
            ["/pre_encode/conv/conv.0/Pad_output_0"],
            ["/pre_encode/conv/conv.0/Conv_output_0"],
        )
        subprocess.run(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                str(CONVERTER),
                "--source-onnx-path",
                str(conv0_seam),
                "--output",
                str(conv0_nggb),
                "--precision",
                "fp32",
            ],
            check=True,
            cwd=str(REPO),
            capture_output=True,
        )

    # Build probe to get Pad_output
    probe_path = WORK / "conv0-probe.onnx"
    if not probe_path.exists():
        onnx_utils.extract_model(
            str(FULL),
            str(probe_path),
            ["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len"],
            ["/pre_encode/conv/conv.0/Pad_output_0"],
        )
    probe_sess = ort.InferenceSession(str(probe_path), providers=["CPUExecutionProvider"])

    # Build remainder model
    conv0_name = "/pre_encode/conv/conv.0/Conv_output_0"
    remainder_path = WORK / "remainder.onnx"
    if not remainder_path.exists():
        m_full = onnx.load(str(FULL), load_external_data=True)
        kept = [n for n in m_full.graph.node if n.name != "/pre_encode/conv/conv.0/Conv"]
        extra = oh.make_tensor_value_info(conv0_name, onnx.TensorProto.FLOAT, [1, 256, "h", "w"])
        g = oh.make_graph(
            kept,
            "rem",
            list(m_full.graph.input) + [extra],
            list(m_full.graph.output),
            initializer=list(m_full.graph.initializer),
        )
        rem = oh.make_model(g, opset_imports=list(m_full.graph.opset_import))
        rem.ir_version = m_full.ir_version
        onnx.save_model(
            rem,
            str(remainder_path),
            save_as_external_data=True,
            all_tensors_to_one_file=False,
            location=".",
            size_threshold=1024,
        )
    remainder_sess = ort.InferenceSession(str(remainder_path), providers=["CPUExecutionProvider"])

    # 3. Process audio chunks
    pending = audio.copy()
    chunk_samps = fb.chunk_size_samples
    encoded_chunks = []
    n_chunks = 0

    while pending.size > 0 and n_chunks < 8:  # limit for speed
        if pending.size >= chunk_samps:
            chunk = pending[:chunk_samps]
            pending = pending[chunk_samps:]
        else:
            chunk = np.pad(pending, (0, chunk_samps - pending.size))
            pending = np.array([], dtype=np.float32)
        fb.update(chunk)
        features = fb.get_feature_buffer()

        # Get Pad_output from probe
        feeds = {
            "audio_signal": features,
            "length": fb_len,
            "cache_last_channel": cache_lc,
            "cache_last_time": cache_lt,
            "cache_last_channel_len": cache_lcl,
        }
        pad_out = np.asarray(probe_sess.run(None, feeds)[0], dtype=np.float32)

        # Run conv0 through ggml
        ggml_conv0 = run_ggml_node(
            conv0_nggb, {"/pre_encode/conv/conv.0/Pad_output_0": pad_out}, "conv0", WORK / f"chunk-{n_chunks}"
        )

        # Run remainder through ORT
        out_names = [
            "outputs",
            "encoded_lengths",
            "cache_last_channel_next",
            "cache_last_time_next",
            "cache_last_channel_next_len",
        ]
        feeds[conv0_name] = ggml_conv0
        results = remainder_sess.run(out_names, feeds)
        enc, enc_len, cache_lc, cache_lt, cache_lcl = results

        valid = int(enc_len[0])
        if valid > 0:
            encoded_chunks.append(enc.transpose(0, 2, 1)[:, :valid, :])
        n_chunks += 1

    print(f"Encoder done: {n_chunks} chunks, {time.time() - t0:.1f}s", file=sys.stderr)

    if not encoded_chunks:
        print("No valid encoder output", file=sys.stderr)
        return 1

    # 4. Decode
    encoded_all = np.concatenate(encoded_chunks, axis=1)
    enc_lens = np.array([encoded_all.shape[1]], dtype=np.int64)
    prompt = runtime._apply_offline_prompt_conditioning(encoded_all, enc_lens)

    state = model_cls._create_state()
    blank = model_cls._blank_idx
    tokens, timestamps = [], []
    joint_sess = runtime._decoder_joint_session
    from parakeet_run.nemotron_onnx_backend import _NemotronDecoderStepInputs

    di = _NemotronDecoderStepInputs()

    for fi in range(int(prompt.shape[1])):
        emitted = 0
        while True:
            logits, _, state = model_cls._decode_impl(
                joint_sess, blank, tokens, state, prompt[0, fi], decoder_inputs=di
            )
            token = int(logits.argmax())
            if token == blank:
                break
            tokens.append(token)
            timestamps.append(fi)
            emitted += 1
            if emitted >= 10:
                break

    text = _normalize_nemotron_output_text(model_cls._decode_tokens(tokens, timestamps, None).text)

    result = {"token_count": len(tokens), "tokens": tokens, "text": text, "elapsed_s": time.time() - t0}
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
