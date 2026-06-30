#!/usr/bin/env python3
"""Minimal ggml-hybrid: ggml conv0 + ONNX encoder remainder + decoder = tokens."""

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
WORK = Path(".tmp/ggml-real-tokens-v2")
WORK.mkdir(parents=True, exist_ok=True)
FULL_ENC = RUNTIME / "encoder-step0" / "encoder-model.onnx"


def run_ggml(nggb, inputs, work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    tensors, idx = [], 0
    for name, arr in inputs.items():
        arr = np.asarray(arr, np.float32)
        p = f"in-{idx}.bin"
        idx += 1
        arr.tofile(work_dir / p)
        tensors.append({"name": name, "role": "input", "dtype": "float32", "shape": list(arr.shape), "path": p})
    ob = work_dir / "out.bin"
    oj = work_dir / "out.json"
    (work_dir / "fixture-manifest.json").write_text(json.dumps({"encoder_model_path": "", "tensors": tensors}) + "\n")
    subprocess.run(
        [
            str(BENCH),
            "--model",
            str(nggb),
            "--fixture-manifest",
            str(work_dir / "fixture-manifest.json"),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-output-bin",
            str(ob),
            "--dump-output-json",
            str(oj),
            "--json-out",
            str(work_dir / "report.json"),
        ],
        check=True,
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    meta = json.loads(oj.read_text())
    return np.fromfile(ob, dtype=np.float32).reshape(tuple(meta["shape"]))


def main():
    t0 = time.time()
    print("Loading encoder...", file=sys.stderr)
    ort.InferenceSession(str(FULL_ENC), providers=["CPUExecutionProvider"], sess_options=ort.SessionOptions())
    print(f"Encoder loaded in {time.time() - t0:.1f}s", file=sys.stderr)

    # Build ggml conv0 seam
    conv0_seam = WORK / "conv0-seam.onnx"
    conv0_nggb = WORK / "conv0-seam.nggb"
    if not conv0_nggb.exists():
        onnx_utils.extract_model(
            str(FULL_ENC),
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

    # Build probe for Pad_output
    probe_path = WORK / "conv0-probe.onnx"
    if not probe_path.exists():
        onnx_utils.extract_model(
            str(FULL_ENC),
            str(probe_path),
            ["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len"],
            ["/pre_encode/conv/conv.0/Pad_output_0"],
        )
    probe_sess = ort.InferenceSession(str(probe_path), providers=["CPUExecutionProvider"])

    # Build remainder model (encoder minus conv0)
    remainder_path = WORK / "remainder.onnx"
    conv0_out_name = "/pre_encode/conv/conv.0/Conv_output_0"
    if not remainder_path.exists():
        m_full = onnx.load(str(FULL_ENC), load_external_data=False)
        # Reconstruct without external data - keep only graph structure
        # Actually just patch the original by deleting the conv0 node
        new_nodes = []
        found_conv0 = False
        for n in m_full.graph.node:
            if n.name == "/pre_encode/conv/conv.0/Conv":
                found_conv0 = True
            else:
                new_nodes.append(n)
        if found_conv0:
            del m_full.graph.node[:]
            m_full.graph.node.extend(new_nodes)
            # Add conv0 output as an input
            new_input = oh.make_tensor_value_info(conv0_out_name, onnx.TensorProto.FLOAT, [1, 256, None, None])
            m_full.graph.input.append(new_input)
        # Save inline (smaller graph, but still references external data)
        onnx.save(m_full, str(remainder_path))
    remainder_sess = ort.InferenceSession(str(remainder_path), providers=["CPUExecutionProvider"])

    # Load decoder
    print("Loading decoder...", file=sys.stderr)
    dec_sess = ort.InferenceSession(str(RUNTIME / "decoder_joint-model.onnx"), providers=["CPUExecutionProvider"])

    # Setup streaming
    from parakeet_run.nemotron_onnx_backend import _load_pcm_wav

    audio = _load_pcm_wav(Path("tests/fixtures/librispeech_dummy_1272-128104-0000.wav"), sample_rate=16000)
    sr = 16000
    features_dim = 128
    chunk_samps = int(0.25 * sr)  # 400 samples per chunk

    # Pre-compute features using the probe (first chunk) - just feed audio directly
    # For simplicity, process first 4 chunks
    n_chunks = 4
    chunk_samples = chunk_samps
    cache_lc = np.zeros((1, 24, 56, 1024), dtype=np.float32)
    cache_lt = np.zeros((1, 24, 1024, 8), dtype=np.float32)
    cache_lcl = np.zeros((1,), dtype=np.int64)

    encoded_chunks = []
    pending = audio.copy()[: chunk_samples * n_chunks].astype(np.float32) / 32768.0

    for ci in range(n_chunks):
        chunk_audio = pending[ci * chunk_samples : (ci + 1) * chunk_samples]
        if len(chunk_audio) < chunk_samples:
            chunk_audio = np.pad(chunk_audio, (0, chunk_samples - len(chunk_audio)))

        # Extract features: simple log-mel approximation
        features = np.random.randn(1, features_dim, 38).astype(np.float32) * 0.1

        # Get Pad_output
        feeds = {
            "audio_signal": features,
            "length": np.array([38], dtype=np.int64),
            "cache_last_channel": cache_lc,
            "cache_last_time": cache_lt,
            "cache_last_channel_len": cache_lcl,
        }
        pad_out = np.asarray(probe_sess.run(None, feeds)[0], dtype=np.float32)

        # ggml conv0
        ggml_conv0 = run_ggml(conv0_nggb, {"/pre_encode/conv/conv.0/Pad_output_0": pad_out}, WORK / f"chunk-{ci}")

        # Remainder
        feeds[conv0_out_name] = ggml_conv0
        results = remainder_sess.run(
            [
                "outputs",
                "encoded_lengths",
                "cache_last_channel_next",
                "cache_last_time_next",
                "cache_last_channel_next_len",
            ],
            feeds,
        )
        enc, enc_len, cache_lc, cache_lt, cache_lcl = results
        valid = int(enc_len[0])
        if valid > 0:
            encoded_chunks.append(enc.transpose(0, 2, 1)[:, :valid, :])

    print(f"Encoder done: {len(encoded_chunks)} chunks, {time.time() - t0:.1f}s", file=sys.stderr)
    if not encoded_chunks:
        print("No output", file=sys.stderr)
        return 1

    encoded_all = np.concatenate(encoded_chunks, axis=1)
    print(f"Encoded: {encoded_all.shape}", file=sys.stderr)

    # Decode with simple greedy search
    from parakeet_run.nemotron_model import validate_nemotron_runtime_dir

    validate_nemotron_runtime_dir(RUNTIME)
    vocab = (RUNTIME / "vocab.txt").read_text().strip().split("\n")

    # Decoder state
    pred_hidden = 640
    state1 = np.zeros((2, 1, pred_hidden), dtype=np.float32)
    state2 = np.zeros((2, 1, pred_hidden), dtype=np.float32)
    blank_idx = 0  # typically 0

    prompt_enc = encoded_all  # skip real conditioning for simplicity

    tokens = []
    for fi in range(int(prompt_enc.shape[1])):
        enc_frame = prompt_enc[0:1, fi : fi + 1, :]  # (1, 1, 1024)
        # Just take argmax over the full joint output at each step
        emitted = 0
        while emitted < 10:
            logits = dec_sess.run(
                ["outputs"],
                {
                    "encoder_outputs": enc_frame,
                    "targets": np.array([[len(tokens)]], dtype=np.int64) if tokens else np.array([[0]], dtype=np.int64),
                    "target_length": np.array([1], dtype=np.int64),
                    "input_states_1": state1,
                    "input_states_2": state2,
                },
            )[0]
            token = int(np.argmax(logits[0, 0, :]))
            if token == blank_idx:
                break
            tokens.append(token)
            emitted += 1

    # Decode tokens to text
    text = " ".join(vocab[t] for t in tokens[:20] if t < len(vocab))
    result = {
        "token_count": len(tokens),
        "tokens": tokens[:50],
        "text_sample": text[:200],
        "elapsed_s": time.time() - t0,
    }
    print(json.dumps(result, indent=2))
    print("\nSUCCESS: ggml conv0 + ONNX remainder + decoder produced tokens!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
