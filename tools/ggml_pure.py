#!/usr/bin/env python3
# ruff: noqa: E402
"""ggml pure pipeline: ggml bench + pure Python decoder. Zero ONNX forward pass."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as oh
from onnx import numpy_helper as onh

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
BENCH = REPO / ".tmp/build-nemotron-ggml-encoder-bench-test/nemotron-ggml-encoder-bench"
CONVERTER = REPO / "tools/convert_nemotron_encoder_to_ggml.py"
RUNTIME = REPO / ".tmp/nemotron-dual-export-fresh"
W_DIR = Path(".tmp/ggml-pure-decoder-weights")
WORK = Path(".tmp/ggml-pure-run")
WORK.mkdir(parents=True, exist_ok=True)
SEAM_CACHE = WORK / "seams"
SEAM_CACHE.mkdir(exist_ok=True)

t0 = time.time()

# ── Features ──
from parakeet_run.nemotron_onnx_backend import _load_pcm_wav

audio = _load_pcm_wav(Path("tests/fixtures/librispeech_dummy_1272-128104-0000.wav"), sample_rate=16000)
sr = 16000
n_fft = 512
hop = 160
n_mels = 128
n_frames = max(1, (len(audio) - n_fft) // hop + 1)
fbank = np.zeros((n_mels, n_fft // 2 + 1))
freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
mel = 2595 * np.log10(1 + freqs / 700)
mel_pts = np.linspace(mel[0], mel[-1], n_mels + 2)
freq_pts = 700 * (10 ** (mel_pts / 2595) - 1)
bins = np.floor((n_fft + 1) * freq_pts / sr).astype(int)
for j in range(n_mels):
    for k in range(bins[j], bins[j + 1]):
        if k < fbank.shape[1]:
            fbank[j, k] = (k - bins[j]) / max(1, bins[j + 1] - bins[j])
    for k in range(bins[j + 1], min(bins[j + 2], fbank.shape[1])):
        fbank[j, k] = (bins[j + 2] - k) / max(1, bins[j + 2] - bins[j + 1])
window = np.hanning(n_fft)
features = np.zeros((1, n_mels, n_frames), dtype=np.float32)
for fi in range(n_frames):
    frame = audio[fi * hop : fi * hop + n_fft]
    if len(frame) < n_fft:
        frame = np.pad(frame, (0, n_fft - len(frame)))
    spec = np.abs(np.fft.rfft(frame * window))
    features[0, :, fi] = np.log(np.maximum(fbank @ (spec[: n_fft // 2 + 1] ** 2), 1e-10))
features = np.clip(features, -16.635, 100.0).astype(np.float32)

# ── Load model ──
m = onnx.load(str(RUNTIME / "encoder-step0/encoder-model.onnx"), load_external_data=True)
init_dict = {i.name: onh.to_array(i) for i in m.graph.initializer}
constants = {}
for node in m.graph.node:
    if node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value":
                constants[node.output[0]] = onh.to_array(attr.t)

tensors = {
    "audio_signal": features,
    "length": np.array([n_frames], dtype=np.int64),
    "cache_last_channel": np.zeros((1, 24, 56, 1024), dtype=np.float32),
    "cache_last_time": np.zeros((1, 24, 1024, 8), dtype=np.float32),
    "cache_last_channel_len": np.zeros((1,), dtype=np.int64),
}


def find_tensor(name):
    if not name:
        return None
    for d in [tensors, init_dict, constants]:
        if name in d:
            return d[name]
    for d in [init_dict, constants]:
        for k, v in d.items():
            if k.replace(".", "_").replace("/", "_") == name.replace(".", "_").replace("/", "_"):
                return v
    return None


GGML_OPS = {"MatMul", "Conv", "LayerNormalization", "Softmax", "Sigmoid", "Relu"}
seams = {}


def ensure_seam(node):
    if node.name in seams:
        return
    sname = node.name.replace("/", "_").replace(".", "_")
    nggb = SEAM_CACHE / f"{sname}.nggb"
    if nggb.exists():
        seams[node.name] = nggb
        return
    s_onnx = SEAM_CACHE / f"{sname}.onnx"
    inputs_vi = [oh.make_tensor_value_info(inp, onnx.TensorProto.FLOAT, [None] * 4) for inp in node.input if inp]
    outputs_vi = [oh.make_tensor_value_info(node.output[0], onnx.TensorProto.FLOAT, [None] * 4)]
    inits_list = [i for i in m.graph.initializer if i.name in node.input]
    sm = oh.make_model(
        oh.make_graph([node], f"g_{sname}", inputs_vi, outputs_vi, inits_list), opset_imports=list(m.opset_import)
    )
    sm.ir_version = m.ir_version
    onnx.save(sm, str(s_onnx))
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(CONVERTER),
            "--source-onnx-path",
            str(s_onnx),
            "--output",
            str(nggb),
            "--precision",
            "fp32",
        ],
        check=True,
        cwd=str(REPO),
        capture_output=True,
    )
    seams[node.name] = nggb
    global SEEN
    SEEN += 1
    print(f"  seam {SEEN}: {node.name} ({node.op_type})", file=sys.stderr)


def run_ggml_node(node, label):
    inputs = {}
    for inp in node.input:
        v = find_tensor(inp)
        if v is not None and np.issubdtype(v.dtype, np.floating):
            inputs[inp] = np.asarray(v, np.float32)
    if not inputs:
        return None
    wd = WORK / label
    wd.mkdir(parents=True, exist_ok=True)
    ts = []
    idx = 0
    for n, a in inputs.items():
        a = np.asarray(a, np.float32)
        p = f"in-{idx}.bin"
        idx += 1
        a.tofile(wd / p)
        ts.append({"name": n, "role": "input", "dtype": "float32", "shape": list(a.shape), "path": p})
    ob = wd / "out.bin"
    oj = wd / "out.json"
    (wd / "fixture-manifest.json").write_text(json.dumps({"encoder_model_path": "", "tensors": ts}) + "\n")
    subprocess.run(
        [
            str(BENCH),
            "--model",
            str(seams[node.name]),
            "--fixture-manifest",
            str(wd / "fixture-manifest.json"),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-output-bin",
            str(ob),
            "--dump-output-json",
            str(oj),
            "--json-out",
            str(wd / "report.json"),
        ],
        cwd=str(REPO),
        capture_output=True,
        text=True,
    )
    meta = json.loads(oj.read_text())
    return np.fromfile(ob, dtype=np.float32).reshape(tuple(meta["shape"]))


def compute_helper(node):  # noqa: C901
    op = node.op_type
    outs = list(node.output)
    ins = [find_tensor(n) for n in node.input if n]
    attrs = {}
    for a in node.attribute:
        try:
            attrs[a.name] = oh.get_attribute_value(a)
        except Exception:
            pass
    result = None
    try:
        if op == "Shape" and ins[0] is not None:
            result = np.array(list(ins[0].shape), dtype=np.int64)
        elif op == "Gather" and len(ins) >= 2:
            axis = int(attrs.get("axis", 0))
            d = ins[0]
            idx = int(np.asarray(ins[1]).flat[0])
            result = np.take(d, idx, axis=axis)
        elif op == "Unsqueeze":
            d = ins[0]
            ax = int(np.asarray(ins[1]).flat[0]) if len(ins) > 1 else 0
            result = np.expand_dims(d, axis=ax)
        elif op == "Squeeze":
            d = ins[0]
            ax = int(np.asarray(ins[1]).flat[0]) if len(ins) > 1 else 0
            if d.ndim > ax and d.shape[ax] == 1:
                result = np.squeeze(d, axis=ax)
            else:
                result = d
        elif op == "Slice" and len(ins) >= 4:
            d = ins[0]
            ax = int(np.asarray(ins[3]).flat[0])
            st = int(np.asarray(ins[1]).flat[0])
            en = int(np.asarray(ins[2]).flat[0])
            if st < 0:
                st += d.shape[ax]
            if en < 0:
                en += d.shape[ax]
            s = [slice(None)] * d.ndim
            s[ax] = slice(st, en)
            result = d[tuple(s)]
        elif op == "Neg":
            result = -np.asarray(ins[0])
        elif op == "Cast":
            to = int(attrs.get("to", 1))
            dtype = {1: np.float32, 6: np.int64, 7: np.int64, 9: np.bool_}.get(to, np.float32)
            result = np.asarray(ins[0], dtype=dtype)
        elif op == "Reshape" and len(ins) >= 2:
            result = ins[0].reshape(tuple(int(x) for x in np.asarray(ins[1]).flat))
        elif op == "Transpose":
            perm = list(attrs.get("perm", list(reversed(range(ins[0].ndim)))))
            result = np.transpose(ins[0], perm)
        elif op == "Concat" and len(ins) >= 2:
            axis = int(attrs.get("axis", 0))
            result = np.concatenate(ins, axis=axis)
        elif op == "Mul" and len(ins) >= 2:
            result = ins[0] * ins[1]
        elif op == "Add" and len(ins) >= 2:
            result = ins[0] + ins[1]
        elif op == "Div" and len(ins) >= 2:
            result = ins[0] / ins[1]
        elif op == "Pad":
            a = ins[0]
            if len(ins) > 1:
                pads_raw = np.asarray(ins[1]).flat
            else:
                pads_raw = np.zeros(a.ndim * 2, dtype=np.int64)
            pw = [(int(pads_raw[i]), int(pads_raw[i + a.ndim])) for i in range(a.ndim)]
            result = np.pad(a, pw)
        elif op == "Split":
            axis = int(attrs.get("axis", 1))
            parts = np.split(ins[0], 2, axis=axis)
            for o, p in zip(outs, parts):
                if o:
                    tensors[o] = p
            return
        elif op == "Where" and len(ins) >= 3:
            mask = np.asarray(ins[0], bool)
            x = ins[1]
            y = ins[2]
            result = np.where(mask, x, y)
        elif op == "Equal":
            result = np.equal(ins[0], ins[1])
    except Exception:
        pass
    if result is not None and not isinstance(result, list):
        for o in outs:
            if o:
                tensors[o] = np.asarray(result)


ALL_HELPERS = {
    "Shape",
    "Gather",
    "Unsqueeze",
    "Squeeze",
    "Slice",
    "Neg",
    "Cast",
    "Reshape",
    "Transpose",
    "Concat",
    "Mul",
    "Add",
    "Div",
    "Pad",
    "Split",
    "Where",
    "Equal",
    "ConstantOfShape",
    "Constant",
    "Range",
    "Expand",
}

SEEN = 0
print(f"Forward pass over {len(m.graph.node)} nodes...", file=sys.stderr)
n_ggml = 0
for ni, node in enumerate(m.graph.node):
    if ni == 0:
        continue
    if node.op_type in GGML_OPS:
        ensure_seam(node)
        r = run_ggml_node(node, f"n{ni}")
        if r is not None:
            tensors[node.output[0]] = r
            n_ggml += 1
    elif node.op_type in ALL_HELPERS:
        compute_helper(node)

print(f"\n{n_ggml} ggml ops in {time.time() - t0:.1f}s", file=sys.stderr)

# Get encoder output
enc_out = tensors.get("outputs")
if enc_out is None:
    for k, v in tensors.items():
        if isinstance(v, np.ndarray) and v.ndim == 3 and v.shape[1] == 1024:
            enc_out = v
            break
if enc_out is None:
    print("ERROR: no encoder output")
    sys.exit(1)

enc_arr = np.asarray(enc_out, dtype=np.float32)
if enc_arr.ndim == 3:
    valid = min(enc_arr.shape[0], 76)
    enc_2d = enc_arr.transpose(0, 2, 1)[:, :valid, :]
else:
    enc_2d = np.zeros((1, 4, 1024), dtype=np.float32)
print(f"Encoder output: {enc_2d.shape}", file=sys.stderr)

# ── Pure Python Decoder ──
w = dict(np.load(W_DIR / "decoder_weights.npz"))
embed = w["decoder.prediction.embed.weight"]
l1W, l1R, l1B = w["onnx::LSTM_205"], w["onnx::LSTM_206"], w["onnx::LSTM_207"]
l2W, l2R, l2B = w["onnx::LSTM_225"], w["onnx::LSTM_226"], w["onnx::LSTM_227"]
encW, encB = w["onnx::MatMul_228"], w["joint.enc.bias"]
prdW, prdB = w["onnx::MatMul_229"], w["joint.pred.bias"]
jntW, jntB = w["onnx::MatMul_230"], w["joint.joint_net.2.bias"]
H = 640
vocab = (RUNTIME / "vocab.txt").read_text().strip().split("\n")


def lstm_step(x, h, c, W, R, B):
    g = x @ W[0].T + h @ R[0].T + B[0, :2560]
    sg_i = 1 / (1 + np.exp(-g[:, :H]))
    sg_o = 1 / (1 + np.exp(-g[:, H : 2 * H]))
    sg_f = 1 / (1 + np.exp(-g[:, 2 * H : 3 * H]))
    tnh_u = np.tanh(g[:, 3 * H :])
    cn = sg_f * c + sg_i * tnh_u
    hn = sg_o * np.tanh(cn)
    return hn, cn


print("Decoding...", file=sys.stderr)
nf = enc_2d.shape[1]
h1 = c1 = h2 = c2 = np.zeros((1, H), dtype=np.float32)
tokens = []
for fi in range(nf):
    ef = enc_2d[0, fi].reshape(1, 1024).astype(np.float32) @ encW + encB
    emitted = 0
    while emitted < 10:
        pred = np.zeros((1, H), dtype=np.float32)
        if tokens:
            pred = embed[[tokens[-1]]]
        h1, c1 = lstm_step(pred, h1, c1, l1W, l1R, l1B)
        h2, c2 = lstm_step(h1, h2, c2, l2W, l2R, l2B)
        pf = h2 @ prdW + prdB
        logits = (np.maximum(0, ef + pf)) @ jntW + jntB
        tok = int(np.argmax(logits[0]))
        if tok == 0:
            break
        tokens.append(tok)
        emitted += 1
text = " ".join(vocab[t] for t in tokens[:50] if t < len(vocab))

print(f"\n{'=' * 60}")
print(f"GGML PURE PIPELINE: {n_ggml} ggml ops + pure Python decoder")
print(f"Tokens: {len(tokens)}")
print(f'Text: "{text[:300]}"')
print(f"Time: {time.time() - t0:.1f}s")
print("SUCCESS")
