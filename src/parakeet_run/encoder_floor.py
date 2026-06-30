"""Numpy-only Conformer encoder forward pass — Phase 0 of Vulkan encoder backend.

Loads weights extracted by tools/benchmark_encoder_cpu_floor.py --extract-weights
and runs the full 24-layer Parakeet encoder in numpy with exact ORT CPU parity.

Usage:
    from parakeet_run.encoder_floor import ConformerEncoder
    enc = ConformerEncoder.from_weight_dir(".tmp/encoder-floor-weights-0048")
    features = enc.subsampling_forward(audio, lengths)   # or feed pre-encoded
    output, enc_lengths = enc.forward(features, lengths)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

# ── constants ──────────────────────────────────────────────────────────────
HIDDEN_SIZE = 1024
NUM_HEADS = 8
HEAD_DIM = 128
FFN_HIDDEN = 4096
NUM_LAYERS = 24
EPSILON = 1e-5


# ── numpy math ops ─────────────────────────────────────────────────────────


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + EPSILON) * weight + bias


def _silu(x: np.ndarray) -> np.ndarray:
    """SiLU: x * sigmoid(x). Numerically stable."""
    # For x >= 0: sigmoid = 1/(1+exp(-x))
    # For x < 0:  sigmoid = exp(x)/(1+exp(x))
    pos_mask = x >= 0
    result = np.empty_like(x)
    result[pos_mask] = x[pos_mask] / (1.0 + np.exp(-x[pos_mask]))
    neg_x = x[~pos_mask]
    result[~pos_mask] = neg_x * np.exp(neg_x) / (1.0 + np.exp(neg_x))
    return result


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _relative_shift(x: np.ndarray) -> np.ndarray:
    """Zero-pad right-shifted slices for relative positional attention."""
    B, H, T_q, T_k = x.shape
    out = np.zeros_like(x)
    for i in range(T_q):
        out[:, :, i, : T_k - i] = x[:, :, i, i:]
    return out


def _conv1d_pointwise(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """1x1 pointwise conv: weight[C_out, C_in, 1], x[B, T, C_in] → [B, T, C_out]."""
    return x @ weight[:, :, 0].T


def _conv1d_depthwise(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Depthwise conv (C channels independent). w[C, 1, K], b[C], x[B, T, C] → [B, T, C]."""
    B, T, C = x.shape
    K = w.shape[-1]
    pad = (K - 1) // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
    out = np.zeros_like(x)
    for c in range(C):
        for t in range(T):
            out[:, t, c] = np.sum(xp[:, t : t + K, c] * w[c, 0, :], axis=1)
    return out + b


# ── attention ──────────────────────────────────────────────────────────────


@lru_cache(maxsize=None)
def _relative_shift_indices(T: int) -> np.ndarray:
    starts = (T - 1) - np.arange(T, dtype=np.int64)
    return starts[:, None] + np.arange(T, dtype=np.int64)[None, :]


def _multi_head_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    pos_enc_k: np.ndarray,
    pos_bias_u: np.ndarray,
    pos_bias_v: np.ndarray,
    scale: float,
    mask: np.ndarray | None,
) -> np.ndarray:
    B, T, D = q.shape  # D=1024
    H = NUM_HEADS
    d = HEAD_DIM  # 128

    q_h = q.reshape(B, T, H, d).transpose(0, 2, 1, 3)  # [B, H, T, d]
    k_h = k.reshape(B, T, H, d).transpose(0, 2, 1, 3)  # [B, H, T, d]
    v_h = v.reshape(B, T, H, d).transpose(0, 2, 1, 3)  # [B, H, T, d]

    # pos_enc may have more frames than T (e.g. 19 vs 10)
    T_pos = pos_enc_k.shape[1]
    # ORT uses perm [0, 2, 3, 1] for pos: [B, T_pos, H, d] → [B, H, d, T_pos]
    p_h = pos_enc_k.reshape(B, T_pos, H, d).transpose(0, 2, 3, 1)

    q_u = q_h + pos_bias_u.reshape(1, H, 1, d)
    q_v = q_h + pos_bias_v.reshape(1, H, 1, d)

    scores = q_u @ k_h.transpose(0, 1, 3, 2)  # [B, H, T, T]
    # BD score: [B, H, T, d] @ [B, H, d, T_pos] = [B, H, T, T_pos]
    score_bd = q_v @ p_h
    scores += np.take_along_axis(score_bd, _relative_shift_indices(T)[None, None, :, :], axis=-1)
    scores /= scale

    if mask is not None:
        # ORT Where(condition, fill_value, scores): True=masked, False=keep
        np.copyto(scores, -10000.0, where=mask[:, np.newaxis, :, :] > 0.5)

    scores -= np.max(scores, axis=-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= np.sum(scores, axis=-1, keepdims=True)

    ctx = scores @ v_h  # [B, H, T, 128]
    return ctx.transpose(0, 2, 1, 3).reshape(B, T, D)


# ── conformer layer ───────────────────────────────────────────────────────


@dataclass(frozen=True)
class LayerWeights:
    norm_ff1_w: np.ndarray
    norm_ff1_b: np.ndarray
    ff1_exp_w: np.ndarray  # [1024, 4096]
    ff1_out_w: np.ndarray  # [4096, 1024]
    ff1_scale: float

    norm_attn_w: np.ndarray
    norm_attn_b: np.ndarray
    q_w: np.ndarray  # [1024, 1024]
    k_w: np.ndarray  # [1024, 1024]
    v_w: np.ndarray  # [1024, 1024]
    pos_w: np.ndarray  # [1024, 1024]
    pos_bias_u: np.ndarray  # [8, 128]
    pos_bias_v: np.ndarray  # [8, 128]
    out_proj_w: np.ndarray  # [1024, 1024]
    score_scale: float

    norm_conv_w: np.ndarray
    norm_conv_b: np.ndarray
    conv_pw1_w: np.ndarray  # [2048, 1024, 1]
    conv_dw_w: np.ndarray  # [1024, 1, 9]
    conv_dw_b: np.ndarray  # [1024]
    conv_pw2_w: np.ndarray  # [1024, 1024, 1]

    norm_ff2_w: np.ndarray
    norm_ff2_b: np.ndarray
    ff2_exp_w: np.ndarray  # [1024, 4096]
    ff2_out_w: np.ndarray  # [4096, 1024]
    ff2_scale: float

    norm_out_w: np.ndarray
    norm_out_b: np.ndarray


def _layer_forward(
    x: np.ndarray,
    pos_enc: np.ndarray,
    attn_mask: np.ndarray | None,
    conv_mask: np.ndarray,
    w: LayerWeights,
) -> np.ndarray:
    # FFN1
    r = x
    x_n = _layer_norm(x, w.norm_ff1_w, w.norm_ff1_b)
    x = r + _silu(x_n @ w.ff1_exp_w) @ w.ff1_out_w * w.ff1_scale

    # Attention
    r = x
    x_n = _layer_norm(x, w.norm_attn_w, w.norm_attn_b)
    attn = _multi_head_attention(
        x_n @ w.q_w,
        x_n @ w.k_w,
        x_n @ w.v_w,
        pos_enc @ w.pos_w,
        w.pos_bias_u,
        w.pos_bias_v,
        w.score_scale,
        attn_mask,
    )
    x = r + attn @ w.out_proj_w

    # Conv
    r = x
    x_n = _layer_norm(x, w.norm_conv_w, w.norm_conv_b)
    x_pw1 = _conv1d_pointwise(x_n, w.conv_pw1_w)  # [B,T,2048]
    half1, half2 = np.split(x_pw1, 2, axis=-1)
    # ORT: half1 (split[0]) = act, half2 (split[1]) = gate → sigmoid → Mul
    gate, act = half2, half1
    # GLU: sigmoid(gate) * act
    pos = gate >= 0
    x_glu = np.empty_like(act)
    x_glu[pos] = act[pos] / (1.0 + np.exp(-gate[pos]))
    x_glu[~pos] = act[~pos] * np.exp(gate[~pos]) / (1.0 + np.exp(gate[~pos]))
    # Depthwise conv + SiLU activation
    x_dw = _conv1d_depthwise(x_glu * (1.0 - conv_mask[:, :, None]), w.conv_dw_w, w.conv_dw_b)
    x_dw = _silu(x_dw)  # SiLU activation after depthwise conv
    x = r + _conv1d_pointwise(x_dw, w.conv_pw2_w)

    # FFN2
    r = x
    x_n = _layer_norm(x, w.norm_ff2_w, w.norm_ff2_b)
    x = r + _silu(x_n @ w.ff2_exp_w) @ w.ff2_out_w * w.ff2_scale

    # Final LayerNorm
    return _layer_norm(x, w.norm_out_w, w.norm_out_b)


# ── encoder ────────────────────────────────────────────────────────────────


@dataclass
class ConformerEncoder:
    layers: list[LayerWeights]

    def forward(
        self,
        features: np.ndarray,
        lengths: np.ndarray,
        pos_enc: np.ndarray | None = None,
        attn_mask: np.ndarray | None = None,
        conv_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run full 24-layer encoder.

        Args:
            features: [B, T, 1024]  (post-subsampling)
            lengths: [B]
        Returns: outputs [B, T, 1024], encoded_lengths [B]
        """
        B, T, _ = features.shape

        if pos_enc is None:
            pos_enc = np.zeros((B, T, 1024), dtype=np.float32)
        if attn_mask is None:
            attn_mask = _make_attn_mask(T, lengths)
        if conv_mask is None:
            conv_mask = _make_conv_mask(T, lengths)

        x = features.astype(np.float32, copy=False)
        for w in self.layers:
            x = _layer_forward(x, pos_enc, attn_mask, conv_mask, w)
        return x, lengths

    @staticmethod
    def from_weight_dir(weight_dir: str | Path) -> "ConformerEncoder":
        """Load from a weight directory created by --extract-weights."""
        weight_dir = Path(weight_dir)
        with open(weight_dir / "encoder-initializers-metadata.json") as f:
            meta = json.load(f)
        name_to_path: dict[str, Path] = {}
        for e in meta["initializers"]:
            name_to_path[e["name"]] = weight_dir / e["path"]

        # Load layer mapping
        map_path = weight_dir / "encoder-layer-weight-mapping.json"
        if not map_path.exists():
            raise FileNotFoundError(
                f"Missing {map_path}. Run: python3 -c 'from parakeet_run.encoder_floor import write_weight_mapping; "
                f'write_weight_mapping("{weight_dir}")\''
            )
        with open(map_path) as f:
            mapping = json.load(f)

        layers = []
        for layer_idx in range(NUM_LAYERS):
            m = mapping[str(layer_idx)]

            def ld(key: str) -> np.ndarray:
                path = name_to_path.get(m.get(key, ""))
                if path is None:
                    raise KeyError(f"Missing weight key '{key}' for layer {layer_idx}. Available: {sorted(m.keys())}")
                return np.load(str(path))

            layers.append(
                LayerWeights(
                    norm_ff1_w=ld("norm_ff1_weight"),
                    norm_ff1_b=ld("norm_ff1_bias"),
                    ff1_exp_w=ld("ff1_exp_weight"),
                    ff1_out_w=ld("ff1_out_weight"),
                    ff1_scale=m.get("ff1_out_scale", 0.5),
                    norm_attn_w=ld("norm_self_att_weight"),
                    norm_attn_b=ld("norm_self_att_bias"),
                    q_w=ld("q_weight"),
                    k_w=ld("k_weight"),
                    v_w=ld("v_weight"),
                    pos_w=ld("pos_weight"),
                    pos_bias_u=ld("pos_bias_u"),
                    pos_bias_v=ld("pos_bias_v"),
                    out_proj_w=ld("out_proj_weight"),
                    score_scale=m.get("score_scale", 11.3137084990),
                    norm_conv_w=ld("norm_conv_weight"),
                    norm_conv_b=ld("norm_conv_bias"),
                    conv_pw1_w=ld("conv_pw1_weight"),
                    conv_dw_w=ld("conv_dw_weight"),
                    conv_dw_b=ld("conv_dw_bias"),
                    conv_pw2_w=ld("conv_pw2_weight"),
                    norm_ff2_w=ld("norm_ff2_weight"),
                    norm_ff2_b=ld("norm_ff2_bias"),
                    ff2_exp_w=ld("ff2_exp_weight"),
                    ff2_out_w=ld("ff2_out_weight"),
                    ff2_scale=m.get("ff2_out_scale", 0.5),
                    norm_out_w=ld("norm_out_weight"),
                    norm_out_b=ld("norm_out_bias"),
                )
            )
        return ConformerEncoder(layers=layers)


def write_weight_mapping(weight_dir: str | Path, model_path: str | None = None) -> None:  # noqa: C901
    """Generate encoder-layer-weight-mapping.json into the weight directory.

    Requires the ONNX CPU-reference model to trace the graph structure.
    """
    weight_dir = Path(weight_dir)
    if model_path is None:
        model_path = ".tmp/clean-path-cpu-reference/encoder-model.onnx"
    model_path = Path(model_path)

    import re as _re
    from collections import defaultdict as _dd

    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    init_map = {i.name: [d for d in i.dims] for i in model.graph.initializer}

    producers: dict[str, object] = {}
    consumers: _dd[str, list[object]] = _dd(list)
    for node in model.graph.node:
        for out in node.output:
            producers[out] = node
        for inp in node.input:
            consumers[inp].append(node)

    lw: dict[int, dict[str, object]] = {li: {} for li in range(NUM_LAYERS)}

    # LayerNorm weights
    for node in model.graph.node:
        if node.op_type != "LayerNormalization":
            continue
        m = _re.search(r"layers\.(\d+)", node.name)
        if not m:
            continue
        layer = int(m.group(1))
        nl = node.name.lower()
        wts = [i for i in node.input if i in init_map]
        if len(wts) < 2:
            continue
        tags = {
            "norm_feed_forward1": ("norm_ff1_weight", "norm_ff1_bias"),
            "norm_feed_forward2": ("norm_ff2_weight", "norm_ff2_bias"),
            "norm_self_att": ("norm_self_att_weight", "norm_self_att_bias"),
            "norm_conv": ("norm_conv_weight", "norm_conv_bias"),
            "norm_out": ("norm_out_weight", "norm_out_bias"),
        }
        for tag, (wkey, bkey) in tags.items():
            if tag in nl:
                lw[layer][wkey] = wts[0]
                lw[layer][bkey] = wts[1]

    # Q/K/V/pos MatMul weights
    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        m = _re.search(r"layers\.(\d+)", node.name)
        if not m:
            continue
        layer = int(m.group(1))
        nl = node.name.lower()
        wts = [i for i in node.input if i in init_map and i.startswith("onnx::")]
        if not wts:
            continue
        tags2 = {
            "linear_q/matmul": "q_weight",
            "linear_k/matmul": "k_weight",
            "linear_v/matmul": "v_weight",
            "linear_pos/matmul": "pos_weight",
        }
        for tag, key in tags2.items():
            if tag in nl:
                lw[layer][key] = wts[0]

    # FFN SiLU expansion
    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        if "FusedSiluKeep" not in node.name and "FusedSilu" not in node.name:
            continue
        m = _re.search(r"layers\.(\d+)", node.name)
        if not m:
            continue
        layer = int(m.group(1))
        nl = node.name.lower()
        wts = [i for i in node.input if i in init_map and i.startswith("onnx::")]
        if not wts:
            continue
        if "feed_forward1" in nl:
            lw[layer]["ff1_exp_weight"] = wts[0]
        elif "feed_forward2" in nl:
            lw[layer]["ff2_exp_weight"] = wts[0]

    # FFN output contraction
    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        if "FusedMul" not in node.name:
            continue
        m = _re.search(r"layers\.(\d+)", node.name)
        if not m:
            continue
        layer = int(m.group(1))
        wts = [i for i in node.input if i in init_map and i.startswith("onnx::")]
        if not wts:
            continue
        base = node.name.split("__")[0]
        last = base.split("/")[-1]
        if last == "Mul":
            lw[layer]["ff1_out_weight"] = wts[0]
        elif last == "Mul_1":
            lw[layer]["ff2_out_weight"] = wts[0]

    # out_proj
    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        if "FusedAdd" not in node.name:
            continue
        m = _re.search(r"layers\.(\d+)", node.name)
        if not m:
            continue
        layer = int(m.group(1))
        wts = [i for i in node.input if i in init_map and i.startswith("onnx::")]
        if not wts:
            continue
        if tuple(init_map.get(wts[0], [])) == (1024, 1024):
            lw[layer]["out_proj_weight"] = wts[0]

    # Conv weights
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        m = _re.search(r"layers\.(\d+)", node.name)
        if not m:
            continue
        layer = int(m.group(1))
        nl = node.name.lower()
        all_inps = [i for i in node.input if i in init_map]
        if not all_inps:
            continue
        if "pointwise_conv1" in nl:
            lw[layer]["conv_pw1_weight"] = all_inps[0]
        elif "pointwise_conv2" in nl:
            lw[layer]["conv_pw2_weight"] = all_inps[0]
        elif "depthwise_conv" in nl or (len(all_inps) >= 2 and "onnx::Conv" in str(all_inps[1])):
            # Depthwise conv: input[0]=activation, input[1]=weight, input[2]=bias
            lw[layer]["conv_dw_weight"] = node.input[1] if len(node.input) > 1 else ""
            lw[layer]["conv_dw_bias"] = node.input[2] if len(node.input) > 2 else ""

    # pos_bias
    for node in model.graph.node:
        if node.op_type != "Add":
            continue
        m = _re.search(r"layers\.(\d+)", node.name)
        if not m:
            continue
        layer = int(m.group(1))
        for inp in node.input:
            if "pos_bias_u" in inp:
                lw[layer]["pos_bias_u"] = inp
            elif "pos_bias_v" in inp:
                lw[layer]["pos_bias_v"] = inp

    for li in range(NUM_LAYERS):
        lw[li].update({"ff1_out_scale": 0.5, "ff2_out_scale": 0.5, "score_scale": 11.3137084990})

    with open(weight_dir / "encoder-layer-weight-mapping.json", "w") as f:
        json.dump({str(k): v for k, v in sorted(lw.items())}, f, indent=2)


def _make_attn_mask(T: int, lengths: np.ndarray) -> np.ndarray:
    """Build attention mask: [B, T, T]. True = masked/blocked, False = valid (ORT convention)."""
    B = len(lengths)
    mask = np.ones((B, T, T), dtype=np.float32)  # all masked by default
    for b in range(B):
        L = min(int(lengths[b]), T)
        mask[b, :L, :L] = 0.0  # valid region = False
    return mask


def _make_conv_mask(T: int, lengths: np.ndarray) -> np.ndarray:
    """Build conv mask: [B, T]. True = masked/blocked, False = valid (ORT convention)."""
    B = len(lengths)
    mask = np.ones((B, T), dtype=np.float32)
    for b in range(B):
        L = min(int(lengths[b]), T)
        mask[b, :L] = 0.0
    return mask
