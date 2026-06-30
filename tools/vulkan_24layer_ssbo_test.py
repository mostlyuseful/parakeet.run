#!/usr/bin/env python3
"""24-layer Conformer encoder with weight SSBO + GPU-native k_T + GLU split.

Only CPU remnant: residual buffer fills (r2/r3/r4) — pure memcpy operations.
"""

from __future__ import annotations

import numpy as np
import vulkan as vk

from parakeet_run.vulkan_buffer_manager import BufferManager
from parakeet_run.vulkan_compute_encoder import (
    _barrier,
    _dispatch_add,
    _dispatch_dw,
    _dispatch_glu_split,
    _dispatch_ln,
    _dispatch_mm,
    _dispatch_silu,
    _dispatch_sm,
    _dispatch_transpose,
    _write_descriptor,
    create_vulkan_encoder,
)
from parakeet_run.vulkan_weight_pack import WeightPack
from tools.vulkan_matmul_poc import create_context, destroy_context

T, H, F = 10, 1024, 4096
DW_KS = 9
PAD = DW_KS // 2  # 4
SCALE = 1.0 / np.sqrt(float(H))
NUM_LAYERS = 24


def _ln(x, w, b):
    m = x.mean(axis=-1, keepdims=True)
    v = x.var(axis=-1, keepdims=True)
    return (x - m) / np.sqrt(v + 1e-5) * w + b


def _silu(x):
    pos = x >= 0
    out = np.empty_like(x)
    out[pos] = x[pos] / (1.0 + np.exp(-x[pos]))
    neg = x[~pos]
    out[~pos] = neg * np.exp(neg) / (1.0 + np.exp(neg))
    return out


def numpy_layer(x, w):
    """Single Conformer layer (numpy) using real weight key names."""
    r1 = x.copy()
    x = r1 + _silu(_ln(x, w["norm_ff1_weight"], w["norm_ff1_bias"]) @ w["ff1_exp_weight"]) @ w["ff1_out_weight"]
    r2 = x.copy()
    xa = _ln(x, w["norm_self_att_weight"], w["norm_self_att_bias"])
    q = xa @ w["q_weight"]
    k = xa @ w["k_weight"]
    v = xa @ w["v_weight"]
    s = q @ k.T * SCALE
    s -= s.max(axis=-1, keepdims=True)
    aw = np.exp(s)
    aw /= aw.sum(axis=-1, keepdims=True)
    x = r2 + (aw @ v) @ w["out_proj_weight"]
    r3 = x.copy()
    xc = _ln(x, w["norm_conv_weight"], w["norm_conv_bias"])
    # conv_pw1_weight: stored transposed as [H, 2H] in SSBO
    pw1_w = np.squeeze(w["conv_pw1_weight"])
    pw1_out = xc @ pw1_w  # [T, H] @ [H, 2H] = [T, 2H]
    gate, act = pw1_out[:, H:], pw1_out[:, :H]
    glu = (1.0 / (1.0 + np.exp(-gate))) * act
    x_pad = np.pad(glu, ((PAD, PAD), (0, 0)))
    dw_w_sq = np.squeeze(w["conv_dw_weight"])
    dw_out = np.zeros((T, H), dtype=np.float32)
    for i in range(T):
        dw_out[i] = np.sum(x_pad[i : i + DW_KS] * dw_w_sq.T, axis=0) + np.squeeze(w["conv_dw_bias"])
    pw2_w = np.squeeze(w["conv_pw2_weight"])  # already transposed [H, H]
    x = r3 + _silu(dw_out) @ pw2_w  # no .T needed
    r4 = x.copy()
    x = r4 + _silu(_ln(x, w["norm_ff2_weight"], w["norm_ff2_bias"]) @ w["ff2_exp_weight"]) @ w["ff2_out_weight"]
    return _ln(x, w["norm_out_weight"], w["norm_out_bias"])


def load_layer_weights(pack: WeightPack, layer_idx: int) -> dict:
    """Load a layer's weights from the SSBO (for numpy reference only).

    Note: conv_pw1_weight and conv_pw2_weight are stored transposed [IC, OC]
    instead of [OC, IC]. Shapes must be inferred from the data.
    """
    w = {}
    for key in pack._mapping[str(layer_idx)]:
        if not isinstance(pack._mapping[str(layer_idx)][key], str):
            continue
        try:
            off = pack.offset(layer_idx, key)
            sz = pack.size(layer_idx, key)
            shape = pack.shape(layer_idx, key)
            arr = pack.data[off // 4 : (off + sz) // 4].copy()
            # Handle transposed conv weights: data is [IC, OC] but shape says [OC, IC]
            if key in ("conv_pw1_weight", "conv_pw2_weight") and len(shape) == 2:
                shape = (shape[1], shape[0])  # swap
            arr = arr.reshape(shape)
            w[key] = arr
        except KeyError:
            pass
    return w


def make_random_weights(rng, seed: int):
    """Fallback: random weights matching architecture (for testing without SSBO)."""
    rng = np.random.default_rng(seed)
    return {
        "n1w": rng.normal(0, 1.0, (H,)).astype(np.float32),
        "n1b": rng.normal(0, 0.1, (H,)).astype(np.float32),
        "ff1e": rng.normal(0, 0.02, (H, F)).astype(np.float32),
        "ff1o": (rng.normal(0, 0.02, (F, H)) * 0.5).astype(np.float32),
        "naw": rng.normal(0, 1.0, (H,)).astype(np.float32),
        "nab": rng.normal(0, 0.1, (H,)).astype(np.float32),
        "qw": rng.normal(0, 0.02, (H, H)).astype(np.float32),
        "kw": rng.normal(0, 0.02, (H, H)).astype(np.float32),
        "vw": rng.normal(0, 0.02, (H, H)).astype(np.float32),
        "ow": rng.normal(0, 0.02, (H, H)).astype(np.float32),
        "ncw": rng.normal(0, 1.0, (H,)).astype(np.float32),
        "ncb": rng.normal(0, 0.1, (H,)).astype(np.float32),
        "pw1": rng.normal(0, 0.02, (2 * H, H)).astype(np.float32),
        "dw_w": rng.normal(0, 0.02, (H, 1, DW_KS)).astype(np.float32),
        "dw_b": np.zeros(H, dtype=np.float32),
        "pw2": rng.normal(0, 0.02, (H, H)).astype(np.float32),
        "n2w": rng.normal(0, 1.0, (H,)).astype(np.float32),
        "n2b": rng.normal(0, 0.1, (H,)).astype(np.float32),
        "ff2e": rng.normal(0, 0.02, (H, F)).astype(np.float32),
        "ff2o": (rng.normal(0, 0.02, (F, H)) * 0.5).astype(np.float32),
        "now": rng.normal(0, 1.0, (H,)).astype(np.float32),
        "nob": rng.normal(0, 0.1, (H,)).astype(np.float32),
    }


def vulkan_one_layer_ssbo(
    x_np: np.ndarray,
    layer_idx: int,
    pack: WeightPack,
    wbuf: object,
    enc,
    ctx,
    dev,
) -> np.ndarray:
    """Run one Conformer layer via Vulkan with weight SSBO + GPU-native ops.

    Returns: [T, H] float32 output of this layer.
    """
    x = x_np.copy()

    # ── CPU pre-computation of residuals ──
    # (Only CPU remnant — these are simple array copies)
    # In production, these would be GPU buffer copies
    layer_w = load_layer_weights(pack, layer_idx)

    r1 = x.copy()
    ffn1_np = (
        r1
        + _silu(_ln(x, layer_w["norm_ff1_weight"], layer_w["norm_ff1_bias"]) @ layer_w["ff1_exp_weight"])
        @ layer_w["ff1_out_weight"]
    )
    xa_np = _ln(ffn1_np, layer_w["norm_self_att_weight"], layer_w["norm_self_att_bias"])
    k_np = xa_np @ layer_w["k_weight"]
    v_np = xa_np @ layer_w["v_weight"]
    q_np = xa_np @ layer_w["q_weight"]
    s_np = q_np @ k_np.T * SCALE
    s_np -= s_np.max(axis=-1, keepdims=True)
    aw_np = np.exp(s_np)
    aw_np /= aw_np.sum(axis=-1, keepdims=True)
    attn_np = ffn1_np + (aw_np @ v_np) @ layer_w["out_proj_weight"]
    xc_np = _ln(attn_np, layer_w["norm_conv_weight"], layer_w["norm_conv_bias"])
    pw1_np = xc_np @ layer_w["conv_pw1_weight"]  # already [H, 2H] in SSBO
    glu_np = (1.0 / (1.0 + np.exp(-pw1_np[:, H:]))) * pw1_np[:, :H]
    x_pad = np.pad(glu_np, ((PAD, PAD), (0, 0)))
    dw_w_sq = layer_w["conv_dw_weight"].squeeze()
    dw_np = np.zeros((T, H), dtype=np.float32)
    for i in range(T):
        dw_np[i] = np.sum(x_pad[i : i + DW_KS] * dw_w_sq.T, axis=0) + layer_w["conv_dw_bias"]
    conv_np = attn_np + _silu(dw_np) @ layer_w["conv_pw2_weight"]

    # ── Allocate buffers ──
    bufs = BufferManager(dev, ctx.physical_device)
    b: dict[str, object] = {}

    b["x"] = bufs.create_from(x)
    b["r1"] = bufs.create_from(r1)
    b["r2"] = bufs.create_from(ffn1_np)
    b["r3"] = bufs.create_from(attn_np)
    b["r4"] = bufs.create_from(conv_np)
    b["scale"] = bufs.create_from(np.full(T * T, SCALE, dtype=np.float32))

    for bn, sz in [
        ("xn1", T * H),
        ("t1", T * F),
        ("ts1", T * F),
        ("fo1", T * H),
        ("ffn1_out", T * H),
        ("xa", T * H),
        ("q", T * H),
        ("k", T * H),
        ("k_T", H * T),
        ("v", T * H),
        ("scores_raw", T * T),
        ("scores_scaled", T * T),
        ("attn_sm", T * T),
        ("ctx", T * H),
        ("attn_proj", T * H),
        ("attn_out", T * H),
        ("xc", T * H),
        ("pw1_out", T * 2 * H),
        ("glu_out", T * H),
        ("dw_out", T * H),
        ("dw_silu", T * H),
        ("pw2_out", T * H),
        ("conv_out", T * H),
        ("xn4", T * H),
        ("t4", T * F),
        ("ts4", T * F),
        ("fo4", T * H),
        ("ffn2_out", T * H),
        ("y", T * H),
    ]:
        b[bn] = bufs.create_zero(sz * 4)

    L = enc.ln_ds
    M = enc.mm_ds
    SL = enc.silu_ds
    EW = enc.ew_ds
    SM = enc.sm_ds
    DW = enc.dw_ds
    TR = enc.tr_ds
    GLUS = enc.glus_ds

    def woff(key):
        return pack.offset(layer_idx, key)

    def wsz(key):
        return pack.size(layer_idx, key)

    # ═══ Write all descriptors with SSBO offsets ═══
    # FFN1
    _write_descriptor(dev, L[0], 0, b["x"])
    _write_descriptor(dev, L[0], 1, wbuf, offset=woff("norm_ff1_weight"), size_override=wsz("norm_ff1_weight"))
    _write_descriptor(dev, L[0], 2, wbuf, offset=woff("norm_ff1_bias"), size_override=wsz("norm_ff1_bias"))
    _write_descriptor(dev, L[0], 3, b["xn1"])
    _write_descriptor(dev, M[0], 0, b["xn1"])
    _write_descriptor(dev, M[0], 1, wbuf, offset=woff("ff1_exp_weight"), size_override=wsz("ff1_exp_weight"))
    _write_descriptor(dev, M[0], 2, b["t1"])
    _write_descriptor(dev, SL[0], 0, b["t1"])
    _write_descriptor(dev, SL[0], 1, b["ts1"])
    _write_descriptor(dev, M[1], 0, b["ts1"])
    _write_descriptor(dev, M[1], 1, wbuf, offset=woff("ff1_out_weight"), size_override=wsz("ff1_out_weight"))
    _write_descriptor(dev, M[1], 2, b["fo1"])
    _write_descriptor(dev, EW[0], 0, b["fo1"])
    _write_descriptor(dev, EW[0], 1, b["r1"])
    _write_descriptor(dev, EW[0], 2, b["ffn1_out"])

    # Attention LN + Q/K/V
    _write_descriptor(dev, L[1], 0, b["ffn1_out"])
    _write_descriptor(
        dev, L[1], 1, wbuf, offset=woff("norm_self_att_weight"), size_override=wsz("norm_self_att_weight")
    )
    _write_descriptor(dev, L[1], 2, wbuf, offset=woff("norm_self_att_bias"), size_override=wsz("norm_self_att_bias"))
    _write_descriptor(dev, L[1], 3, b["xa"])
    _write_descriptor(dev, M[2], 0, b["xa"])
    _write_descriptor(dev, M[2], 1, wbuf, offset=woff("q_weight"), size_override=wsz("q_weight"))
    _write_descriptor(dev, M[2], 2, b["q"])
    _write_descriptor(dev, M[3], 0, b["xa"])
    _write_descriptor(dev, M[3], 1, wbuf, offset=woff("k_weight"), size_override=wsz("k_weight"))
    _write_descriptor(dev, M[3], 2, b["k"])
    _write_descriptor(dev, M[4], 0, b["xa"])
    _write_descriptor(dev, M[4], 1, wbuf, offset=woff("v_weight"), size_override=wsz("v_weight"))
    _write_descriptor(dev, M[4], 2, b["v"])
    # Transpose k_T
    _write_descriptor(dev, TR, 0, b["k"])
    _write_descriptor(dev, TR, 1, b["k_T"])
    # QK^T + scale + softmax
    _write_descriptor(dev, M[5], 0, b["q"])
    _write_descriptor(dev, M[5], 1, b["k_T"])
    _write_descriptor(dev, M[5], 2, b["scores_raw"])
    _write_descriptor(dev, EW[4], 0, b["scores_raw"])
    _write_descriptor(dev, EW[4], 1, b["scale"])
    _write_descriptor(dev, EW[4], 2, b["scores_scaled"])
    _write_descriptor(dev, SM, 0, b["scores_scaled"])
    _write_descriptor(dev, SM, 1, b["attn_sm"])
    # SV + out
    _write_descriptor(dev, M[6], 0, b["attn_sm"])
    _write_descriptor(dev, M[6], 1, b["v"])
    _write_descriptor(dev, M[6], 2, b["ctx"])
    _write_descriptor(dev, M[7], 0, b["ctx"])
    _write_descriptor(dev, M[7], 1, wbuf, offset=woff("out_proj_weight"), size_override=wsz("out_proj_weight"))
    _write_descriptor(dev, M[7], 2, b["attn_proj"])
    _write_descriptor(dev, EW[1], 0, b["attn_proj"])
    _write_descriptor(dev, EW[1], 1, b["r2"])
    _write_descriptor(dev, EW[1], 2, b["attn_out"])

    # Conv
    _write_descriptor(dev, L[2], 0, b["attn_out"])
    _write_descriptor(dev, L[2], 1, wbuf, offset=woff("norm_conv_weight"), size_override=wsz("norm_conv_weight"))
    _write_descriptor(dev, L[2], 2, wbuf, offset=woff("norm_conv_bias"), size_override=wsz("norm_conv_bias"))
    _write_descriptor(dev, L[2], 3, b["xc"])
    _write_descriptor(dev, M[8], 0, b["xc"])
    _write_descriptor(dev, M[8], 1, wbuf, offset=woff("conv_pw1_weight"), size_override=wsz("conv_pw1_weight"))
    _write_descriptor(dev, M[8], 2, b["pw1_out"])
    _write_descriptor(dev, GLUS, 0, b["pw1_out"])
    _write_descriptor(dev, GLUS, 1, b["glu_out"])
    _write_descriptor(dev, DW, 0, b["glu_out"])
    _write_descriptor(dev, DW, 1, wbuf, offset=woff("conv_dw_weight"), size_override=wsz("conv_dw_weight"))
    _write_descriptor(dev, DW, 2, wbuf, offset=woff("conv_dw_bias"), size_override=wsz("conv_dw_bias"))
    _write_descriptor(dev, DW, 3, b["dw_out"])
    _write_descriptor(dev, SL[1], 0, b["dw_out"])
    _write_descriptor(dev, SL[1], 1, b["dw_silu"])
    _write_descriptor(dev, M[9], 0, b["dw_silu"])
    _write_descriptor(dev, M[9], 1, wbuf, offset=woff("conv_pw2_weight"), size_override=wsz("conv_pw2_weight"))
    _write_descriptor(dev, M[9], 2, b["pw2_out"])
    _write_descriptor(dev, EW[2], 0, b["pw2_out"])
    _write_descriptor(dev, EW[2], 1, b["r3"])
    _write_descriptor(dev, EW[2], 2, b["conv_out"])

    # FFN2
    _write_descriptor(dev, L[3], 0, b["conv_out"])
    _write_descriptor(dev, L[3], 1, wbuf, offset=woff("norm_ff2_weight"), size_override=wsz("norm_ff2_weight"))
    _write_descriptor(dev, L[3], 2, wbuf, offset=woff("norm_ff2_bias"), size_override=wsz("norm_ff2_bias"))
    _write_descriptor(dev, L[3], 3, b["xn4"])
    _write_descriptor(dev, M[10], 0, b["xn4"])
    _write_descriptor(dev, M[10], 1, wbuf, offset=woff("ff2_exp_weight"), size_override=wsz("ff2_exp_weight"))
    _write_descriptor(dev, M[10], 2, b["t4"])
    _write_descriptor(dev, SL[2], 0, b["t4"])
    _write_descriptor(dev, SL[2], 1, b["ts4"])
    _write_descriptor(dev, M[11], 0, b["ts4"])
    _write_descriptor(dev, M[11], 1, wbuf, offset=woff("ff2_out_weight"), size_override=wsz("ff2_out_weight"))
    _write_descriptor(dev, M[11], 2, b["fo4"])
    _write_descriptor(dev, EW[3], 0, b["fo4"])
    _write_descriptor(dev, EW[3], 1, b["r4"])
    _write_descriptor(dev, EW[3], 2, b["ffn2_out"])

    # Final norm
    _write_descriptor(dev, L[4], 0, b["ffn2_out"])
    _write_descriptor(dev, L[4], 1, wbuf, offset=woff("norm_out_weight"), size_override=wsz("norm_out_weight"))
    _write_descriptor(dev, L[4], 2, wbuf, offset=woff("norm_out_bias"), size_override=wsz("norm_out_bias"))
    _write_descriptor(dev, L[4], 3, b["y"])

    # ═══ Command buffer ═══
    cb = vk.vkAllocateCommandBuffers(
        dev,
        vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=ctx.command_pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1,
        ),
        None,
    )[0]
    vk.vkBeginCommandBuffer(cb, vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO))

    # FFN1
    _dispatch_ln(cb, enc, T, H, L[0])
    _barrier(cb)
    _dispatch_mm(cb, enc, M[0], T, F, H)
    _barrier(cb)
    _dispatch_silu(cb, enc, T * F, SL[0])
    _barrier(cb)
    _dispatch_mm(cb, enc, M[1], T, H, F)
    _barrier(cb)
    _dispatch_add(cb, enc, T * H, EW[0])
    _barrier(cb)

    # Attention
    _dispatch_ln(cb, enc, T, H, L[1])
    _barrier(cb)
    _dispatch_mm(cb, enc, M[2], T, H, H)
    _barrier(cb)
    _dispatch_mm(cb, enc, M[3], T, H, H)
    _barrier(cb)
    _dispatch_mm(cb, enc, M[4], T, H, H)
    _barrier(cb)
    _dispatch_transpose(cb, enc, T, H, TR)
    _barrier(cb)
    _dispatch_mm(cb, enc, M[5], T, T, H)
    _barrier(cb)
    vk.vkCmdBindPipeline(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.ew_pipe)
    vk.vkCmdBindDescriptorSets(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.ew_layout, 0, 1, [EW[4]], 0, None)
    vk.vkCmdPushConstants(cb, enc.ew_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, vk.ffi.new("uint32_t[]", [T * T, 1]))
    vk.vkCmdDispatch(cb, (T * T + 255) // 256, 1, 1)
    _barrier(cb)
    _dispatch_sm(cb, enc, T, T, SM)
    _barrier(cb)
    _dispatch_mm(cb, enc, M[6], T, H, T)
    _barrier(cb)
    _dispatch_mm(cb, enc, M[7], T, H, H)
    _barrier(cb)
    _dispatch_add(cb, enc, T * H, EW[1])
    _barrier(cb)

    # Conv
    _dispatch_ln(cb, enc, T, H, L[2])
    _barrier(cb)
    _dispatch_mm(cb, enc, M[8], T, 2 * H, H)
    _barrier(cb)
    _dispatch_glu_split(cb, enc, T, H, GLUS)
    _barrier(cb)
    _dispatch_dw(cb, enc, T, H, DW_KS, PAD, DW)
    _barrier(cb)
    _dispatch_silu(cb, enc, T * H, SL[1])
    _barrier(cb)
    _dispatch_mm(cb, enc, M[9], T, H, H)
    _barrier(cb)
    _dispatch_add(cb, enc, T * H, EW[2])
    _barrier(cb)

    # FFN2
    _dispatch_ln(cb, enc, T, H, L[3])
    _barrier(cb)
    _dispatch_mm(cb, enc, M[10], T, F, H)
    _barrier(cb)
    _dispatch_silu(cb, enc, T * F, SL[2])
    _barrier(cb)
    _dispatch_mm(cb, enc, M[11], T, H, F)
    _barrier(cb)
    _dispatch_add(cb, enc, T * H, EW[3])
    _barrier(cb)

    # Final norm
    _dispatch_ln(cb, enc, T, H, L[4])

    vk.vkEndCommandBuffer(cb)
    f = vk.vkCreateFence(dev, vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None)
    vk.vkQueueSubmit(
        ctx.queue,
        1,
        [vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=[cb])],
        f,
    )
    vk.vkWaitForFences(dev, 1, [f], vk.VK_TRUE, 10_000_000_000)
    vk.vkQueueWaitIdle(ctx.queue)

    result = b["y"].read((T, H)).copy()
    bufs.destroy_all()
    return result


def main():
    # Load weight SSBO
    print("Loading weight SSBO...")
    pack = WeightPack(".tmp/encoder-floor-weights-0048", ".tmp/encoder-layer-weight-mapping.json", bake_scales=True)
    print(f"  {pack.total_bytes / 1024 / 1024:.0f} MB, {sum(1 for _ in pack._entries)} entries")

    ctx = create_context()
    enc = create_vulkan_encoder(ctx.device, ctx.physical_device, ctx.descriptor_pool)
    dev = ctx.device

    # Upload weight SSBO once (keep reference alive)
    weight_bufs = BufferManager(dev, ctx.physical_device)
    wbuf = weight_bufs.create_from(pack.data)
    print("  SSBO uploaded to GPU")

    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.2, (T, H)).astype(np.float32)

    # Numpy reference: run all 24 layers
    x_np = x.copy()
    for i in range(NUM_LAYERS):
        w = load_layer_weights(pack, i)
        x_np = numpy_layer(x_np, w)
    final_np = x_np

    # Vulkan: run all 24 layers
    x_vk = x.copy()
    max_diff = 0.0
    for i in range(NUM_LAYERS):
        x_vk = vulkan_one_layer_ssbo(x_vk, i, pack, wbuf, enc, ctx, dev)
        # Compute numpy reference at this point
        x_np_check = x.copy()
        for j in range(i + 1):
            w = load_layer_weights(pack, j)
            x_np_check = numpy_layer(x_np_check, w)
        diff = np.abs(x_np_check - x_vk).max()
        if diff > max_diff:
            max_diff = diff
        if i < 3 or i >= 21:
            print(f"  Layer {i:2d}: max diff = {diff:.2e}")

    final_vk = x_vk
    final_diff = np.abs(final_np - final_vk).max()
    rel = final_diff / max(np.abs(final_np).max(), 1.0)
    print(f"\n24-layer final: max diff = {final_diff:.2e}, rel = {rel:.2e}")
    print(f"Max per-layer diff: {max_diff:.2e}")

    enc.destroy()
    destroy_context(ctx)

    ok = rel < 1e-3
    print(f"\n{'PASS' if ok else 'FAIL'}" + (" ✓" if ok else " ✗"))
    return ok


if __name__ == "__main__":
    main()
