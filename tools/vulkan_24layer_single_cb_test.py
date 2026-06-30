#!/usr/bin/env python3
"""24-layer Conformer encoder in ONE Vulkan command buffer.

All descriptor sets pre-written, all intermediates pre-allocated,
single submit/wait. Only CPU remnant: residual pre-fills.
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
PAD = DW_KS // 2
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
    r1 = x.copy()
    x = r1 + _silu(_ln(x, w["norm_ff1_weight"], w["norm_ff1_bias"]) @ w["ff1_exp_weight"]) @ w["ff1_out_weight"]
    r2 = x.copy()
    xa = _ln(x, w["norm_self_att_weight"], w["norm_self_att_bias"])
    q = xa @ w["q_weight"]
    k = xa @ w["k_weight"]
    v = xa @ w["v_weight"]
    s = q @ k.T * SCALE
    s -= s.max(-1, keepdims=True)
    aw = np.exp(s)
    aw /= aw.sum(-1, keepdims=True)
    x = r2 + (aw @ v) @ w["out_proj_weight"]
    r3 = x.copy()
    xc = _ln(x, w["norm_conv_weight"], w["norm_conv_bias"])
    pw1_out = xc @ np.squeeze(w["conv_pw1_weight"])  # already [H,2H]
    gate, act = pw1_out[:, H:], pw1_out[:, :H]
    glu = (1.0 / (1.0 + np.exp(-gate))) * act
    x_pad = np.pad(glu, ((PAD, PAD), (0, 0)))
    dw_w_sq = np.squeeze(w["conv_dw_weight"])
    dw_out = np.zeros((T, H), dtype=np.float32)
    for i in range(T):
        dw_out[i] = np.sum(x_pad[i : i + DW_KS] * dw_w_sq.T, axis=0) + np.squeeze(w["conv_dw_bias"])
    x = r3 + _silu(dw_out) @ np.squeeze(w["conv_pw2_weight"])
    r4 = x.copy()
    x = r4 + _silu(_ln(x, w["norm_ff2_weight"], w["norm_ff2_bias"]) @ w["ff2_exp_weight"]) @ w["ff2_out_weight"]
    return _ln(x, w["norm_out_weight"], w["norm_out_bias"])


def load_layer_weights(pack, layer_idx):
    w = {}
    for key in pack._mapping[str(layer_idx)]:
        if not isinstance(pack._mapping[str(layer_idx)][key], str):
            continue
        try:
            off = pack.offset(layer_idx, key)
            sz = pack.size(layer_idx, key)
            shape = pack.shape(layer_idx, key)
            arr = pack.data[off // 4 : (off + sz) // 4].copy()
            if key in ("conv_pw1_weight", "conv_pw2_weight") and len(shape) == 2:
                shape = (shape[1], shape[0])
            arr = arr.reshape(shape)
            w[key] = arr
        except KeyError:
            pass
    return w


def main():
    # Load weights
    print("Loading weight SSBO...")
    pack = WeightPack(".tmp/encoder-floor-weights-0048", ".tmp/encoder-layer-weight-mapping.json", bake_scales=True)
    print(f"  {pack.total_bytes / 1024 / 1024:.0f} MB, {sum(1 for _ in pack._entries)} entries")

    ctx = create_context()
    enc = create_vulkan_encoder(ctx.device, ctx.physical_device, ctx.descriptor_pool)
    dev = ctx.device

    weight_bufs = BufferManager(dev, ctx.physical_device)
    wbuf = weight_bufs.create_from(pack.data)
    print("  SSBO uploaded")

    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.2, (T, H)).astype(np.float32)

    # Numpy reference
    x_np = x.copy()
    for i in range(NUM_LAYERS):
        w = load_layer_weights(pack, i)
        x_np = numpy_layer(x_np, w)
    print(f"Numpy final: mean={x_np.mean():.4f}")

    # ── Vulkan: allocate ALL buffers and write ALL descriptors ──
    bufs = BufferManager(dev, ctx.physical_device)
    all_b: list[dict] = []

    # No CPU pre-computation of residuals — use GPU buffer aliasing:
    # r1 = x (layer input), r2 = ffn1_out, r3 = attn_out, r4 = conv_out

    for i in range(NUM_LAYERS):
        layer_b = {}
        # Layer input: either source x or previous layer's y
        # x buffer stored separately for layer 0; layers 1+ point to previous y
        layer_b["x"] = bufs.create_from(x) if i == 0 else None  # patched below
        layer_b["scale"] = bufs.create_from(np.full(T * T, SCALE, dtype=np.float32))

        for bn, sz in [
            ("xn1", T * H),
            ("t1", T * F),
            ("ts1", T * F),
            ("fo1", T * H),
            ("ffn1", T * H),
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
            ("attn", T * H),
            ("xc", T * H),
            ("pw1_out", T * 2 * H),
            ("glu_out", T * H),
            ("dw_out", T * H),
            ("dw_silu", T * H),
            ("pw2_out", T * H),
            ("conv", T * H),
            ("xn4", T * H),
            ("t4", T * F),
            ("ts4", T * F),
            ("fo4", T * H),
            ("ffn2", T * H),
            ("y", T * H),
        ]:
            layer_b[bn] = bufs.create_zero(sz * 4)
        all_b.append(layer_b)

    # Chain layers: layer i's input = layer i-1's output
    for i in range(1, NUM_LAYERS):
        all_b[i]["x"] = all_b[i - 1]["y"]

    # Write ALL descriptors
    for i in range(NUM_LAYERS):
        b = all_b[i]
        L0 = enc.ln_ds[i * 5 + 0]
        L1 = enc.ln_ds[i * 5 + 1]
        L2 = enc.ln_ds[i * 5 + 2]
        L3 = enc.ln_ds[i * 5 + 3]
        L4 = enc.ln_ds[i * 5 + 4]
        M = enc.mm_ds  # 12 per layer
        mo = i * 12
        SL = enc.silu_ds
        so = i * 3
        EW = enc.ew_ds
        eo = i * 6
        SM = enc.sm_ds[i]
        DW_set = enc.dw_ds[i]
        TR_set = enc.tr_ds[i]
        GLUS = enc.glus_ds[i]

        def woff(key):
            return pack.offset(i, key)

        def wsz(key):
            return pack.size(i, key)

        # FFN1
        _write_descriptor(dev, L0, 0, b["x"])
        _write_descriptor(dev, L0, 1, wbuf, offset=woff("norm_ff1_weight"), size_override=wsz("norm_ff1_weight"))
        _write_descriptor(dev, L0, 2, wbuf, offset=woff("norm_ff1_bias"), size_override=wsz("norm_ff1_bias"))
        _write_descriptor(dev, L0, 3, b["xn1"])
        _write_descriptor(dev, M[mo + 0], 0, b["xn1"])
        _write_descriptor(dev, M[mo + 0], 1, wbuf, offset=woff("ff1_exp_weight"), size_override=wsz("ff1_exp_weight"))
        _write_descriptor(dev, M[mo + 0], 2, b["t1"])
        _write_descriptor(dev, SL[so + 0], 0, b["t1"])
        _write_descriptor(dev, SL[so + 0], 1, b["ts1"])
        _write_descriptor(dev, M[mo + 1], 0, b["ts1"])
        _write_descriptor(dev, M[mo + 1], 1, wbuf, offset=woff("ff1_out_weight"), size_override=wsz("ff1_out_weight"))
        _write_descriptor(dev, M[mo + 1], 2, b["fo1"])
        _write_descriptor(dev, EW[eo + 0], 0, b["fo1"])
        _write_descriptor(dev, EW[eo + 0], 1, b["x"])
        _write_descriptor(dev, EW[eo + 0], 2, b["ffn1"])

        # Attention
        _write_descriptor(dev, L1, 0, b["ffn1"])
        _write_descriptor(
            dev, L1, 1, wbuf, offset=woff("norm_self_att_weight"), size_override=wsz("norm_self_att_weight")
        )
        _write_descriptor(dev, L1, 2, wbuf, offset=woff("norm_self_att_bias"), size_override=wsz("norm_self_att_bias"))
        _write_descriptor(dev, L1, 3, b["xa"])
        _write_descriptor(dev, M[mo + 2], 0, b["xa"])
        _write_descriptor(dev, M[mo + 2], 1, wbuf, offset=woff("q_weight"), size_override=wsz("q_weight"))
        _write_descriptor(dev, M[mo + 2], 2, b["q"])
        _write_descriptor(dev, M[mo + 3], 0, b["xa"])
        _write_descriptor(dev, M[mo + 3], 1, wbuf, offset=woff("k_weight"), size_override=wsz("k_weight"))
        _write_descriptor(dev, M[mo + 3], 2, b["k"])
        _write_descriptor(dev, M[mo + 4], 0, b["xa"])
        _write_descriptor(dev, M[mo + 4], 1, wbuf, offset=woff("v_weight"), size_override=wsz("v_weight"))
        _write_descriptor(dev, M[mo + 4], 2, b["v"])
        _write_descriptor(dev, TR_set, 0, b["k"])
        _write_descriptor(dev, TR_set, 1, b["k_T"])
        _write_descriptor(dev, M[mo + 5], 0, b["q"])
        _write_descriptor(dev, M[mo + 5], 1, b["k_T"])
        _write_descriptor(dev, M[mo + 5], 2, b["scores_raw"])
        _write_descriptor(dev, EW[eo + 4], 0, b["scores_raw"])
        _write_descriptor(dev, EW[eo + 4], 1, b["scale"])
        _write_descriptor(dev, EW[eo + 4], 2, b["scores_scaled"])
        _write_descriptor(dev, SM, 0, b["scores_scaled"])
        _write_descriptor(dev, SM, 1, b["attn_sm"])
        _write_descriptor(dev, M[mo + 6], 0, b["attn_sm"])
        _write_descriptor(dev, M[mo + 6], 1, b["v"])
        _write_descriptor(dev, M[mo + 6], 2, b["ctx"])
        _write_descriptor(dev, M[mo + 7], 0, b["ctx"])
        _write_descriptor(dev, M[mo + 7], 1, wbuf, offset=woff("out_proj_weight"), size_override=wsz("out_proj_weight"))
        _write_descriptor(dev, M[mo + 7], 2, b["attn_proj"])
        _write_descriptor(dev, EW[eo + 1], 0, b["attn_proj"])
        _write_descriptor(dev, EW[eo + 1], 1, b["ffn1"])
        _write_descriptor(dev, EW[eo + 1], 2, b["attn"])

        # Conv
        _write_descriptor(dev, L2, 0, b["attn"])
        _write_descriptor(dev, L2, 1, wbuf, offset=woff("norm_conv_weight"), size_override=wsz("norm_conv_weight"))
        _write_descriptor(dev, L2, 2, wbuf, offset=woff("norm_conv_bias"), size_override=wsz("norm_conv_bias"))
        _write_descriptor(dev, L2, 3, b["xc"])
        _write_descriptor(dev, M[mo + 8], 0, b["xc"])
        _write_descriptor(dev, M[mo + 8], 1, wbuf, offset=woff("conv_pw1_weight"), size_override=wsz("conv_pw1_weight"))
        _write_descriptor(dev, M[mo + 8], 2, b["pw1_out"])
        _write_descriptor(dev, GLUS, 0, b["pw1_out"])
        _write_descriptor(dev, GLUS, 1, b["glu_out"])
        _write_descriptor(dev, DW_set, 0, b["glu_out"])
        _write_descriptor(dev, DW_set, 1, wbuf, offset=woff("conv_dw_weight"), size_override=wsz("conv_dw_weight"))
        _write_descriptor(dev, DW_set, 2, wbuf, offset=woff("conv_dw_bias"), size_override=wsz("conv_dw_bias"))
        _write_descriptor(dev, DW_set, 3, b["dw_out"])
        _write_descriptor(dev, SL[so + 1], 0, b["dw_out"])
        _write_descriptor(dev, SL[so + 1], 1, b["dw_silu"])
        _write_descriptor(dev, M[mo + 9], 0, b["dw_silu"])
        _write_descriptor(dev, M[mo + 9], 1, wbuf, offset=woff("conv_pw2_weight"), size_override=wsz("conv_pw2_weight"))
        _write_descriptor(dev, M[mo + 9], 2, b["pw2_out"])
        _write_descriptor(dev, EW[eo + 2], 0, b["pw2_out"])
        _write_descriptor(dev, EW[eo + 2], 1, b["attn"])
        _write_descriptor(dev, EW[eo + 2], 2, b["conv"])

        # FFN2
        _write_descriptor(dev, L3, 0, b["conv"])
        _write_descriptor(dev, L3, 1, wbuf, offset=woff("norm_ff2_weight"), size_override=wsz("norm_ff2_weight"))
        _write_descriptor(dev, L3, 2, wbuf, offset=woff("norm_ff2_bias"), size_override=wsz("norm_ff2_bias"))
        _write_descriptor(dev, L3, 3, b["xn4"])
        _write_descriptor(dev, M[mo + 10], 0, b["xn4"])
        _write_descriptor(dev, M[mo + 10], 1, wbuf, offset=woff("ff2_exp_weight"), size_override=wsz("ff2_exp_weight"))
        _write_descriptor(dev, M[mo + 10], 2, b["t4"])
        _write_descriptor(dev, SL[so + 2], 0, b["t4"])
        _write_descriptor(dev, SL[so + 2], 1, b["ts4"])
        _write_descriptor(dev, M[mo + 11], 0, b["ts4"])
        _write_descriptor(dev, M[mo + 11], 1, wbuf, offset=woff("ff2_out_weight"), size_override=wsz("ff2_out_weight"))
        _write_descriptor(dev, M[mo + 11], 2, b["fo4"])
        _write_descriptor(dev, EW[eo + 3], 0, b["fo4"])
        _write_descriptor(dev, EW[eo + 3], 1, b["conv"])
        _write_descriptor(dev, EW[eo + 3], 2, b["ffn2"])

        # Final norm
        _write_descriptor(dev, L4, 0, b["ffn2"])
        _write_descriptor(dev, L4, 1, wbuf, offset=woff("norm_out_weight"), size_override=wsz("norm_out_weight"))
        _write_descriptor(dev, L4, 2, wbuf, offset=woff("norm_out_bias"), size_override=wsz("norm_out_bias"))
        _write_descriptor(dev, L4, 3, b["y"])

    # ── Single command buffer ──
    print("Recording single command buffer for 24 layers...")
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

    for i in range(NUM_LAYERS):
        b = all_b[i]
        L0 = enc.ln_ds[i * 5 + 0]
        L1 = enc.ln_ds[i * 5 + 1]
        L2 = enc.ln_ds[i * 5 + 2]
        L3 = enc.ln_ds[i * 5 + 3]
        L4 = enc.ln_ds[i * 5 + 4]
        mo = i * 12
        so = i * 3
        eo = i * 6
        Mx = enc.mm_ds

        # FFN1
        _dispatch_ln(cb, enc, T, H, L0)
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 0], T, F, H)
        _barrier(cb)
        _dispatch_silu(cb, enc, T * F, enc.silu_ds[so + 0])
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 1], T, H, F)
        _barrier(cb)
        _dispatch_add(cb, enc, T * H, enc.ew_ds[eo + 0])
        _barrier(cb)

        # Attention
        _dispatch_ln(cb, enc, T, H, L1)
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 2], T, H, H)
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 3], T, H, H)
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 4], T, H, H)
        _barrier(cb)
        _dispatch_transpose(cb, enc, T, H, enc.tr_ds[i])
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 5], T, T, H)
        _barrier(cb)
        vk.vkCmdBindPipeline(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.ew_pipe)
        vk.vkCmdBindDescriptorSets(
            cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.ew_layout, 0, 1, [enc.ew_ds[eo + 4]], 0, None
        )
        vk.vkCmdPushConstants(
            cb, enc.ew_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, vk.ffi.new("uint32_t[]", [T * T, 1])
        )
        vk.vkCmdDispatch(cb, (T * T + 255) // 256, 1, 1)
        _barrier(cb)
        _dispatch_sm(cb, enc, T, T, enc.sm_ds[i])
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 6], T, H, T)
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 7], T, H, H)
        _barrier(cb)
        _dispatch_add(cb, enc, T * H, enc.ew_ds[eo + 1])
        _barrier(cb)

        # Conv
        _dispatch_ln(cb, enc, T, H, L2)
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 8], T, 2 * H, H)
        _barrier(cb)
        _dispatch_glu_split(cb, enc, T, H, enc.glus_ds[i])
        _barrier(cb)
        _dispatch_dw(cb, enc, T, H, DW_KS, PAD, enc.dw_ds[i])
        _barrier(cb)
        _dispatch_silu(cb, enc, T * H, enc.silu_ds[so + 1])
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 9], T, H, H)
        _barrier(cb)
        _dispatch_add(cb, enc, T * H, enc.ew_ds[eo + 2])
        _barrier(cb)

        # FFN2
        _dispatch_ln(cb, enc, T, H, L3)
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 10], T, F, H)
        _barrier(cb)
        _dispatch_silu(cb, enc, T * F, enc.silu_ds[so + 2])
        _barrier(cb)
        _dispatch_mm(cb, enc, Mx[mo + 11], T, H, F)
        _barrier(cb)
        _dispatch_add(cb, enc, T * H, enc.ew_ds[eo + 3])
        _barrier(cb)

        # Final norm
        _dispatch_ln(cb, enc, T, H, L4)
        if i < NUM_LAYERS - 1:
            _barrier(cb)

    vk.vkEndCommandBuffer(cb)
    print(f"  {NUM_LAYERS * 28} dispatches recorded")

    # ── Single submit ──
    import time

    print("Submitting...")
    t0 = time.perf_counter()
    f = vk.vkCreateFence(dev, vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None)
    vk.vkQueueSubmit(
        ctx.queue,
        1,
        [vk.VkSubmitInfo(sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1, pCommandBuffers=[cb])],
        f,
    )
    vk.vkWaitForFences(dev, 1, [f], vk.VK_TRUE, 60_000_000_000)
    vk.vkQueueWaitIdle(ctx.queue)
    t1 = time.perf_counter()
    gpu_time_ms = (t1 - t0) * 1000

    # Read final output
    y_vk = all_b[NUM_LAYERS - 1]["y"].read((T, H))
    diff = np.abs(x_np - y_vk).max()
    rel = diff / max(np.abs(x_np).max(), 1.0)
    print(f"Final diff: {diff:.2e}, rel: {rel:.2e}")
    print(f"Wall time (submit→complete): {gpu_time_ms:.1f} ms")
    print(f"{'PASS' if rel < 1e-3 else 'FAIL'}" + (" ✓" if rel < 1e-3 else " ✗"))

    bufs.destroy_all()
    enc.destroy()
    destroy_context(ctx)

    return rel < 1e-3


if __name__ == "__main__":
    main()
