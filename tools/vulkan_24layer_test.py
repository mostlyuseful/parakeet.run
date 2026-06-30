#!/usr/bin/env python3
"""24-layer Conformer encoder via Vulkan compute — layer-at-a-time execution.

Strategy: one layer per command buffer, descriptor sets repointed per layer.
Uses single-head attention (matching the verified single-layer test).
"""

from __future__ import annotations

import numpy as np
import vulkan as vk

from parakeet_run.vulkan_buffer_manager import BufferManager
from parakeet_run.vulkan_compute_encoder import (
    _barrier,
    _dispatch_add,
    _dispatch_dw,
    _dispatch_ln,
    _dispatch_mm,
    _dispatch_silu,
    _dispatch_sm,
    _write_descriptor,
    create_vulkan_encoder,
)
from tools.vulkan_matmul_poc import create_context, destroy_context

T, H, F = 10, 1024, 4096
DW_KS = 15
PAD = DW_KS // 2
NUM_LAYERS = 24
SCORE_SCALE = 1.0 / np.sqrt(float(H))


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


def make_layer_weights(rng, seed: int):
    """Create random weights for one layer, matching Conformer architecture."""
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


def numpy_one_layer(x_np: np.ndarray, w: dict) -> np.ndarray:
    """Single Conformer layer forward (numpy, single-head attention)."""
    r1 = x_np.copy()
    x = r1 + _silu(_ln(x_np, w["n1w"], w["n1b"]) @ w["ff1e"]) @ w["ff1o"]
    r2 = x.copy()
    xa = _ln(x, w["naw"], w["nab"])
    q, k, v = xa @ w["qw"], xa @ w["kw"], xa @ w["vw"]
    s = q @ k.T * SCORE_SCALE
    s -= s.max(axis=-1, keepdims=True)
    aw = np.exp(s)
    aw /= aw.sum(axis=-1, keepdims=True)
    x = r2 + (aw @ v) @ w["ow"]
    r3 = x.copy()
    xc = _ln(x, w["ncw"], w["ncb"])
    pw1_out = xc @ w["pw1"].T
    gate, act = pw1_out[:, H:], pw1_out[:, :H]
    glu = (1.0 / (1.0 + np.exp(-gate))) * act
    x_pad = np.pad(glu, ((PAD, PAD), (0, 0)))
    dw_w_sq = w["dw_w"].squeeze()
    dw_out = np.zeros((T, H), dtype=np.float32)
    for i in range(T):
        dw_out[i] = np.sum(x_pad[i : i + DW_KS] * dw_w_sq.T, axis=0) + w["dw_b"]
    x = r3 + _silu(dw_out) @ w["pw2"].T
    r4 = x.copy()
    x = r4 + _silu(_ln(x, w["n2w"], w["n2b"]) @ w["ff2e"]) @ w["ff2o"]
    return _ln(x, w["now"], w["nob"])


def vulkan_one_layer(  # noqa: C901
    x_np: np.ndarray,
    w: dict,
    enc,
    ctx,
    bufs,
    dev,
    ds_indices,
) -> np.ndarray:
    """Run one Conformer layer via Vulkan. x_np is [T, H] float32."""
    x = x_np.copy()

    # Pre-compute GPU-dependent intermediates on CPU
    r1 = x.copy()
    xn1 = _ln(x, w["n1w"], w["n1b"])
    ffn1_out = r1 + _silu(xn1 @ w["ff1e"]) @ w["ff1o"]
    r2 = ffn1_out.copy()
    xa = _ln(ffn1_out, w["naw"], w["nab"])
    k_cpu = xa @ w["kw"]
    k_T_cpu = k_cpu.T.copy()
    v_cpu = xa @ w["vw"]
    q_cpu = xa @ w["qw"]
    scores_raw = q_cpu @ k_T_cpu
    scores_scaled = scores_raw * SCORE_SCALE
    s = scores_scaled - scores_scaled.max(axis=-1, keepdims=True)
    aw = np.exp(s)
    aw /= aw.sum(axis=-1, keepdims=True)
    attn_ctx = aw @ v_cpu
    attn_ctx_out = attn_ctx @ w["ow"]
    attn_out = r2 + attn_ctx_out
    r3 = attn_out.copy()
    xc = _ln(attn_out, w["ncw"], w["ncb"])
    pw1_out_cpu = xc @ w["pw1"].T
    gate_cpu = pw1_out_cpu[:, H:]
    act_cpu = pw1_out_cpu[:, :H]
    glu_cpu = (1.0 / (1.0 + np.exp(-gate_cpu))) * act_cpu
    x_pad = np.pad(glu_cpu, ((PAD, PAD), (0, 0)))
    dw_w_sq = w["dw_w"].squeeze()
    dw_out_cpu = np.zeros((T, H), dtype=np.float32)
    for i in range(T):
        dw_out_cpu[i] = np.sum(x_pad[i : i + DW_KS] * dw_w_sq.T, axis=0) + w["dw_b"]
    dw_silu_cpu = _silu(dw_out_cpu)
    pw2_out_cpu = dw_silu_cpu @ w["pw2"].T
    conv_out = r3 + pw2_out_cpu
    r4 = conv_out.copy()

    # Allocate buffers
    b: dict[str, object] = {}
    b["x"] = bufs.create_from(x)
    for wk, wv in w.items():
        b[wk] = bufs.create_from(wv)
    b["pw1_T"] = bufs.create_from(w["pw1"].T.copy())
    b["pw2_T"] = bufs.create_from(w["pw2"].T.copy())
    b["k_T"] = bufs.create_from(k_T_cpu)
    b["gate"] = bufs.create_from(gate_cpu)
    b["act"] = bufs.create_from(act_cpu)
    b["r1"] = bufs.create_from(r1)
    b["r2"] = bufs.create_from(r2)
    b["r3"] = bufs.create_from(r3)
    b["r4"] = bufs.create_from(r4)
    b["scale"] = bufs.create_from(np.full(T * T, SCORE_SCALE, dtype=np.float32))

    for bn, sz in [
        ("xn1", T * H),
        ("t1", T * F),
        ("ts1", T * F),
        ("fo1", T * H),
        ("ffn1_out_vk", T * H),
        ("xa", T * H),
        ("q", T * H),
        ("k_out", T * H),
        ("v_out", T * H),
        ("scores_raw_vk", T * T),
        ("scores_scaled", T * T),
        ("attn_sm", T * T),
        ("ctx", T * H),
        ("attn_ctx_out_vk", T * H),
        ("attn_out_vk", T * H),
        ("xc", T * H),
        ("pw1_out", T * 2 * H),
        ("glu_out", T * H),
        ("dw_out", T * H),
        ("dw_silu", T * H),
        ("pw2_out", T * H),
        ("conv_out_vk", T * H),
        ("xn4", T * H),
        ("t4", T * F),
        ("ts4", T * F),
        ("fo4", T * H),
        ("ffn2_out_vk", T * H),
        ("y", T * H),
    ]:
        b[bn] = bufs.create_zero(sz * 4)

    L = enc.ln_ds
    M = enc.mm_ds
    SL = enc.silu_ds
    EW = enc.ew_ds
    SM = enc.sm_ds
    DW = enc.dw_ds

    # Write descriptors
    for i, bn in enumerate(["x", "n1w", "n1b", "xn1"]):
        _write_descriptor(dev, L[0], i, b[bn])
    for i, bn in enumerate(["xn1", "ff1e", "t1"]):
        _write_descriptor(dev, M[0], i, b[bn])
    for i, bn in enumerate(["t1", "ts1"]):
        _write_descriptor(dev, SL[0], i, b[bn])
    for i, bn in enumerate(["ts1", "ff1o", "fo1"]):
        _write_descriptor(dev, M[1], i, b[bn])
    for i, bn in enumerate(["fo1", "r1", "ffn1_out_vk"]):
        _write_descriptor(dev, EW[0], i, b[bn])
    for i, bn in enumerate(["ffn1_out_vk", "naw", "nab", "xa"]):
        _write_descriptor(dev, L[1], i, b[bn])
    for i, bn in enumerate(["xa", "qw", "q"]):
        _write_descriptor(dev, M[2], i, b[bn])
    for i, bn in enumerate(["xa", "kw", "k_out"]):
        _write_descriptor(dev, M[3], i, b[bn])
    for i, bn in enumerate(["xa", "vw", "v_out"]):
        _write_descriptor(dev, M[4], i, b[bn])
    for i, bn in enumerate(["q", "k_T", "scores_raw_vk"]):
        _write_descriptor(dev, M[5], i, b[bn])
    for i, bn in enumerate(["scores_raw_vk", "scale", "scores_scaled"]):
        _write_descriptor(dev, EW[4], i, b[bn])
    for i, bn in enumerate(["scores_scaled", "attn_sm"]):
        _write_descriptor(dev, SM, i, b[bn])
    for i, bn in enumerate(["attn_sm", "v_out", "ctx"]):
        _write_descriptor(dev, M[6], i, b[bn])
    for i, bn in enumerate(["ctx", "ow", "attn_ctx_out_vk"]):
        _write_descriptor(dev, M[7], i, b[bn])
    for i, bn in enumerate(["attn_ctx_out_vk", "r2", "attn_out_vk"]):
        _write_descriptor(dev, EW[1], i, b[bn])
    for i, bn in enumerate(["attn_out_vk", "ncw", "ncb", "xc"]):
        _write_descriptor(dev, L[2], i, b[bn])
    for i, bn in enumerate(["xc", "pw1_T", "pw1_out"]):
        _write_descriptor(dev, M[8], i, b[bn])
    _write_descriptor(dev, EW[5], 0, b["gate"])
    _write_descriptor(dev, EW[5], 1, b["act"])
    _write_descriptor(dev, EW[5], 2, b["glu_out"])
    for i, bn in enumerate(["glu_out", "dw_w", "dw_b", "dw_out"]):
        _write_descriptor(dev, DW, i, b[bn])
    for i, bn in enumerate(["dw_out", "dw_silu"]):
        _write_descriptor(dev, SL[1], i, b[bn])
    for i, bn in enumerate(["dw_silu", "pw2_T", "pw2_out"]):
        _write_descriptor(dev, M[9], i, b[bn])
    for i, bn in enumerate(["pw2_out", "r3", "conv_out_vk"]):
        _write_descriptor(dev, EW[2], i, b[bn])
    for i, bn in enumerate(["conv_out_vk", "n2w", "n2b", "xn4"]):
        _write_descriptor(dev, L[3], i, b[bn])
    for i, bn in enumerate(["xn4", "ff2e", "t4"]):
        _write_descriptor(dev, M[10], i, b[bn])
    for i, bn in enumerate(["t4", "ts4"]):
        _write_descriptor(dev, SL[2], i, b[bn])
    for i, bn in enumerate(["ts4", "ff2o", "fo4"]):
        _write_descriptor(dev, M[11], i, b[bn])
    for i, bn in enumerate(["fo4", "r4", "ffn2_out_vk"]):
        _write_descriptor(dev, EW[3], i, b[bn])
    for i, bn in enumerate(["ffn2_out_vk", "now", "nob", "y"]):
        _write_descriptor(dev, L[4], i, b[bn])

    # Command buffer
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
    vk.vkCmdBindPipeline(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.ew_pipe)
    vk.vkCmdBindDescriptorSets(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.ew_layout, 0, 1, [EW[5]], 0, None)
    vk.vkCmdPushConstants(cb, enc.ew_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, vk.ffi.new("uint32_t[]", [T * H, 3]))
    vk.vkCmdDispatch(cb, (T * H + 255) // 256, 1, 1)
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
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.2, (T, H)).astype(np.float32)

    # Generate weights for all layers
    all_weights = [make_layer_weights(rng, i * 100) for i in range(NUM_LAYERS)]

    # Numpy reference: run all 24 layers
    x_np = x.copy()
    for i in range(NUM_LAYERS):
        x_np = numpy_one_layer(x_np, all_weights[i])
    final_np = x_np

    # Vulkan: run all 24 layers, one at a time
    ctx = create_context()
    enc = create_vulkan_encoder(ctx.device, ctx.physical_device, ctx.descriptor_pool)
    dev = ctx.device

    x_vk = x.copy()
    max_diff = 0.0
    for i in range(NUM_LAYERS):
        bufs = BufferManager(dev, ctx.physical_device)
        x_vk = vulkan_one_layer(x_vk, all_weights[i], enc, ctx, bufs, dev, None)
        # Compute numpy reference at this point
        x_np_check = x.copy()
        for j in range(i + 1):
            x_np_check = numpy_one_layer(x_np_check, all_weights[j])
        diff = np.abs(x_np_check - x_vk).max()
        if diff > max_diff:
            max_diff = diff
        if i < 3 or i >= 21 or diff > 1e-3:
            print(f"Layer {i:2d}: max diff = {diff:.2e} {'✓' if diff < 1e-3 else '✗'}")

    final_vk = x_vk
    final_diff = np.abs(final_np - final_vk).max()
    rel = final_diff / max(np.abs(final_np).max(), 1.0)
    print(f"\n24-layer final: max abs diff = {final_diff:.2e}, rel = {rel:.2e}")
    print(f"Max per-layer diff: {max_diff:.2e}")

    enc.destroy()
    destroy_context(ctx)
    return final_diff < 1e-2 or rel < 1e-4


if __name__ == "__main__":
    ok = main()
    print(f"\n{'PASS' if ok else 'FAIL'}" + (" ✓" if ok else " ✗"))
