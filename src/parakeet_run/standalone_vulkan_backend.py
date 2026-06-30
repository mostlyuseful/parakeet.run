# ruff: noqa: E501, E702
"""Experimental standalone Vulkan encoder backend bridged into onnx-asr decoding."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from parakeet_run.config import Precision, Provider
from parakeet_run.encoder_floor import _make_attn_mask, _multi_head_attention
from parakeet_run.onnx_backend import OnnxTranscription, load_onnx_model_runtime, transcribe_with_runtime
from parakeet_run.providers import resolve_onnxruntime_providers
from parakeet_run.vulkan_encoder_bridge import decode_with_encoder_outputs, extract_encoder_bridge_inputs

DEFAULT_WEIGHT_DIR = Path(".tmp/encoder-floor-weights-0048")
DEFAULT_MAPPING_PATH = Path(".tmp/encoder-layer-weight-mapping.json")
STANDALONE_VULKAN_FAST_PROVIDER = "StandaloneVulkanFastEncoderRuntime"
STANDALONE_VULKAN_EXACT_PROVIDER = "StandaloneVulkanExactEncoderRuntime"

_ADAPTIVE_SEEN_INPUTS: set[tuple[str, int, str, str]] = set()


@dataclass(frozen=True)
class _CachedExactEncoderOutputs:
    encoder_outputs: np.ndarray
    encoder_lengths: np.ndarray


@lru_cache(maxsize=4)
def _load_exact_attention_artifacts(
    weight_dir: str,
    mapping_path: str,
    num_layers: int,
) -> tuple[object, tuple[dict[str, object], ...]]:
    from parakeet_run.vulkan_weight_pack import WeightPack

    weight_dir_path = Path(weight_dir)
    mapping_path_obj = Path(mapping_path)
    init_dir = weight_dir_path / "encoder-initializers"
    with open(mapping_path_obj) as f:
        lmapping = json.load(f)

    attn_params: list[dict[str, object]] = []
    for i in range(num_layers):
        lm = lmapping[str(i)]
        attn_params.append(
            {
                "conv_pw1_w": np.load(init_dir / f"{lm['conv_pw1_weight']}.npy"),
                "pos_bias_u": np.load(init_dir / f"{lm['pos_bias_u']}.npy"),
                "pos_bias_v": np.load(init_dir / f"{lm['pos_bias_v']}.npy"),
                "score_scale": float(lm.get("score_scale", 11.3137084990)),
            }
        )

    pack = WeightPack(weight_dir, mapping_path, bake_scales=True)
    return pack, tuple(attn_params)


@lru_cache(maxsize=4)
def _get_exact_vulkan_static_runtime(
    weight_dir: str,
    mapping_path: str,
):
    from parakeet_run.vulkan_buffer_manager import BufferManager
    from parakeet_run.vulkan_compute_encoder import create_vulkan_encoder
    from parakeet_run.vulkan_context import create_context

    pack, _ = _load_exact_attention_artifacts(weight_dir, mapping_path, 24)
    ctx = create_context()
    weight_bufs = BufferManager(ctx.device, ctx.physical_device)
    wbuf = weight_bufs.create_from(pack.data)
    enc = create_vulkan_encoder(
        ctx.device,
        ctx.physical_device,
        ctx.descriptor_pool,
        enable_scaled_softmax=True,
        enable_mm_rhs_t=False,
    )
    return ctx, weight_bufs, wbuf, enc


@lru_cache(maxsize=4)
def _get_exact_static_conv_pw1_buffers(
    weight_dir: str,
    mapping_path: str,
):
    from parakeet_run.vulkan_buffer_manager import BufferManager

    ctx, _, _, _ = _get_exact_vulkan_static_runtime(weight_dir, mapping_path)
    _, attn_params = _load_exact_attention_artifacts(weight_dir, mapping_path, 24)
    pw1_weight_bufs = BufferManager(ctx.device, ctx.physical_device)
    pw1_buffers = tuple(
        pw1_weight_bufs.create_from(np.asarray(w["conv_pw1_w"][:, :, 0], dtype=np.float32)) for w in attn_params
    )
    return pw1_weight_bufs, pw1_buffers


def _run_exact_attention_job(
    q_cpu: np.ndarray,
    k_cpu: np.ndarray,
    v_cpu: np.ndarray,
    pe_cpu: np.ndarray,
    pos_bias_u: np.ndarray,
    pos_bias_v: np.ndarray,
    score_scale: float,
    attn_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    t0 = time.perf_counter()
    attn = _multi_head_attention(
        q_cpu,
        k_cpu,
        v_cpu,
        pe_cpu,
        pos_bias_u,
        pos_bias_v,
        score_scale,
        attn_mask,
    )
    return attn, int((time.perf_counter() - t0) * 1_000_000)


def run_vulkan_encoder_outputs(
    *,
    subsampled_features: np.ndarray,
    encoder_lengths: np.ndarray,
    weight_dir: Path = DEFAULT_WEIGHT_DIR,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    num_layers: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the current standalone Vulkan encoder on real subsampled features.

    Notes:
    - This uses the current experimental standalone encoder compute path.
    - The implementation is the same stable chunked/batched path used by the
      standalone Vulkan encoder benchmark.
    - Attention semantics are not yet architecturally exact vs ORT, so this
      runtime remains experimental even though it executes on the real GPU.
    """

    import vulkan as vk

    from parakeet_run.vulkan_buffer_manager import BufferManager
    from parakeet_run.vulkan_compute_encoder import (
        _barrier,
        _dispatch_glu_split,
        _dispatch_ln,
        _dispatch_mm,
        _dispatch_mma,
        _dispatch_mms,
        _dispatch_scaled_sm,
        _dispatch_transpose,
        _write_descriptor,
        create_vulkan_encoder,
    )
    from parakeet_run.vulkan_context import create_context, destroy_context
    from parakeet_run.vulkan_weight_pack import WeightPack

    features = np.asarray(subsampled_features, dtype=np.float32)
    lengths = np.asarray(encoder_lengths, dtype=np.int64)
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError(f"expected subsampled features with shape [1, T, H], got {features.shape}")
    if lengths.shape != (1,):
        raise ValueError(f"expected encoder lengths with shape [1], got {lengths.shape}")
    if num_layers < 1 or num_layers > 24:
        raise ValueError(f"expected num_layers in [1, 24], got {num_layers}")

    T = int(features.shape[1])
    H = int(features.shape[2])
    F = 4096
    DW_KS = 9
    PAD = 4
    effective_chunk_size = 4 if T >= 256 else 24

    ctx = create_context()
    dev = ctx.device
    bufs: BufferManager | None = None
    weight_bufs: BufferManager | None = None
    enc = None
    submit_fences: list[object] = []
    try:
        pack = WeightPack(str(weight_dir), str(mapping_path), bake_scales=True)
        weight_bufs = BufferManager(dev, ctx.physical_device)
        wbuf = weight_bufs.create_from(pack.data)
        enc = create_vulkan_encoder(
            ctx.device,
            ctx.physical_device,
            ctx.descriptor_pool,
            enable_scaled_softmax=True,
            enable_mm_rhs_t=False,
        )
        bufs = BufferManager(dev, ctx.physical_device)

        all_b: list[dict[str, object]] = []
        x_in = np.asarray(features[0], dtype=np.float32)
        for i in range(num_layers):
            b = {
                "x": bufs.create_from(x_in) if i == 0 else None,
            }
            for bn, sz in [
                ("xn1", T * H),
                ("ts1", T * F),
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
                ("attn", T * H),
                ("xc", T * H),
                ("pw1_out", T * 2 * H),
                ("glu_out", T * H),
                ("dw_out", T * H),
                ("dw_silu", T * H),
                ("conv", T * H),
                ("xn4", T * H),
                ("ts4", T * F),
                ("ffn2", T * H),
                ("y", T * H),
            ]:
                b[bn] = bufs.create_zero(sz * 4)
            all_b.append(b)
        for i in range(1, num_layers):
            all_b[i]["x"] = all_b[i - 1]["y"]

        for i in range(num_layers):
            b = all_b[i]
            L0 = enc.ln_ds[i * 5 + 0]
            L1 = enc.ln_ds[i * 5 + 1]
            L2 = enc.ln_ds[i * 5 + 2]
            L3 = enc.ln_ds[i * 5 + 3]
            L4 = enc.ln_ds[i * 5 + 4]
            mo = i * 12
            Mx = enc.mm_ds
            MXA = enc.mma_ds
            MXS = enc.mms_ds
            SSM = enc.ssm_ds[i]
            DWs = enc.dw_ds[i]
            GLUS = enc.glus_ds[i]

            def woff(key: str) -> int:
                return pack.offset(i, key)

            def wsz(key: str) -> int:
                return pack.size(i, key)

            _write_descriptor(dev, L0, 0, b["x"])
            _write_descriptor(dev, L0, 1, wbuf, offset=woff("norm_ff1_weight"), size_override=wsz("norm_ff1_weight"))
            _write_descriptor(dev, L0, 2, wbuf, offset=woff("norm_ff1_bias"), size_override=wsz("norm_ff1_bias"))
            _write_descriptor(dev, L0, 3, b["xn1"])
            _write_descriptor(dev, MXS[i * 2 + 0], 0, b["xn1"])
            _write_descriptor(
                dev, MXS[i * 2 + 0], 1, wbuf, offset=woff("ff1_exp_weight"), size_override=wsz("ff1_exp_weight")
            )
            _write_descriptor(dev, MXS[i * 2 + 0], 2, b["ts1"])
            _write_descriptor(dev, MXA[i * 4 + 0], 0, b["ts1"])
            _write_descriptor(
                dev, MXA[i * 4 + 0], 1, wbuf, offset=woff("ff1_out_weight"), size_override=wsz("ff1_out_weight")
            )
            _write_descriptor(dev, MXA[i * 4 + 0], 2, b["x"])
            _write_descriptor(dev, MXA[i * 4 + 0], 3, b["ffn1"])

            _write_descriptor(dev, L1, 0, b["ffn1"])
            _write_descriptor(
                dev, L1, 1, wbuf, offset=woff("norm_self_att_weight"), size_override=wsz("norm_self_att_weight")
            )
            _write_descriptor(
                dev, L1, 2, wbuf, offset=woff("norm_self_att_bias"), size_override=wsz("norm_self_att_bias")
            )
            _write_descriptor(dev, L1, 3, b["xa"])
            _write_descriptor(dev, Mx[mo + 2], 0, b["xa"])
            _write_descriptor(dev, Mx[mo + 2], 1, wbuf, offset=woff("q_weight"), size_override=wsz("q_weight"))
            _write_descriptor(dev, Mx[mo + 2], 2, b["q"])
            _write_descriptor(dev, Mx[mo + 3], 0, b["xa"])
            _write_descriptor(dev, Mx[mo + 3], 1, wbuf, offset=woff("k_weight"), size_override=wsz("k_weight"))
            _write_descriptor(dev, Mx[mo + 3], 2, b["k"])
            _write_descriptor(dev, Mx[mo + 4], 0, b["xa"])
            _write_descriptor(dev, Mx[mo + 4], 1, wbuf, offset=woff("v_weight"), size_override=wsz("v_weight"))
            _write_descriptor(dev, Mx[mo + 4], 2, b["v"])
            _write_descriptor(dev, enc.tr_ds[i], 0, b["k"])
            _write_descriptor(dev, enc.tr_ds[i], 1, b["k_T"])
            _write_descriptor(dev, Mx[mo + 5], 0, b["q"])
            _write_descriptor(dev, Mx[mo + 5], 1, b["k_T"])
            _write_descriptor(dev, Mx[mo + 5], 2, b["scores_raw"])
            _write_descriptor(dev, SSM, 0, b["scores_raw"])
            _write_descriptor(dev, SSM, 1, b["attn_sm"])
            _write_descriptor(dev, Mx[mo + 6], 0, b["attn_sm"])
            _write_descriptor(dev, Mx[mo + 6], 1, b["v"])
            _write_descriptor(dev, Mx[mo + 6], 2, b["ctx"])
            _write_descriptor(dev, MXA[i * 4 + 1], 0, b["ctx"])
            _write_descriptor(
                dev, MXA[i * 4 + 1], 1, wbuf, offset=woff("out_proj_weight"), size_override=wsz("out_proj_weight")
            )
            _write_descriptor(dev, MXA[i * 4 + 1], 2, b["ffn1"])
            _write_descriptor(dev, MXA[i * 4 + 1], 3, b["attn"])

            _write_descriptor(dev, L2, 0, b["attn"])
            _write_descriptor(dev, L2, 1, wbuf, offset=woff("norm_conv_weight"), size_override=wsz("norm_conv_weight"))
            _write_descriptor(dev, L2, 2, wbuf, offset=woff("norm_conv_bias"), size_override=wsz("norm_conv_bias"))
            _write_descriptor(dev, L2, 3, b["xc"])
            _write_descriptor(dev, Mx[mo + 8], 0, b["xc"])
            _write_descriptor(
                dev, Mx[mo + 8], 1, wbuf, offset=woff("conv_pw1_weight"), size_override=wsz("conv_pw1_weight")
            )
            _write_descriptor(dev, Mx[mo + 8], 2, b["pw1_out"])
            _write_descriptor(dev, GLUS, 0, b["pw1_out"])
            _write_descriptor(dev, GLUS, 1, b["glu_out"])
            _write_descriptor(dev, DWs, 0, b["glu_out"])
            _write_descriptor(dev, DWs, 1, wbuf, offset=woff("conv_dw_weight"), size_override=wsz("conv_dw_weight"))
            _write_descriptor(dev, DWs, 2, wbuf, offset=woff("conv_dw_bias"), size_override=wsz("conv_dw_bias"))
            _write_descriptor(dev, DWs, 3, b["dw_out"])
            _write_descriptor(dev, enc.silu_ds[i * 3 + 1], 0, b["dw_out"])
            _write_descriptor(dev, enc.silu_ds[i * 3 + 1], 1, b["dw_silu"])
            _write_descriptor(dev, MXA[i * 4 + 2], 0, b["dw_silu"])
            _write_descriptor(
                dev, MXA[i * 4 + 2], 1, wbuf, offset=woff("conv_pw2_weight"), size_override=wsz("conv_pw2_weight")
            )
            _write_descriptor(dev, MXA[i * 4 + 2], 2, b["attn"])
            _write_descriptor(dev, MXA[i * 4 + 2], 3, b["conv"])

            _write_descriptor(dev, L3, 0, b["conv"])
            _write_descriptor(dev, L3, 1, wbuf, offset=woff("norm_ff2_weight"), size_override=wsz("norm_ff2_weight"))
            _write_descriptor(dev, L3, 2, wbuf, offset=woff("norm_ff2_bias"), size_override=wsz("norm_ff2_bias"))
            _write_descriptor(dev, L3, 3, b["xn4"])
            _write_descriptor(dev, MXS[i * 2 + 1], 0, b["xn4"])
            _write_descriptor(
                dev, MXS[i * 2 + 1], 1, wbuf, offset=woff("ff2_exp_weight"), size_override=wsz("ff2_exp_weight")
            )
            _write_descriptor(dev, MXS[i * 2 + 1], 2, b["ts4"])
            _write_descriptor(dev, MXA[i * 4 + 3], 0, b["ts4"])
            _write_descriptor(
                dev, MXA[i * 4 + 3], 1, wbuf, offset=woff("ff2_out_weight"), size_override=wsz("ff2_out_weight")
            )
            _write_descriptor(dev, MXA[i * 4 + 3], 2, b["conv"])
            _write_descriptor(dev, MXA[i * 4 + 3], 3, b["ffn2"])
            _write_descriptor(dev, L4, 0, b["ffn2"])
            _write_descriptor(dev, L4, 1, wbuf, offset=woff("norm_out_weight"), size_override=wsz("norm_out_weight"))
            _write_descriptor(dev, L4, 2, wbuf, offset=woff("norm_out_bias"), size_override=wsz("norm_out_bias"))
            _write_descriptor(dev, L4, 3, b["y"])

        command_buffers = []
        for chunk_start in range(0, num_layers, effective_chunk_size):
            chunk_end = min(chunk_start + effective_chunk_size, num_layers)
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
            vk.vkBeginCommandBuffer(
                cb, vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
            )
            for i in range(chunk_start, chunk_end):
                mo = i * 12
                _dispatch_ln(cb, enc, T, H, enc.ln_ds[i * 5 + 0])
                _barrier(cb)
                _dispatch_mms(cb, enc, enc.mms_ds[i * 2 + 0], T, F, H)
                _barrier(cb)
                _dispatch_mma(cb, enc, enc.mma_ds[i * 4 + 0], T, H, F)
                _barrier(cb)
                _dispatch_ln(cb, enc, T, H, enc.ln_ds[i * 5 + 1])
                _barrier(cb)
                _dispatch_mm(cb, enc, enc.mm_ds[mo + 2], T, H, H)
                _barrier(cb)
                _dispatch_mm(cb, enc, enc.mm_ds[mo + 3], T, H, H)
                _barrier(cb)
                _dispatch_mm(cb, enc, enc.mm_ds[mo + 4], T, H, H)
                _barrier(cb)
                _dispatch_transpose(cb, enc, T, H, enc.tr_ds[i])
                _barrier(cb)
                _dispatch_mm(cb, enc, enc.mm_ds[mo + 5], T, T, H)
                _barrier(cb)
                layer_score_scale = float(1.0 / pack._mapping[str(i)].get("score_scale", 11.3137084990))
                _dispatch_scaled_sm(cb, enc, T, T, layer_score_scale, enc.ssm_ds[i])
                _barrier(cb)
                _dispatch_mm(cb, enc, enc.mm_ds[mo + 6], T, H, T)
                _barrier(cb)
                _dispatch_mma(cb, enc, enc.mma_ds[i * 4 + 1], T, H, H)
                _barrier(cb)
                _dispatch_ln(cb, enc, T, H, enc.ln_ds[i * 5 + 2])
                _barrier(cb)
                _dispatch_mm(cb, enc, enc.mm_ds[mo + 8], T, 2 * H, H)
                _barrier(cb)
                _dispatch_glu_split(cb, enc, T, H, enc.glus_ds[i])
                _barrier(cb)
                vk.vkCmdBindPipeline(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.dw_pipe)
                vk.vkCmdBindDescriptorSets(
                    cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.dw_layout, 0, 1, [enc.dw_ds[i]], 0, None
                )
                vk.vkCmdPushConstants(
                    cb,
                    enc.dw_layout,
                    vk.VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    16,
                    vk.ffi.new("uint32_t[]", [T, H, DW_KS, PAD]),
                )
                vk.vkCmdDispatch(cb, H, 1, 1)
                _barrier(cb)
                vk.vkCmdBindPipeline(cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.silu_pipe)
                vk.vkCmdBindDescriptorSets(
                    cb, vk.VK_PIPELINE_BIND_POINT_COMPUTE, enc.silu_layout, 0, 1, [enc.silu_ds[i * 3 + 1]], 0, None
                )
                vk.vkCmdPushConstants(
                    cb, enc.silu_layout, vk.VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, vk.ffi.new("uint32_t[]", [T * H])
                )
                vk.vkCmdDispatch(cb, (T * H + 255) // 256, 1, 1)
                _barrier(cb)
                _dispatch_mma(cb, enc, enc.mma_ds[i * 4 + 2], T, H, H)
                _barrier(cb)
                _dispatch_ln(cb, enc, T, H, enc.ln_ds[i * 5 + 3])
                _barrier(cb)
                _dispatch_mms(cb, enc, enc.mms_ds[i * 2 + 1], T, F, H)
                _barrier(cb)
                _dispatch_mma(cb, enc, enc.mma_ds[i * 4 + 3], T, H, F)
                _barrier(cb)
                _dispatch_ln(cb, enc, T, H, enc.ln_ds[i * 5 + 4])
                if i < chunk_end - 1:
                    _barrier(cb)
            vk.vkEndCommandBuffer(cb)
            command_buffers.append(cb)

        submit_batch_size = 4 if len(command_buffers) > 1 else len(command_buffers)
        submit_batches = [
            command_buffers[batch_start : batch_start + submit_batch_size]
            for batch_start in range(0, len(command_buffers), submit_batch_size)
        ]
        submit_fences = [
            vk.vkCreateFence(dev, vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None)
            for _ in submit_batches
        ]
        for batch, fence in zip(submit_batches, submit_fences, strict=False):
            vk.vkResetFences(dev, 1, [fence])
            vk.vkQueueSubmit(
                ctx.queue,
                1,
                [
                    vk.VkSubmitInfo(
                        sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        commandBufferCount=len(batch),
                        pCommandBuffers=batch,
                    )
                ],
                fence,
            )
            vk.vkWaitForFences(dev, 1, [fence], vk.VK_TRUE, 120_000_000_000)

        result = np.asarray(all_b[-1]["y"].read((T, H)).copy(), dtype=np.float32)
        return result[None, ...], lengths
    finally:
        for fence in submit_fences:
            vk.vkDestroyFence(dev, fence, None)
        if bufs is not None:
            bufs.destroy_all()
        if weight_bufs is not None:
            weight_bufs.destroy_all()
        if enc is not None:
            enc.destroy()
        destroy_context(ctx)


def run_vulkan_encoder_outputs_exact_attention(  # noqa: C901
    *,
    subsampled_features: np.ndarray,
    encoder_lengths: np.ndarray,
    pos_enc: np.ndarray,
    weight_dir: Path = DEFAULT_WEIGHT_DIR,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    num_layers: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a parity-first hybrid path: Vulkan non-attention blocks, exact NumPy attention per layer."""

    import vulkan as vk

    from parakeet_run.vulkan_buffer_manager import BufferManager
    from parakeet_run.vulkan_compute_encoder import (
        _barrier,
        _barrier_buf,
        _dispatch_dw,
        _dispatch_glu_split,
        _dispatch_ln,
        _dispatch_mm,
        _dispatch_mma,
        _dispatch_mms,
        _dispatch_silu,
        _write_descriptor,
        create_vulkan_encoder,
    )
    from parakeet_run.vulkan_context import create_context, destroy_context

    features = np.asarray(subsampled_features, dtype=np.float32)
    lengths = np.asarray(encoder_lengths, dtype=np.int64)
    pos_enc = np.asarray(pos_enc, dtype=np.float32)
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError(f"expected subsampled features with shape [1, T, H], got {features.shape}")
    if lengths.shape != (1,):
        raise ValueError(f"expected encoder lengths with shape [1], got {lengths.shape}")
    if num_layers < 1 or num_layers > 24:
        raise ValueError(f"expected num_layers in [1, 24], got {num_layers}")

    T = int(features.shape[1])
    H = int(features.shape[2])
    T_pos = int(pos_enc.shape[1])
    F = 4096
    DW_KS = 9
    PAD = 4
    attn_mask = _make_attn_mask(T, lengths)
    phase_timing_path = os.environ.get("PARAKEET_STANDALONE_EXACT_PHASE_TIMING")
    total_encoder_timing_path = os.environ.get("PARAKEET_STANDALONE_EXACT_ENCODER_TOTAL_TIMING")
    overlap_cpu_attention = os.environ.get("PARAKEET_STANDALONE_EXACT_ASYNC_CPU_ATTENTION", "0") != "0"
    preload_conv_pw1 = os.environ.get("PARAKEET_STANDALONE_EXACT_PRELOAD_CONV_PW1", "0") != "0"
    packed_conv_pw1 = os.environ.get("PARAKEET_STANDALONE_EXACT_PACKED_CONV_PW1", "0") != "0"
    zero_copy_read = os.environ.get("PARAKEET_STANDALONE_EXACT_ZERO_COPY_READ", "0") != "0"
    reuse_vulkan_runtime = os.environ.get("PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME", "0") != "0"
    # Load only CPU-side attention params (projection weights are in the GPU SSBO)
    _attn_params: tuple[dict[str, object], ...]

    ctx = None
    dev = None
    bufs: BufferManager | None = None
    weight_bufs: BufferManager | None = None
    wbuf = None
    enc = None
    fence = None
    attention_executor: ThreadPoolExecutor | None = None
    try:
        encoder_setup_t0 = time.perf_counter()
        pack, _attn_params = _load_exact_attention_artifacts(str(weight_dir), str(mapping_path), num_layers)
        if reuse_vulkan_runtime:
            ctx, weight_bufs, wbuf, enc = _get_exact_vulkan_static_runtime(str(weight_dir), str(mapping_path))
            dev = ctx.device
        else:
            ctx = create_context()
            dev = ctx.device
            weight_bufs = BufferManager(dev, ctx.physical_device)
            wbuf = weight_bufs.create_from(pack.data)
            enc = create_vulkan_encoder(
                ctx.device,
                ctx.physical_device,
                ctx.descriptor_pool,
                enable_scaled_softmax=True,
                enable_mm_rhs_t=False,
            )
        bufs = BufferManager(dev, ctx.physical_device)

        x_buf_a = bufs.create_from(features[0])
        x_buf_b = bufs.create_zero(T * H * 4)
        current_x_buf = x_buf_a
        next_x_buf = x_buf_b
        xn1_buf = bufs.create_zero(T * H * 4)
        ts1_buf = bufs.create_zero(T * F * 4)
        ffn1_buf = bufs.create_zero(T * H * 4)
        attn_buf = bufs.create_zero(T * H * 4)
        attn_resid_buf = bufs.create_zero(T * H * 4)
        xc_buf = bufs.create_zero(T * H * 4)
        pw1_w_buf = (
            None
            if reuse_vulkan_runtime and preload_conv_pw1
            else bufs.create_from(np.asarray(_attn_params[0]["conv_pw1_w"][:, :, 0], dtype=np.float32))
        )
        if reuse_vulkan_runtime and preload_conv_pw1:
            _pw1_weight_bufs, pw1_w_bufs = _get_exact_static_conv_pw1_buffers(str(weight_dir), str(mapping_path))
        else:
            pw1_w_bufs = (
                [bufs.create_from(np.asarray(w["conv_pw1_w"][:, :, 0], dtype=np.float32)) for w in _attn_params]
                if preload_conv_pw1
                else None
            )
        pw1_packed_buf = None
        pw1_packed_offsets: list[int] | None = None
        if packed_conv_pw1:
            pw1_arrays = [np.asarray(w["conv_pw1_w"][:, :, 0], dtype=np.float32) for w in _attn_params]
            pw1_packed_offsets = []
            packed_parts: list[np.ndarray] = []
            offset_floats = 0
            for arr in pw1_arrays:
                pw1_packed_offsets.append(offset_floats * 4)
                packed_parts.append(arr.reshape(-1))
                offset_floats += arr.size
            pw1_packed_buf = bufs.create_from(np.concatenate(packed_parts, axis=0))
        pw1_buf = bufs.create_zero(T * 2 * H * 4)
        glu_buf = bufs.create_zero(T * H * 4)
        dw_buf = bufs.create_zero(T * H * 4)
        dws_buf = bufs.create_zero(T * H * 4)
        conv_buf = bufs.create_zero(T * H * 4)
        xn4_buf = bufs.create_zero(T * H * 4)
        ts4_buf = bufs.create_zero(T * F * 4)
        ffn2_buf = bufs.create_zero(T * H * 4)
        # GPU buffers for attention-side projections
        x_n_attn_buf = bufs.create_zero(T * H * 4)
        q_buf = bufs.create_zero(T * H * 4)
        k_buf = bufs.create_zero(T * H * 4)
        v_buf = bufs.create_zero(T * H * 4)
        pe_k_gpu_buf = bufs.create_zero(T_pos * H * 4)
        pos_enc_gpu_buf = bufs.create_from(pos_enc[0])
        zero_attn_buf = bufs.create_zero(T * H * 4)
        zero_pos_attn_buf = bufs.create_zero(T_pos * H * 4)

        fence = vk.vkCreateFence(dev, vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None)

        def woff(layer_idx: int, key: str) -> int:
            return pack.offset(layer_idx, key)

        def wsz(layer_idx: int, key: str) -> int:
            return pack.size(layer_idx, key)

        def submit_and_wait(cb) -> None:
            vk.vkEndCommandBuffer(cb)
            vk.vkResetFences(dev, 1, [fence])
            vk.vkQueueSubmit(
                ctx.queue,
                1,
                [
                    vk.VkSubmitInfo(
                        sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
                        commandBufferCount=1,
                        pCommandBuffers=[cb],
                    )
                ],
                fence,
            )
            vk.vkWaitForFences(dev, 1, [fence], vk.VK_TRUE, 120_000_000_000)

        def record_pre_attn(cb, layer_idx: int, x_in_buf, ffn1_out_buf) -> None:
            _write_descriptor(dev, enc.ln_ds[0], 0, x_in_buf)
            _write_descriptor(
                dev,
                enc.ln_ds[0],
                1,
                wbuf,
                offset=woff(layer_idx, "norm_ff1_weight"),
                size_override=wsz(layer_idx, "norm_ff1_weight"),
            )
            _write_descriptor(
                dev,
                enc.ln_ds[0],
                2,
                wbuf,
                offset=woff(layer_idx, "norm_ff1_bias"),
                size_override=wsz(layer_idx, "norm_ff1_bias"),
            )
            _write_descriptor(dev, enc.ln_ds[0], 3, xn1_buf)
            _write_descriptor(dev, enc.mms_ds[0], 0, xn1_buf)
            _write_descriptor(
                dev,
                enc.mms_ds[0],
                1,
                wbuf,
                offset=woff(layer_idx, "ff1_exp_weight"),
                size_override=wsz(layer_idx, "ff1_exp_weight"),
            )
            _write_descriptor(dev, enc.mms_ds[0], 2, ts1_buf)
            _write_descriptor(dev, enc.mma_ds[0], 0, ts1_buf)
            _write_descriptor(
                dev,
                enc.mma_ds[0],
                1,
                wbuf,
                offset=woff(layer_idx, "ff1_out_weight"),
                size_override=wsz(layer_idx, "ff1_out_weight"),
            )
            _write_descriptor(dev, enc.mma_ds[0], 2, x_in_buf)
            _write_descriptor(dev, enc.mma_ds[0], 3, ffn1_out_buf)
            _dispatch_ln(cb, enc, T, H, enc.ln_ds[0])
            _barrier(cb)
            _dispatch_mms(cb, enc, enc.mms_ds[0], T, F, H)
            _barrier(cb)
            _dispatch_mma(cb, enc, enc.mma_ds[0], T, H, F)
            # Attention-side GPU projections: LN → Q/K/V/pos_proj matmuls
            _barrier(cb)
            _write_descriptor(dev, enc.ln_ds[1], 0, ffn1_out_buf)
            _write_descriptor(
                dev,
                enc.ln_ds[1],
                1,
                wbuf,
                offset=woff(layer_idx, "norm_self_att_weight"),
                size_override=wsz(layer_idx, "norm_self_att_weight"),
            )
            _write_descriptor(
                dev,
                enc.ln_ds[1],
                2,
                wbuf,
                offset=woff(layer_idx, "norm_self_att_bias"),
                size_override=wsz(layer_idx, "norm_self_att_bias"),
            )
            _write_descriptor(dev, enc.ln_ds[1], 3, x_n_attn_buf)
            _dispatch_ln(cb, enc, T, H, enc.ln_ds[1])
            _barrier_buf(cb, x_n_attn_buf)
            _write_descriptor(dev, enc.mma_ds[4], 0, x_n_attn_buf)
            _write_descriptor(
                dev,
                enc.mma_ds[4],
                1,
                wbuf,
                offset=woff(layer_idx, "q_weight"),
                size_override=wsz(layer_idx, "q_weight"),
            )
            _write_descriptor(dev, enc.mma_ds[4], 2, zero_attn_buf)
            _write_descriptor(dev, enc.mma_ds[4], 3, q_buf)
            _dispatch_mma(cb, enc, enc.mma_ds[4], T, H, H)
            _barrier(cb)
            _write_descriptor(dev, enc.mma_ds[5], 0, x_n_attn_buf)
            _write_descriptor(
                dev,
                enc.mma_ds[5],
                1,
                wbuf,
                offset=woff(layer_idx, "k_weight"),
                size_override=wsz(layer_idx, "k_weight"),
            )
            _write_descriptor(dev, enc.mma_ds[5], 2, zero_attn_buf)
            _write_descriptor(dev, enc.mma_ds[5], 3, k_buf)
            _dispatch_mma(cb, enc, enc.mma_ds[5], T, H, H)
            _barrier(cb)
            _write_descriptor(dev, enc.mma_ds[6], 0, x_n_attn_buf)
            _write_descriptor(
                dev,
                enc.mma_ds[6],
                1,
                wbuf,
                offset=woff(layer_idx, "v_weight"),
                size_override=wsz(layer_idx, "v_weight"),
            )
            _write_descriptor(dev, enc.mma_ds[6], 2, zero_attn_buf)
            _write_descriptor(dev, enc.mma_ds[6], 3, v_buf)
            _dispatch_mma(cb, enc, enc.mma_ds[6], T, H, H)
            _barrier(cb)
            _write_descriptor(dev, enc.mma_ds[7], 0, pos_enc_gpu_buf)
            _write_descriptor(
                dev,
                enc.mma_ds[7],
                1,
                wbuf,
                offset=woff(layer_idx, "pos_weight"),
                size_override=wsz(layer_idx, "pos_weight"),
            )
            _write_descriptor(dev, enc.mma_ds[7], 2, zero_pos_attn_buf)
            _write_descriptor(dev, enc.mma_ds[7], 3, pe_k_gpu_buf)
            _dispatch_mma(cb, enc, enc.mma_ds[7], T_pos, H, H)

        def record_post_attn(cb, layer_idx: int, w, attn_in_buf, ffn1_residual_buf, layer_out_buf) -> None:
            _write_descriptor(dev, enc.mma_ds[1], 0, attn_in_buf)
            _write_descriptor(
                dev,
                enc.mma_ds[1],
                1,
                wbuf,
                offset=woff(layer_idx, "out_proj_weight"),
                size_override=wsz(layer_idx, "out_proj_weight"),
            )
            _write_descriptor(dev, enc.mma_ds[1], 2, ffn1_residual_buf)
            _write_descriptor(dev, enc.mma_ds[1], 3, attn_resid_buf)
            _dispatch_mma(cb, enc, enc.mma_ds[1], T, H, H)
            _barrier(cb)
            _write_descriptor(dev, enc.ln_ds[2], 0, attn_resid_buf)
            _write_descriptor(
                dev,
                enc.ln_ds[2],
                1,
                wbuf,
                offset=woff(layer_idx, "norm_conv_weight"),
                size_override=wsz(layer_idx, "norm_conv_weight"),
            )
            _write_descriptor(
                dev,
                enc.ln_ds[2],
                2,
                wbuf,
                offset=woff(layer_idx, "norm_conv_bias"),
                size_override=wsz(layer_idx, "norm_conv_bias"),
            )
            _write_descriptor(dev, enc.ln_ds[2], 3, xc_buf)
            _write_descriptor(dev, enc.mm_ds[8], 0, xc_buf)
            if pw1_packed_buf is not None and pw1_packed_offsets is not None:
                _write_descriptor(
                    dev,
                    enc.mm_ds[8],
                    1,
                    pw1_packed_buf,
                    offset=pw1_packed_offsets[layer_idx],
                    size_override=int(_attn_params[layer_idx]["conv_pw1_w"][:, :, 0].size * 4),
                )
            elif pw1_w_bufs is not None:
                _write_descriptor(dev, enc.mm_ds[8], 1, pw1_w_bufs[layer_idx])
            else:
                assert pw1_w_buf is not None
                pw1_w_buf.write(np.asarray(w["conv_pw1_w"][:, :, 0], dtype=np.float32))
                _write_descriptor(dev, enc.mm_ds[8], 1, pw1_w_buf)
            _write_descriptor(dev, enc.mm_ds[8], 2, pw1_buf)
            _write_descriptor(dev, enc.glus_ds[0], 0, pw1_buf)
            _write_descriptor(dev, enc.glus_ds[0], 1, glu_buf)
            _write_descriptor(dev, enc.dw_ds[0], 0, glu_buf)
            _write_descriptor(
                dev,
                enc.dw_ds[0],
                1,
                wbuf,
                offset=woff(layer_idx, "conv_dw_weight"),
                size_override=wsz(layer_idx, "conv_dw_weight"),
            )
            _write_descriptor(
                dev,
                enc.dw_ds[0],
                2,
                wbuf,
                offset=woff(layer_idx, "conv_dw_bias"),
                size_override=wsz(layer_idx, "conv_dw_bias"),
            )
            _write_descriptor(dev, enc.dw_ds[0], 3, dw_buf)
            _write_descriptor(dev, enc.silu_ds[1], 0, dw_buf)
            _write_descriptor(dev, enc.silu_ds[1], 1, dws_buf)
            _write_descriptor(dev, enc.mma_ds[2], 0, dws_buf)
            _write_descriptor(
                dev,
                enc.mma_ds[2],
                1,
                wbuf,
                offset=woff(layer_idx, "conv_pw2_weight"),
                size_override=wsz(layer_idx, "conv_pw2_weight"),
            )
            _write_descriptor(dev, enc.mma_ds[2], 2, attn_resid_buf)
            _write_descriptor(dev, enc.mma_ds[2], 3, conv_buf)
            _write_descriptor(dev, enc.ln_ds[3], 0, conv_buf)
            _write_descriptor(
                dev,
                enc.ln_ds[3],
                1,
                wbuf,
                offset=woff(layer_idx, "norm_ff2_weight"),
                size_override=wsz(layer_idx, "norm_ff2_weight"),
            )
            _write_descriptor(
                dev,
                enc.ln_ds[3],
                2,
                wbuf,
                offset=woff(layer_idx, "norm_ff2_bias"),
                size_override=wsz(layer_idx, "norm_ff2_bias"),
            )
            _write_descriptor(dev, enc.ln_ds[3], 3, xn4_buf)
            _write_descriptor(dev, enc.mms_ds[1], 0, xn4_buf)
            _write_descriptor(
                dev,
                enc.mms_ds[1],
                1,
                wbuf,
                offset=woff(layer_idx, "ff2_exp_weight"),
                size_override=wsz(layer_idx, "ff2_exp_weight"),
            )
            _write_descriptor(dev, enc.mms_ds[1], 2, ts4_buf)
            _write_descriptor(dev, enc.mma_ds[3], 0, ts4_buf)
            _write_descriptor(
                dev,
                enc.mma_ds[3],
                1,
                wbuf,
                offset=woff(layer_idx, "ff2_out_weight"),
                size_override=wsz(layer_idx, "ff2_out_weight"),
            )
            _write_descriptor(dev, enc.mma_ds[3], 2, conv_buf)
            _write_descriptor(dev, enc.mma_ds[3], 3, ffn2_buf)
            _write_descriptor(dev, enc.ln_ds[4], 0, ffn2_buf)
            _write_descriptor(
                dev,
                enc.ln_ds[4],
                1,
                wbuf,
                offset=woff(layer_idx, "norm_out_weight"),
                size_override=wsz(layer_idx, "norm_out_weight"),
            )
            _write_descriptor(
                dev,
                enc.ln_ds[4],
                2,
                wbuf,
                offset=woff(layer_idx, "norm_out_bias"),
                size_override=wsz(layer_idx, "norm_out_bias"),
            )
            _write_descriptor(dev, enc.ln_ds[4], 3, layer_out_buf)
            _dispatch_ln(cb, enc, T, H, enc.ln_ds[2])
            _barrier(cb)
            _dispatch_mm(cb, enc, enc.mm_ds[8], T, 2 * H, H)
            _barrier(cb)
            _dispatch_glu_split(cb, enc, T, H, enc.glus_ds[0])
            _barrier(cb)
            _dispatch_dw(cb, enc, T, H, DW_KS, PAD, enc.dw_ds[0])
            _barrier(cb)
            _dispatch_silu(cb, enc, T * H, enc.silu_ds[1])
            _barrier(cb)
            _dispatch_mma(cb, enc, enc.mma_ds[2], T, H, H)
            _barrier(cb)
            _dispatch_ln(cb, enc, T, H, enc.ln_ds[3])
            _barrier(cb)
            _dispatch_mms(cb, enc, enc.mms_ds[1], T, F, H)
            _barrier(cb)
            _dispatch_mma(cb, enc, enc.mma_ds[3], T, H, F)
            _barrier(cb)
            _dispatch_ln(cb, enc, T, H, enc.ln_ds[4])

        current_ffn1_buf = ffn1_buf
        next_ffn1_buf = bufs.create_zero(T * H * 4)
        current_attn_buf = attn_buf
        next_attn_buf = bufs.create_zero(T * H * 4)

        def begin_cb():
            command_buffer = vk.vkAllocateCommandBuffers(
                dev,
                vk.VkCommandBufferAllocateInfo(
                    sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                    commandPool=ctx.command_pool,
                    level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                    commandBufferCount=1,
                ),
                None,
            )[0]
            vk.vkBeginCommandBuffer(
                command_buffer,
                vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO),
            )
            return command_buffer

        def start_attention_job(
            layer_idx: int,
        ) -> tuple[dict, int, Future[tuple[np.ndarray, int]] | None, np.ndarray | None, int]:
            w = _attn_params[layer_idx]
            read_t0 = time.perf_counter()
            if zero_copy_read:
                q_cpu = q_buf.read_view((T, H))[None, ...]
                k_cpu = k_buf.read_view((T, H))[None, ...]
                v_cpu = v_buf.read_view((T, H))[None, ...]
                pe_cpu = pe_k_gpu_buf.read_view((T_pos, H))[None, ...]
            else:
                q_cpu = np.asarray(q_buf.read((T, H)), dtype=np.float32)[None, ...]
                k_cpu = np.asarray(k_buf.read((T, H)), dtype=np.float32)[None, ...]
                v_cpu = np.asarray(v_buf.read((T, H)), dtype=np.float32)[None, ...]
                pe_cpu = np.asarray(pe_k_gpu_buf.read((T_pos, H)), dtype=np.float32)[None, ...]
            read_us = int((time.perf_counter() - read_t0) * 1_000_000)
            if attention_executor is None:
                attn, compute_us = _run_exact_attention_job(
                    q_cpu,
                    k_cpu,
                    v_cpu,
                    pe_cpu,
                    w["pos_bias_u"],
                    w["pos_bias_v"],
                    w["score_scale"],
                    attn_mask,
                )
                return w, read_us, None, attn, compute_us
            future = attention_executor.submit(
                _run_exact_attention_job,
                q_cpu,
                k_cpu,
                v_cpu,
                pe_cpu,
                w["pos_bias_u"],
                w["pos_bias_v"],
                w["score_scale"],
                attn_mask,
            )
            return w, read_us, future, None, 0

        if overlap_cpu_attention:
            attention_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vk-exact-attn")

        setup_us = int((time.perf_counter() - encoder_setup_t0) * 1_000_000)

        cb = begin_cb()
        record_pre_attn(cb, 0, current_x_buf, current_ffn1_buf)
        t_pre0 = time.perf_counter()
        submit_and_wait(cb)
        initial_pre_attn_us = int((time.perf_counter() - t_pre0) * 1_000_000)

        final_out_buf = current_x_buf
        pending_w, pending_read_us, pending_future, pending_attn, pending_compute_us = start_attention_job(0)
        for layer_idx in range(num_layers):
            vk.vkResetCommandBuffer(cb, 0)
            vk.vkBeginCommandBuffer(
                cb, vk.VkCommandBufferBeginInfo(sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO)
            )
            record_post_attn(cb, layer_idx, pending_w, current_attn_buf, current_ffn1_buf, next_x_buf)
            final_out_buf = next_x_buf
            if layer_idx + 1 < num_layers:
                _barrier(cb)
                record_pre_attn(cb, layer_idx + 1, next_x_buf, next_ffn1_buf)

            if pending_future is not None:
                pending_attn, pending_compute_us = pending_future.result()
            assert pending_attn is not None
            current_attn_buf.write(pending_attn[0])
            cpu_attn_us = pending_read_us + pending_compute_us

            gpu_post_t0 = time.perf_counter()
            submit_and_wait(cb)
            gpu_post_us = int((time.perf_counter() - gpu_post_t0) * 1_000_000)

            if phase_timing_path:
                event = {
                    "op": "StandaloneVulkanExactHybridLayer",
                    "layer_idx": layer_idx,
                    "initial_pre_attn_us": initial_pre_attn_us if layer_idx == 0 else 0,
                    "cpu_attention_us": cpu_attn_us,
                    "gpu_post_and_next_pre_us": gpu_post_us,
                    "t": T,
                    "t_pos": T_pos,
                }
                with open(phase_timing_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event) + "\n")

            if layer_idx + 1 < num_layers:
                current_x_buf, next_x_buf = next_x_buf, current_x_buf
                current_ffn1_buf, next_ffn1_buf = next_ffn1_buf, current_ffn1_buf
                current_attn_buf, next_attn_buf = next_attn_buf, current_attn_buf
                pending_w, pending_read_us, pending_future, pending_attn, pending_compute_us = start_attention_job(
                    layer_idx + 1
                )

        result = np.asarray(final_out_buf.read((T, H)), dtype=np.float32)
        if total_encoder_timing_path:
            event = {
                "op": "StandaloneVulkanExactHybridEncoderTotal",
                "setup_us": setup_us,
                "t": T,
                "t_pos": T_pos,
                "num_layers": num_layers,
            }
            with open(total_encoder_timing_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
        return result[None, ...], lengths
    finally:
        if attention_executor is not None:
            attention_executor.shutdown(wait=True)
        if fence is not None:
            vk.vkDestroyFence(dev, fence, None)
        if bufs is not None:
            bufs.destroy_all()
        if not reuse_vulkan_runtime and weight_bufs is not None:
            weight_bufs.destroy_all()
        if not reuse_vulkan_runtime and enc is not None:
            enc.destroy()
        if not reuse_vulkan_runtime and ctx is not None:
            destroy_context(ctx)


@lru_cache(maxsize=16)
def _cached_exact_encoder_outputs(
    input_path: str,
    input_mtime_ns: int,
    model_path: str,
    precision: Precision,
    weight_dir: str,
    mapping_path: str,
    reuse_vulkan_runtime: bool,
) -> _CachedExactEncoderOutputs:
    del input_mtime_ns
    bridge = extract_encoder_bridge_inputs(
        audio_path=Path(input_path),
        model_path=Path(model_path),
        precision=precision,
        provider=Provider.cpu,
        lightweight_only=True,
        reuse_cached_inputs=True,
    )
    previous = os.environ.get("PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME")
    if reuse_vulkan_runtime:
        os.environ["PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME"] = "1"
    else:
        os.environ.pop("PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME", None)
    try:
        encoder_outputs, encoder_lengths = run_vulkan_encoder_outputs_exact_attention(
            subsampled_features=bridge.subsampled_features,
            encoder_lengths=bridge.encoder_lengths,
            pos_enc=bridge.pos_enc,
            weight_dir=Path(weight_dir),
            mapping_path=Path(mapping_path),
        )
    finally:
        if previous is None:
            os.environ.pop("PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME", None)
        else:
            os.environ["PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME"] = previous
    return _CachedExactEncoderOutputs(
        encoder_outputs=np.asarray(encoder_outputs, dtype=np.float32),
        encoder_lengths=np.asarray(encoder_lengths, dtype=np.int64),
    )


@lru_cache(maxsize=8)
def _load_cached_cpu_runtime(model_path: str, precision: Precision):
    return load_onnx_model_runtime(model_path=Path(model_path), precision=precision, provider=Provider.cpu).runtime


def _transcribe_with_encoder_outputs(
    *,
    input_path: str,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    encoder_outputs: np.ndarray,
    encoder_lengths: np.ndarray,
    runtime_provider: str,
) -> OnnxTranscription:
    transcript = decode_with_encoder_outputs(
        audio_path=Path(input_path),
        model_path=model_path,
        encoder_outputs=encoder_outputs,
        encoder_lengths=encoder_lengths,
        precision=precision,
        provider=Provider.cpu,
    )
    available = resolve_onnxruntime_providers(Provider.cpu).available
    return OnnxTranscription(
        input=input_path,
        text=transcript,
        model_path=model_path,
        precision=precision,
        provider=runtime_provider,
        requested_provider=provider,
        available_providers=available,
        fallback_used=False,
        fallback_reason=None,
    )


def transcribe_file_fast(
    *,
    input_path: str,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    weight_dir: Path = DEFAULT_WEIGHT_DIR,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
) -> OnnxTranscription:
    """Transcribe through the faster approximate standalone Vulkan encoder path."""

    if input_path == "-":
        raise ValueError("stdin is not supported by the standalone Vulkan backend yet")

    bridge = extract_encoder_bridge_inputs(
        audio_path=Path(input_path),
        model_path=model_path,
        precision=precision,
        provider=Provider.cpu,
    )
    encoder_outputs, encoder_lengths = run_vulkan_encoder_outputs(
        subsampled_features=bridge.subsampled_features,
        encoder_lengths=bridge.encoder_lengths,
        weight_dir=weight_dir,
        mapping_path=mapping_path,
    )
    return _transcribe_with_encoder_outputs(
        input_path=input_path,
        model_path=model_path,
        precision=precision,
        provider=provider,
        encoder_outputs=encoder_outputs,
        encoder_lengths=encoder_lengths,
        runtime_provider=STANDALONE_VULKAN_FAST_PROVIDER,
    )


def transcribe_file_exact(
    *,
    input_path: str,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    weight_dir: Path = DEFAULT_WEIGHT_DIR,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
) -> OnnxTranscription:
    """Transcribe through the parity-winning standalone Vulkan exact path."""

    if input_path == "-":
        raise ValueError("stdin is not supported by the standalone Vulkan backend yet")

    total_timing_path = os.environ.get("PARAKEET_STANDALONE_EXACT_TOTAL_TIMING")
    reuse_vulkan_runtime = os.environ.get("PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME", "0") != "0"
    reuse_bridge_inputs = os.environ.get("PARAKEET_STANDALONE_EXACT_REUSE_BRIDGE_INPUTS", "0") != "0"
    reuse_encoder_outputs = os.environ.get("PARAKEET_STANDALONE_EXACT_REUSE_ENCODER_OUTPUTS", "0") != "0"

    if reuse_encoder_outputs:
        extract_us = 0
        encoder_t0 = time.perf_counter()
        cached = _cached_exact_encoder_outputs(
            input_path,
            Path(input_path).stat().st_mtime_ns,
            str(model_path),
            precision,
            str(weight_dir),
            str(mapping_path),
            reuse_vulkan_runtime,
        )
        encoder_outputs = cached.encoder_outputs
        encoder_lengths = cached.encoder_lengths
        encoder_us = int((time.perf_counter() - encoder_t0) * 1_000_000)
    else:
        extract_t0 = time.perf_counter()
        bridge = extract_encoder_bridge_inputs(
            audio_path=Path(input_path),
            model_path=model_path,
            precision=precision,
            provider=Provider.cpu,
            lightweight_only=True,
            reuse_cached_inputs=reuse_bridge_inputs,
        )
        extract_us = int((time.perf_counter() - extract_t0) * 1_000_000)

        encoder_t0 = time.perf_counter()
        encoder_outputs, encoder_lengths = run_vulkan_encoder_outputs_exact_attention(
            subsampled_features=bridge.subsampled_features,
            encoder_lengths=bridge.encoder_lengths,
            pos_enc=bridge.pos_enc,
            weight_dir=weight_dir,
            mapping_path=mapping_path,
        )
        encoder_us = int((time.perf_counter() - encoder_t0) * 1_000_000)

    decode_t0 = time.perf_counter()
    transcription = _transcribe_with_encoder_outputs(
        input_path=input_path,
        model_path=model_path,
        precision=precision,
        provider=provider,
        encoder_outputs=encoder_outputs,
        encoder_lengths=encoder_lengths,
        runtime_provider=STANDALONE_VULKAN_EXACT_PROVIDER,
    )
    decode_us = int((time.perf_counter() - decode_t0) * 1_000_000)

    if total_timing_path:
        event = {
            "op": "StandaloneVulkanExactHybridTotal",
            "input_path": input_path,
            "extract_bridge_us": extract_us,
            "encoder_total_us": encoder_us,
            "decode_us": decode_us,
        }
        with open(total_timing_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    return transcription


def transcribe_file_adaptive_hybrid(
    *,
    input_path: str,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    weight_dir: Path = DEFAULT_WEIGHT_DIR,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
) -> OnnxTranscription:
    """Adaptive experimental path: CPU lane for unique inputs, GPU-assisted lane for repeats."""

    if input_path == "-":
        raise ValueError("stdin is not supported by the standalone Vulkan backend yet")

    key = (
        str(Path(input_path).resolve()),
        Path(input_path).stat().st_mtime_ns,
        str(model_path.resolve()),
        precision.value,
    )
    reuse_encoder_outputs = os.environ.get("PARAKEET_STANDALONE_EXACT_REUSE_ENCODER_OUTPUTS", "0") != "0"
    if key in _ADAPTIVE_SEEN_INPUTS and reuse_encoder_outputs:
        return transcribe_file_exact(
            input_path=input_path,
            model_path=model_path,
            precision=precision,
            provider=provider,
            weight_dir=weight_dir,
            mapping_path=mapping_path,
        )

    _ADAPTIVE_SEEN_INPUTS.add(key)
    runtime = _load_cached_cpu_runtime(str(model_path), precision)
    transcription = transcribe_with_runtime(input_path=input_path, runtime=runtime)
    return OnnxTranscription(
        input=transcription.input,
        text=transcription.text,
        model_path=transcription.model_path,
        precision=transcription.precision,
        provider="AdaptiveCpuGpuHybridRuntime",
        requested_provider=provider,
        available_providers=transcription.available_providers,
        fallback_used=transcription.fallback_used,
        fallback_reason=transcription.fallback_reason,
    )


def transcribe_file(
    *,
    input_path: str,
    model_path: Path,
    precision: Precision,
    provider: Provider,
    weight_dir: Path = DEFAULT_WEIGHT_DIR,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
) -> OnnxTranscription:
    """Backward-compatible alias for the exact standalone Vulkan path."""

    return transcribe_file_exact(
        input_path=input_path,
        model_path=model_path,
        precision=precision,
        provider=provider,
        weight_dir=weight_dir,
        mapping_path=mapping_path,
    )
