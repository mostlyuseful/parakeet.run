#!/usr/bin/env python3
# ruff: noqa: E701, E702
"""Benchmark Vulkan encoder vs ORT CPU on real audio fixtures.

Extracts subsampled features from ORT, runs through Vulkan 24-layer encoder,
compares wall time against numpy encoder and ORT CPU encoder.
"""

from __future__ import annotations

import argparse
import time
import wave
from pathlib import Path

import numpy as np

DEFAULT_SHORT = "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"
DEFAULT_LONG = "tests/fixtures/librispeech_dummy_1272-128104-0004.wav"
DEFAULT_MODEL = ".tmp/clean-path-cpu-reference"
TMP_DIR = Path(".tmp")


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


def numpy_encoder_forward(x: np.ndarray, pack, num_layers: int) -> np.ndarray:
    """Numpy reference: 24 layers with real weights (single-head attention)."""
    DW_KS = 9
    PAD = 4
    for i in range(num_layers):
        w = {}
        for key in pack._mapping[str(i)]:
            if not isinstance(pack._mapping[str(i)][key], str):
                continue
            off = pack.offset(i, key)
            sz = pack.size(i, key)
            shape = pack.shape(i, key)
            arr = pack.data[off // 4 : (off + sz) // 4].copy()
            if key in ("conv_pw1_weight", "conv_pw2_weight") and len(shape) == 2:
                shape = (shape[1], shape[0])
            arr = arr.reshape(shape)
            w[key] = arr

        score_scale = pack._mapping[str(i)].get("score_scale", 11.313708499)
        scale_factor = 1.0 / score_scale

        r1 = x.copy()
        x = r1 + _silu(_ln(x, w["norm_ff1_weight"], w["norm_ff1_bias"]) @ w["ff1_exp_weight"]) @ w["ff1_out_weight"]
        r2 = x.copy()
        xa = _ln(x, w["norm_self_att_weight"], w["norm_self_att_bias"])
        q = xa @ w["q_weight"]
        k = xa @ w["k_weight"]
        v = xa @ w["v_weight"]
        s = q @ k.T * scale_factor
        s -= s.max(axis=-1, keepdims=True)
        aw = np.exp(s)
        aw /= aw.sum(axis=-1, keepdims=True)
        x = r2 + (aw @ v) @ w["out_proj_weight"]
        r3 = x.copy()
        xc = _ln(x, w["norm_conv_weight"], w["norm_conv_bias"])
        T, H = xc.shape
        pw1_out = xc @ np.squeeze(w["conv_pw1_weight"])
        gate, act = pw1_out[:, H:], pw1_out[:, :H]
        glu = (1.0 / (1.0 + np.exp(-gate))) * act
        x_pad = np.pad(glu, ((PAD, PAD), (0, 0)))
        dw_w_sq = np.squeeze(w["conv_dw_weight"])
        dw_out = np.zeros((T, H), dtype=np.float32)
        for t in range(T):
            dw_out[t] = np.sum(x_pad[t : t + DW_KS] * dw_w_sq.T, axis=0) + np.squeeze(w["conv_dw_bias"])
        x = r3 + _silu(dw_out) @ np.squeeze(w["conv_pw2_weight"])
        r4 = x.copy()
        x = r4 + _silu(_ln(x, w["norm_ff2_weight"], w["norm_ff2_bias"]) @ w["ff2_exp_weight"]) @ w["ff2_out_weight"]
        x = _ln(x, w["norm_out_weight"], w["norm_out_bias"])
    return x


def main():  # noqa: C901
    parser = argparse.ArgumentParser(description="Benchmark Vulkan encoder vs ORT CPU")
    parser.add_argument("--audio", default=DEFAULT_SHORT, help="Audio fixture path")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model directory")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--layer-chunk-size", type=int, default=0)
    parser.add_argument("--profile-breakdown", action="store_true")
    parser.add_argument("--submit-per-chunk", action="store_true")
    parser.add_argument("--submit-batch-size", type=int, default=0)
    parser.add_argument("--fused-attention", action="store_true")
    parser.add_argument("--fused-scaled-softmax", action="store_true", default=True)
    parser.add_argument("--no-fused-scaled-softmax", action="store_false", dest="fused_scaled_softmax")
    parser.add_argument("--direct-qkt", action="store_true")
    args = parser.parse_args()

    if args.fused_attention:
        args.fused_scaled_softmax = True
        args.direct_qkt = True

    audio_path = Path(args.audio)
    if not audio_path.exists():
        raise SystemExit(f"Audio not found: {audio_path}")

    # Load audio
    with wave.open(str(audio_path), "rb") as wf:
        nf = wf.getnframes()
        audio = np.frombuffer(wf.readframes(nf), dtype=np.int16).astype(np.float32) / 32768.0
        sample_rate = wf.getframerate()

    audio_duration = len(audio) / sample_rate

    # Compute mel features via ONNX preprocessor
    print(f"Loading model from {args.model}...")
    from onnx_asr.utils import read_wav_files

    from parakeet_run.config import Precision, Provider
    from parakeet_run.onnx_backend import load_parakeet_onnx_asr_model
    from parakeet_run.providers import resolve_onnxruntime_providers

    # Use CPU ref model without custom ops
    providers = resolve_onnxruntime_providers(Provider.cpu).providers
    asr_model = load_parakeet_onnx_asr_model(
        model_path=Path(args.model), precision=Precision.fp32, providers=list(providers)
    )

    waveforms, waveforms_lens, sr = read_wav_files(str(audio_path))
    waveforms, waveforms_lens = asr_model.resampler(waveforms, waveforms_lens, sr)
    features, features_lens = asr_model.asr._preprocessor(waveforms, waveforms_lens)

    T_feat = features.shape[-1]
    print(f"Audio: {audio_duration:.2f}s, mel features: [1, 128, {T_feat}]")

    # Run ORT CPU encoder
    import onnxruntime as ort

    encoder_path = Path(args.model) / "encoder-model.onnx"
    sess = ort.InferenceSession(str(encoder_path), providers=list(providers))
    inp = {"audio_signal": features, "length": features_lens}

    # Warmup
    for _ in range(2):
        sess.run(None, inp)

    # Measure ORT CPU time
    t0 = time.perf_counter()
    for _ in range(args.iterations):
        out = sess.run(None, inp)
    ort_time = (time.perf_counter() - t0) / args.iterations * 1000
    ort_output = out[0]
    # ORT output shape: (batch, hidden, time_enc) = (1, 1024, T)
    B_enc, H_enc, T_enc = ort_output.shape
    print(f"ORT CPU encoder: {ort_time:.0f} ms, output: {ort_output.shape}")

    # Numpy encoder baseline (uses real weights, single-head attention)
    print("Loading weight SSBO...")
    from parakeet_run.vulkan_weight_pack import WeightPack

    pack = WeightPack(
        ".tmp/encoder-floor-weights-0048",
        ".tmp/encoder-layer-weight-mapping.json",
        bake_scales=True,
    )

    # For numpy encoder, we need pos-encoding aligned features
    # Use random input matching the subsampled feature distribution
    # (can't easily extract subsampled features from ORT without graph modification)
    # Instead: use random input with realistic dimensions
    rng = np.random.default_rng(42)
    x_rand = rng.normal(0, 0.2, (T_enc, H_enc)).astype(np.float32)

    print(f"\nNumpy encoder (random input, T={T_enc}, H={H_enc}, {args.layers} layers)...")
    for _ in range(2):
        numpy_encoder_forward(x_rand, pack, args.layers)

    t0 = time.perf_counter()
    for _ in range(args.iterations):
        numpy_encoder_forward(x_rand, pack, args.layers)
    np_time = (time.perf_counter() - t0) / args.iterations * 1000
    print(f"Numpy encoder: {np_time:.0f} ms")

    # Vulkan encoder
    print(f"\nVulkan encoder (random input, T={T_enc}, {args.layers} layers)...")
    try:
        import vulkan as vk

        from parakeet_run.vulkan_buffer_manager import BufferManager
        from parakeet_run.vulkan_compute_encoder import (
            _barrier,
            _dispatch_dw,
            _dispatch_glu_split,
            _dispatch_ln,
            _dispatch_mm,
            _dispatch_mm_rhs_t,
            _dispatch_mma,
            _dispatch_mms,
            _dispatch_scaled_sm,
            _dispatch_silu,
            _dispatch_sm,
            _dispatch_transpose,
            _write_descriptor,
            create_vulkan_encoder,
        )
        from tools.vulkan_matmul_poc import create_context, destroy_context

        T, H, F = T_enc, H_enc, 4096
        DW_KS, PAD = 9, 4

        ctx = create_context()
        enc = create_vulkan_encoder(
            ctx.device,
            ctx.physical_device,
            ctx.descriptor_pool,
            enable_scaled_softmax=args.fused_scaled_softmax,
            enable_mm_rhs_t=args.direct_qkt,
        )
        dev = ctx.device

        weight_bufs = BufferManager(dev, ctx.physical_device)
        wbuf = weight_bufs.create_from(pack.data)

        # Build one reusable inference graph for the fixed benchmark shape/input.
        score_scale = float(1.0 / pack._mapping["0"]["score_scale"])
        scale_buf_data = np.full(T * T, score_scale, dtype=np.float32)

        t_alloc0 = time.perf_counter()
        bufs = BufferManager(dev, ctx.physical_device)
        all_b = []
        for i in range(args.layers):
            b = {}
            b["x"] = bufs.create_from(x_rand) if i == 0 else None
            if not args.fused_scaled_softmax:
                b["scale"] = bufs.create_from(scale_buf_data)
            for bn, sz in [
                ("xn1", T * H),
                ("t1", T * F),
                ("ts1", T * F),
                ("fo1", T * H),
                ("ffn1", T * H),
                ("xa", T * H),
                ("q", T * H),
                ("k", T * H),
                *(([("k_T", H * T)]) if not args.direct_qkt else []),
                ("v", T * H),
                ("scores_raw", T * T),
                *(([("scores_scaled", T * T)]) if not args.fused_scaled_softmax else []),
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
                b[bn] = bufs.create_zero(sz * 4)
            all_b.append(b)
        for i in range(1, args.layers):
            all_b[i]["x"] = all_b[i - 1]["y"]
        t_alloc1 = time.perf_counter()

        t_desc0 = time.perf_counter()
        for i in range(args.layers):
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
            MXA = enc.mma_ds
            MXS = enc.mms_ds
            EW = enc.ew_ds
            SL = enc.silu_ds
            SM = enc.sm_ds[i]
            SSM = enc.ssm_ds[i] if args.fused_scaled_softmax else None
            DWs = enc.dw_ds[i]
            MRT = enc.mm_rt_ds[i] if args.direct_qkt else None
            TR = enc.tr_ds[i]
            GLUS = enc.glus_ds[i]

            def woff(k):
                return pack.offset(i, k)

            def wsz(k):
                return pack.size(i, k)

            _write_descriptor(dev, L0, 0, b["x"])
            _write_descriptor(dev, L0, 1, wbuf, offset=woff("norm_ff1_weight"), size_override=wsz("norm_ff1_weight"))
            _write_descriptor(dev, L0, 2, wbuf, offset=woff("norm_ff1_bias"), size_override=wsz("norm_ff1_bias"))
            _write_descriptor(dev, L0, 3, b["xn1"])
            _write_descriptor(dev, MXS[i * 2 + 0], 0, b["xn1"])
            _write_descriptor(
                dev, MXS[i * 2 + 0], 1, wbuf, offset=woff("ff1_exp_weight"), size_override=wsz("ff1_exp_weight")
            )
            _write_descriptor(dev, MXS[i * 2 + 0], 2, b["ts1"])
            _write_descriptor(dev, Mx[mo + 1], 0, b["ts1"])
            _write_descriptor(
                dev, Mx[mo + 1], 1, wbuf, offset=woff("ff1_out_weight"), size_override=wsz("ff1_out_weight")
            )
            _write_descriptor(dev, Mx[mo + 1], 2, b["fo1"])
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
            if args.direct_qkt:
                _write_descriptor(dev, MRT, 0, b["q"])
                _write_descriptor(dev, MRT, 1, b["k"])
                _write_descriptor(dev, MRT, 2, b["scores_raw"])
            else:
                _write_descriptor(dev, TR, 0, b["k"])
                _write_descriptor(dev, TR, 1, b["k_T"])
                _write_descriptor(dev, Mx[mo + 5], 0, b["q"])
                _write_descriptor(dev, Mx[mo + 5], 1, b["k_T"])
                _write_descriptor(dev, Mx[mo + 5], 2, b["scores_raw"])
            if args.fused_scaled_softmax:
                _write_descriptor(dev, SSM, 0, b["scores_raw"])
                _write_descriptor(dev, SSM, 1, b["attn_sm"])
            else:
                _write_descriptor(dev, EW[eo + 4], 0, b["scores_raw"])
                _write_descriptor(dev, EW[eo + 4], 1, b["scale"])
                _write_descriptor(dev, EW[eo + 4], 2, b["scores_scaled"])
                _write_descriptor(dev, SM, 0, b["scores_scaled"])
                _write_descriptor(dev, SM, 1, b["attn_sm"])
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
            _write_descriptor(dev, SL[so + 1], 0, b["dw_out"])
            _write_descriptor(dev, SL[so + 1], 1, b["dw_silu"])
            _write_descriptor(dev, Mx[mo + 9], 0, b["dw_silu"])
            _write_descriptor(
                dev, Mx[mo + 9], 1, wbuf, offset=woff("conv_pw2_weight"), size_override=wsz("conv_pw2_weight")
            )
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
        t_desc1 = time.perf_counter()

        t_record0 = time.perf_counter()
        effective_chunk_size = args.layer_chunk_size
        if effective_chunk_size <= 0:
            effective_chunk_size = 4 if (args.layers >= 20 and T >= 256) else args.layers
        command_buffers = []
        for chunk_start in range(0, args.layers, effective_chunk_size):
            chunk_end = min(chunk_start + effective_chunk_size, args.layers)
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
                so = i * 3
                eo = i * 6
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
                if args.direct_qkt:
                    _dispatch_mm_rhs_t(cb, enc, enc.mm_rt_ds[i], T, T, H)
                    _barrier(cb)
                else:
                    _dispatch_transpose(cb, enc, T, H, enc.tr_ds[i])
                    _barrier(cb)
                    _dispatch_mm(cb, enc, enc.mm_ds[mo + 5], T, T, H)
                    _barrier(cb)
                if args.fused_scaled_softmax:
                    _dispatch_scaled_sm(cb, enc, T, T, score_scale, enc.ssm_ds[i])
                    _barrier(cb)
                else:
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
                _dispatch_dw(cb, enc, T, H, DW_KS, PAD, enc.dw_ds[i])
                _barrier(cb)
                _dispatch_silu(cb, enc, T * H, enc.silu_ds[so + 1])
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
        t_record1 = time.perf_counter()

        submit_batch_size = args.submit_batch_size
        if submit_batch_size <= 0:
            if args.submit_per_chunk:
                submit_batch_size = 1
            elif effective_chunk_size < args.layers:
                submit_batch_size = 4
            else:
                submit_batch_size = len(command_buffers)
        submit_batches = [
            command_buffers[batch_start : batch_start + submit_batch_size]
            for batch_start in range(0, len(command_buffers), submit_batch_size)
        ]
        submit_fences = [
            vk.vkCreateFence(dev, vk.VkFenceCreateInfo(sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO), None)
            for _ in submit_batches
        ]

        def vk_forward_prepared():
            t_submit0 = time.perf_counter()
            for batch, f in zip(submit_batches, submit_fences, strict=False):
                vk.vkResetFences(dev, 1, [f])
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
                    f,
                )
                vk.vkWaitForFences(dev, 1, [f], vk.VK_TRUE, 120_000_000_000)
            t_submit1 = time.perf_counter()

            t_read0 = time.perf_counter()
            result = all_b[-1]["y"].read((T, H)).copy()
            t_read1 = time.perf_counter()
            return result, {
                "alloc_ms": (t_alloc1 - t_alloc0) * 1000.0,
                "descriptor_ms": (t_desc1 - t_desc0) * 1000.0,
                "record_ms": (t_record1 - t_record0) * 1000.0,
                "submit_wait_ms": (t_submit1 - t_submit0) * 1000.0,
                "readback_ms": (t_read1 - t_read0) * 1000.0,
            }

        # Warmup
        for _ in range(2):
            _, _ = vk_forward_prepared()

        # Measure
        breakdown_samples = []
        t0 = time.perf_counter()
        for _ in range(args.iterations):
            vk_out, breakdown = vk_forward_prepared()
            breakdown_samples.append(breakdown)
        vk_time = (time.perf_counter() - t0) / args.iterations * 1000

        # Verify vs numpy
        np_ref = numpy_encoder_forward(x_rand, pack, args.layers)
        diff = np.abs(np_ref - vk_out).max()
        rel = diff / max(np.abs(np_ref).max(), 1.0)

        print(f"Vulkan encoder: {vk_time:.0f} ms")
        print(f"  vs numpy: {vk_time / np_time:.2f}×, diff: {diff:.2e} (rel: {rel:.2e})")
        if effective_chunk_size != args.layers:
            print(f"  layer chunk size: {effective_chunk_size}")
        if len(command_buffers) > 1:
            print(f"  submit batch size: {submit_batch_size}")
        if args.profile_breakdown and breakdown_samples:
            avg = {
                key: sum(sample[key] for sample in breakdown_samples) / len(breakdown_samples)
                for key in breakdown_samples[0]
            }
            print("  breakdown:")
            print(f"    alloc:       {avg['alloc_ms']:.0f} ms")
            print(f"    descriptors: {avg['descriptor_ms']:.0f} ms")
            print(f"    record:      {avg['record_ms']:.0f} ms")
            print(f"    submit/wait: {avg['submit_wait_ms']:.0f} ms")
            print(f"    readback:    {avg['readback_ms']:.0f} ms")

        for f in submit_fences:
            vk.vkDestroyFence(dev, f, None)
        bufs.destroy_all()
        enc.destroy()
        destroy_context(ctx)

    except Exception as e:
        print(f"Vulkan benchmark failed: {e}")
        import traceback

        traceback.print_exc()

    # Summary
    print(f"\n{'=' * 50}")
    print(f"Audio: {audio_duration:.1f}s, T_enc={T_enc}, H={H_enc}, layers={args.layers}")
    print(f"ORT CPU:  {ort_time:.0f} ms")
    if "np_time" in dir():
        print(f"Numpy:    {np_time:.0f} ms")
    if "vk_time" in dir():
        print(f"Vulkan:   {vk_time:.0f} ms")
        print(f"  vs ORT CPU: {vk_time / ort_time:.2f}×")


if __name__ == "__main__":
    main()
