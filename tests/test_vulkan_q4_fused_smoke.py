#!/usr/bin/env python3
"""End-to-end smoke test for the Vulkan Q4Fused ctypes integration."""

import ctypes
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ARTIFACT = REPO / ".tmp/nemotron-cpp-int4-graph-plan/artifact"


def cpu_q4_fused(K, N, block_size, q4_raw_bytes, scales_raw_bytes, inp):
    q4_raw = np.frombuffer(q4_raw_bytes, dtype=np.uint8)
    sc_raw = np.frombuffer(scales_raw_bytes, dtype=np.float32)
    rows = inp.shape[0]
    blocks = K // block_size
    k_pairs = block_size // 2
    q4_2d = q4_raw.reshape(N, blocks, k_pairs)
    sc_2d = sc_raw.reshape(N, blocks)
    out = np.zeros((rows, N), dtype=np.float32)
    for row in range(rows):
        for n in range(N):
            acc = 0.0
            for block in range(blocks):
                scale = sc_2d[n, block]
                off = block * block_size
                for k_pair in range(k_pairs):
                    byte_val = int(q4_2d[n, block, k_pair])
                    lo = (byte_val & 0x0F) - 8
                    hi = ((byte_val >> 4) & 0x0F) - 8
                    acc += inp[row, off + k_pair * 2] * scale * lo
                    acc += inp[row, off + k_pair * 2 + 1] * scale * hi
            out[row, n] = acc
    return out


def run_projection_smoke(pattern: str):
    from parakeet_run.vulkan_q4_fused import (
        VulkanQ4FusedHandle,
        load_q4_fused_projection_spec,
        load_vulkan_q4_lib,
    )

    lib = load_vulkan_q4_lib()
    if lib is None:
        print("SKIP: lib not found")
        sys.exit(0)

    spec = load_q4_fused_projection_spec(ARTIFACT, "steady", pattern, include_raw=True)
    assert spec.q4_raw is not None
    assert spec.scales_raw is not None
    print(f"Loaded {spec.family}: K={spec.K} N={spec.N} block_size={spec.block_size}")
    print(f"Packed: q4={len(spec.packed_q4_u32)}B scales={len(spec.scale_tiles)}B")

    h = VulkanQ4FusedHandle.from_spec(lib, spec)
    print(f"Vulkan handle OK: K={h.K} N={h.N}")

    rng = np.random.RandomState(42)
    rows = 4
    inp = rng.randn(rows, spec.K).astype(np.float32)
    cpu = cpu_q4_fused(spec.K, spec.N, spec.block_size, spec.q4_raw, spec.scales_raw, inp)
    gpu = np.zeros((rows, spec.N), dtype=np.float32)
    h.run_into(inp.tobytes(), gpu, rows)

    print(f"CPU[0,:4]: {cpu[0, :4]}")
    print(f"GPU[0,:4]: {gpu[0, :4]}")
    max_abs_err = np.max(np.abs(cpu - gpu))
    print(f"max_abs_err={max_abs_err:.6e}")
    h.close()
    if max_abs_err >= 1e-4:
        print("FAIL")
        sys.exit(1)
    print("PASS")


def run_chain_silu_smoke():
    from parakeet_run.vulkan_q4_fused import (
        VulkanQ4FusedHandle,
        load_q4_fused_projection_spec,
        load_vulkan_q4_lib,
        run_chains_silu_ptrs,
    )

    lib = load_vulkan_q4_lib()
    if lib is None:
        print("SKIP: lib not found")
        sys.exit(0)

    spec1 = load_q4_fused_projection_spec(ARTIFACT, "steady", "/layers.0/feed_forward1/linear1/", include_raw=True)
    spec2 = load_q4_fused_projection_spec(ARTIFACT, "steady", "/layers.0/feed_forward1/linear2/", include_raw=True)
    assert spec1.q4_raw is not None and spec1.scales_raw is not None
    assert spec2.q4_raw is not None and spec2.scales_raw is not None
    h1 = VulkanQ4FusedHandle.from_spec(lib, spec1)
    h2 = VulkanQ4FusedHandle.from_spec(lib, spec2)

    rng = np.random.RandomState(123)
    rows = 4
    inp = rng.randn(rows, spec1.K).astype(np.float32)
    hidden = cpu_q4_fused(spec1.K, spec1.N, spec1.block_size, spec1.q4_raw, spec1.scales_raw, inp)
    activated = hidden / (1.0 + np.exp(-hidden))
    cpu = cpu_q4_fused(spec2.K, spec2.N, spec2.block_size, spec2.q4_raw, spec2.scales_raw, activated)
    gpu = np.zeros((rows, spec2.N), dtype=np.float32)

    run_chains_silu_ptrs(
        lib,
        [h1],
        [h2],
        [inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float))],
        rows,
        [gpu.ctypes.data_as(ctypes.POINTER(ctypes.c_float))],
    )
    max_abs_err = np.max(np.abs(cpu - gpu))
    mean_abs_err = np.mean(np.abs(cpu - gpu))
    print(f"Chain SiLU CPU[0,:4]: {cpu[0, :4]}")
    print(f"Chain SiLU GPU[0,:4]: {gpu[0, :4]}")
    print(f"chain_silu_max_abs_err={max_abs_err:.6e} mean_abs_err={mean_abs_err:.6e}")
    h1.close()
    h2.close()
    # Device-side GLSL exp() is not bit-identical to NumPy/CPU SiLU, but this is
    # well within the existing no-ORT projection/layer drift scale.
    if max_abs_err >= 3e-3 or mean_abs_err >= 3e-4:
        print("FAIL")
        sys.exit(1)
    print("CHAIN SILU PASS")


def main():
    # One FFN1/up projection and one FFN2/down projection, both from real layer-0 artifact weights.
    run_projection_smoke("/layers.0/feed_forward1/linear1/")
    run_projection_smoke("/layers.0/feed_forward2/linear2/")
    run_chain_silu_smoke()
    print("Cleanup OK")


if __name__ == "__main__":
    main()
