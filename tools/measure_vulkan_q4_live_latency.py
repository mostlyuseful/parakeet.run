#!/usr/bin/env python3
"""Measure no-ORT Vulkan+CPU live-shaped FFN1+FFN2 projection performance.

Creates Vulkan handles for all Nemotron feed-forward Q4 projections:

- feed_forward1/linear1
- feed_forward1/linear2
- feed_forward2/linear1
- feed_forward2/linear2

This is still a projection-island benchmark, not the final live session wiring. It uses
live-shaped rows=4 calls, device-resident weights, and reports wall/CPU/RSS/power proxy data.

Usage:
    PARAKEET_NEMOTRON_VULKAN=1 PYTHONPATH=src uv run --no-sync python tools/measure_vulkan_q4_live_latency.py
"""

from __future__ import annotations

import ctypes
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ARTIFACT = REPO / ".tmp/nemotron-cpp-int4-graph-plan/artifact"

# Same-run baseline checkpoint from the completed hybrid-session task.
NO_ORT_CPU_BASELINE = {
    "short": {"encoder_ms_block": 219.3, "cpu_s_as": 11.68},
    "long": {"encoder_ms_block": 225.5, "cpu_s_as": 7.49},
}
NO_ORT_PHASE_PROFILE = {
    "ffn1_ffn2_cpu_ms_block": 128.6,
    "encoder_cpu_ms_block": 329.4,
    "encoder_share_of_total_cpu": 0.70,
}


def _cpu_time() -> tuple[float, float]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime, usage.ru_stime


def _detect_power() -> dict:
    from parakeet_run.power import detect_power_status, detect_system_power_context

    return detect_power_status() | detect_system_power_context()


def _proc_status_kb(name: str) -> int:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(f"{name}:"):
                return int(line.split()[1])
    except Exception:
        pass
    return 0


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def main():
    from parakeet_run.vulkan_q4_fused import (
        DEFAULT_FFN_PROJECTION_FAMILIES,
        VulkanQ4FusedHandle,
        load_nemotron_ffn_projection_specs,
        load_vulkan_q4_lib,
        run_chains_silu_ptrs,
        run_many_ptrs,
    )

    lib = load_vulkan_q4_lib()
    if lib is None:
        print("SKIP: Vulkan lib not found")
        sys.exit(0)

    power = _detect_power()
    print(
        f"power_source={power['power_source']} "
        f"governor={power['cpu_scaling_governor']} "
        f"profile={power['platform_profile']}"
    )

    specs = load_nemotron_ffn_projection_specs(ARTIFACT)
    print(f"Loaded {len(specs)} FFN projection weights")
    for family in DEFAULT_FFN_PROJECTION_FAMILIES:
        family_specs = [spec for spec in specs if spec.family == family]
        shape_summary = sorted({(spec.K, spec.N, spec.block_size) for spec in family_specs})
        print(f"  {family}: {len(family_specs)} projections {shape_summary}")

    # Create Vulkan handles for all projections.
    handles: list[tuple[object, VulkanQ4FusedHandle]] = []
    t0 = time.perf_counter()
    for spec in specs:
        handles.append((spec, VulkanQ4FusedHandle.from_spec(lib, spec)))
    init_s = time.perf_counter() - t0
    print(f"Created {len(handles)} Vulkan handles in {init_s:.3f}s")

    rss_kb = _proc_status_kb("VmRSS")
    hwm_kb = _proc_status_kb("VmHWM")

    rows = 4  # live chunk shape
    rng = np.random.RandomState(42)
    inputs_by_k = {K: rng.randn(rows, K).astype(np.float32) for K in sorted({spec.K for spec in specs})}
    outputs_by_n = {N: np.zeros((rows, N), dtype=np.float32) for N in sorted({spec.N for spec in specs})}
    input_ptrs_by_k = {K: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for K, arr in inputs_by_k.items()}
    output_ptrs_by_n = {N: arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for N, arr in outputs_by_n.items()}

    gpu_times_cold_by_family: dict[str, list[float]] = defaultdict(list)
    gpu_times_warm_by_family: dict[str, list[float]] = defaultdict(list)
    cpu_times_warm_by_family: dict[str, list[float]] = defaultdict(list)

    warm_per_projection = 3
    for spec, handle in handles:
        input_ptr = input_ptrs_by_k[spec.K]
        output_ptr = output_ptrs_by_n[spec.N]

        t0 = time.perf_counter()
        handle.run_ptrs(input_ptr, output_ptr, rows)
        gpu_times_cold_by_family[spec.family].append((time.perf_counter() - t0) * 1e6)

        cpu_u0, cpu_s0 = _cpu_time()
        warm_total_us = 0.0
        for _ in range(warm_per_projection):
            t0 = time.perf_counter()
            handle.run_ptrs(input_ptr, output_ptr, rows)
            warm_total_us += (time.perf_counter() - t0) * 1e6
        cpu_u1, cpu_s1 = _cpu_time()
        gpu_times_warm_by_family[spec.family].append(warm_total_us / warm_per_projection)
        cpu_time_us = ((cpu_u1 - cpu_u0) + (cpu_s1 - cpu_s0)) * 1e6 / warm_per_projection
        cpu_times_warm_by_family[spec.family].append(cpu_time_us)

    # Warm full projection-island chunk benchmark using one C API call and one Vulkan submit/wait.
    warm_chunks = 5
    chunk_times_us = []
    batch_handles = [handle for _, handle in handles]
    batch_input_ptrs = [input_ptrs_by_k[spec.K] for spec, _ in handles]
    batch_rows = [rows for _ in handles]
    batch_output_ptrs = [output_ptrs_by_n[spec.N] for spec, _ in handles]
    cpu_u0, cpu_s0 = _cpu_time()
    for _ in range(warm_chunks):
        t0 = time.perf_counter()
        run_many_ptrs(lib, batch_handles, batch_input_ptrs, batch_rows, batch_output_ptrs)
        chunk_times_us.append((time.perf_counter() - t0) * 1e6)
    cpu_u1, cpu_s1 = _cpu_time()
    cpu_warm_chunk_us = ((cpu_u1 - cpu_u0) + (cpu_s1 - cpu_s0)) / warm_chunks * 1e6

    # Fusion-boundary experiment: run 48 device-resident linear1→SiLU→linear2 chains.
    # This measures the host/device boundary win from avoiding the 4096-wide intermediate
    # download+upload while preserving the FFN activation boundary.
    handle_by_key = {(spec.layer, spec.family): handle for spec, handle in handles}
    chain_first_handles = []
    chain_second_handles = []
    chain_input_ptrs = []
    chain_output_ptrs = []
    for layer in range(24):
        for prefix in ("feed_forward1", "feed_forward2"):
            chain_first_handles.append(handle_by_key[(layer, f"{prefix}/linear1")])
            chain_second_handles.append(handle_by_key[(layer, f"{prefix}/linear2")])
            chain_input_ptrs.append(input_ptrs_by_k[1024])
            chain_output_ptrs.append(output_ptrs_by_n[1024])
    chain_times_us = []
    chain_cpu_u0, chain_cpu_s0 = _cpu_time()
    for _ in range(warm_chunks):
        t0 = time.perf_counter()
        run_chains_silu_ptrs(
            lib,
            chain_first_handles,
            chain_second_handles,
            chain_input_ptrs,
            rows,
            chain_output_ptrs,
        )
        chain_times_us.append((time.perf_counter() - t0) * 1e6)
    chain_cpu_u1, chain_cpu_s1 = _cpu_time()
    chain_cpu_warm_chunk_us = ((chain_cpu_u1 - chain_cpu_u0) + (chain_cpu_s1 - chain_cpu_s0)) / warm_chunks * 1e6

    upload_bytes_per_chunk = sum(rows * spec.K * 4 for spec in specs)
    download_bytes_per_chunk = sum(rows * spec.N * 4 for spec in specs)
    device_weight_bytes = sum(spec.upload_bytes for spec in specs)

    print("\n========== VULKAN FFN1+FFN2 PROJECTION-ISLAND MEASUREMENT ==========")
    print(f"Projection handles: {len(handles)}")
    print(f"Rows: {rows}")
    print(f"Init ({len(handles)} handles): {init_s:.3f}s")
    print(f"RSS: {rss_kb / 1024:.0f} MB  HWM: {hwm_kb / 1024:.0f} MB")
    print(f"Device-resident quantized weights+scales: {device_weight_bytes / (1024 * 1024):.1f} MiB")

    print("\nPer-family timing:")
    print("| Family | Count | KxN | GPU cold/proj us | GPU warm/proj us | CPU mgmt/proj us |")
    print("|---|---:|---|---:|---:|---:|")
    for family in DEFAULT_FFN_PROJECTION_FAMILIES:
        family_specs = [spec for spec in specs if spec.family == family]
        shapes = ", ".join(f"{K}x{N}" for K, N in sorted({(spec.K, spec.N) for spec in family_specs}))
        print(
            f"| {family} | {len(family_specs)} | {shapes} | "
            f"{_mean(gpu_times_cold_by_family[family]):.1f} | "
            f"{_mean(gpu_times_warm_by_family[family]):.1f} | "
            f"{_mean(cpu_times_warm_by_family[family]):.1f} |"
        )

    print("\nPer-chunk (all FFN1+FFN2 projections sequenced):")
    print(f"  GPU wall warm chunk avg ({warm_chunks} iters): {np.mean(chunk_times_us) / 1000:.1f} ms")
    print(f"  Process CPU time per chunk: {cpu_warm_chunk_us / 1000:.1f} ms")
    print(f"  Upload per chunk: {upload_bytes_per_chunk / 1024:.0f} KB")
    print(f"  Download per chunk: {download_bytes_per_chunk / 1024:.0f} KB")
    print("\nFusion-boundary experiment (linear1→SiLU→linear2):")
    print(f"  Chains: {len(chain_first_handles)}")
    print(f"  GPU wall warm chunk avg ({warm_chunks} iters): {np.mean(chain_times_us) / 1000:.1f} ms")
    print(f"  Process CPU time per chunk: {chain_cpu_warm_chunk_us / 1000:.1f} ms")
    print(f"  Upload per chunk: {len(chain_first_handles) * rows * 1024 * 4 / 1024:.0f} KB")
    print(f"  Download per chunk: {len(chain_first_handles) * rows * 1024 * 4 / 1024:.0f} KB")
    print("  Includes device-side SiLU activation and avoids the 4096-wide host intermediate.")

    ffn2_only_gpu_ms = 21.7
    ffn2_only_cpu_mgmt_ms = 8.3
    combined_gpu_ms = float(np.mean(chunk_times_us) / 1000)
    combined_cpu_mgmt_ms = float(cpu_warm_chunk_us / 1000)
    print("\nComparison against no-ORT CPU live baseline checkpoint:")
    print("| Fixture | CPU Enc ms/block | CPU s/as | FFN2-only GPU ms | FFN1+FFN2 GPU ms | CPU mgmt ms |")
    print("|---|---:|---:|---:|---:|---:|")
    for fixture, baseline in NO_ORT_CPU_BASELINE.items():
        print(
            f"| {fixture} | {baseline['encoder_ms_block']:.1f} | {baseline['cpu_s_as']:.2f} | "
            f"{ffn2_only_gpu_ms:.1f} | {combined_gpu_ms:.1f} | {combined_cpu_mgmt_ms:.1f} |"
        )

    delta_gpu_ms = combined_gpu_ms - ffn2_only_gpu_ms
    delta_cpu_mgmt_ms = combined_cpu_mgmt_ms - ffn2_only_cpu_mgmt_ms
    ffn_cpu_ms = NO_ORT_PHASE_PROFILE["ffn1_ffn2_cpu_ms_block"]
    encoder_cpu_ms = NO_ORT_PHASE_PROFILE["encoder_cpu_ms_block"]
    encoder_share = NO_ORT_PHASE_PROFILE["encoder_share_of_total_cpu"]
    projection_cpu_saved_ms = max(0.0, ffn_cpu_ms - combined_cpu_mgmt_ms)
    projection_cpu_saved_pct = projection_cpu_saved_ms / ffn_cpu_ms * 100.0
    projected_total_cpu_reduction_pct = projection_cpu_saved_ms / encoder_cpu_ms * encoder_share * 100.0
    wall_saved_ms = ffn_cpu_ms - combined_gpu_ms

    print("\nProjection-island delta vs FFN2-only Vulkan benchmark:")
    print(f"  Additional FFN1 coverage GPU wall: +{delta_gpu_ms:.1f} ms/chunk")
    print(f"  Additional FFN1 coverage CPU mgmt: +{delta_cpu_mgmt_ms:.1f} ms/chunk")
    print("\nProjection against no-ORT FFN phase profile:")
    print(f"  CPU FFN1+FFN2 bucket: {ffn_cpu_ms:.1f} ms/block")
    print(f"  Vulkan FFN1+FFN2 wall: {combined_gpu_ms:.1f} ms/block")
    print(f"  Wall saved at this boundary: {wall_saved_ms:.1f} ms/block")
    print(f"  Projection-local process CPU saved: {projection_cpu_saved_pct:.1f}%")
    print(f"  Projected total process CPU s/as reduction: {projected_total_cpu_reduction_pct:.1f}%")
    print("\nVerdict:")
    if projected_total_cpu_reduction_pct >= 20.0:
        print("  GO: measured projection-island CPU proxy clears the >=20% total CPU-s/as gate.")
    else:
        print("  CONDITIONAL NO-GO for naive per-projection host-bound wiring: below >=20% total CPU-s/as gate.")
        print("  Proceed only if C++ session wiring batches boundaries or lowers per-projection CPU/transfer overhead.")

    for _, handle in handles:
        handle.close()
    print("\nCleanup OK")


if __name__ == "__main__":
    main()
