#!/usr/bin/env python
"""Report current readiness for Parakeet Vulkan/iGPU execution experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from parakeet_run.config import Provider
from parakeet_run.providers import VULKAN_EXECUTION_PROVIDER, resolve_onnxruntime_providers

FIRST_FP32_ENCODER_KERNELS = (
    "MatMul",
    "Conv",
    "Add",
    "Mul",
    "LayerNormalization",
    "Softmax",
    "Transpose",
    "Reshape",
)

DEFERRED_KERNELS = (
    "LSTM",
    "DynamicQuantizeLSTM",
    "DynamicQuantizeLinear",
    "MatMulInteger",
    "ConvInteger",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=Path("docs/vulkan-op-audit.json"),
        help="Machine-readable audit produced by tools/audit_onnx_graph.py.",
    )
    args = parser.parse_args()

    selection = resolve_onnxruntime_providers(Provider.auto)
    audit = json.loads(args.audit_json.read_text(encoding="utf-8"))
    encoder_fp32 = next(model for model in audit["models"] if Path(model["path"]).name == "encoder-model.onnx")
    encoder_ops = set(encoder_fp32["operator_counts"])

    present_first_kernels = [op for op in FIRST_FP32_ENCODER_KERNELS if op in encoder_ops]
    deferred_present = sorted(
        {op for model in audit["models"] for op in model["operator_counts"] if op in DEFERRED_KERNELS}
    )

    print("Parakeet Vulkan readiness")
    print(f"available ORT providers: {', '.join(selection.available)}")
    print(f"auto-selected provider: {selection.primary}")
    if selection.fallback_used:
        print(f"auto fallback: {selection.fallback_reason}")
    print(f"{VULKAN_EXECUTION_PROVIDER} available: {VULKAN_EXECUTION_PROVIDER in selection.available}")
    print()
    print("first useful fp32 encoder partition candidate kernels:")
    for op in present_first_kernels:
        print(f"- {op}: present in fp32 encoder")
    print()
    print("deferred/unsupported full-offload kernel families present:")
    for op in deferred_present:
        print(f"- {op}")

    if VULKAN_EXECUTION_PROVIDER not in selection.available:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
