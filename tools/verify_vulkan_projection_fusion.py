#!/usr/bin/env python
"""Verify synthetic projection MatMul + Add/Mul fusion patterns.

This harness creates a tiny ONNX graph shaped like the audited Parakeet encoder
fusion candidates: an initializer-backed fp32 projection MatMul followed by one
direct Add or Mul consumer. It compares the requested provider against CPU and
records profiling evidence for the current unfused kernels or for the
`com.microsoft::VulkanProjectionFusedAdd/Mul` custom fused-op scaffold.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.vulkan_verify import (
    CPU_EXECUTION_PROVIDER,
    VULKAN_EXECUTION_PROVIDER,
    ensure_provider_available,
    extract_profile_kernel_providers,
    session_providers_for,
)

FUSION_PATTERNS = frozenset({"add-bias", "mul-same-shape"})


@dataclass(frozen=True)
class ProjectionFusionVerification:
    provider: str
    model_path: Path
    pattern: str
    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    side_shape: tuple[int, ...]
    max_abs_error: float
    cpu_session_providers: tuple[str, ...]
    provider_session_providers: tuple[str, ...]
    matmul_kernel_providers: tuple[str, ...]
    elementwise_kernel_providers: tuple[str, ...]
    fused_kernel_providers: tuple[str, ...]
    provider_matmul_observed: bool
    provider_elementwise_observed: bool
    provider_fused_kernel_observed: bool


def parse_shape(value: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(part) for part in value.split(",") if part)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid shape {value!r}; expected comma-separated integers") from exc
    if not shape or any(dim <= 0 for dim in shape):
        raise argparse.ArgumentTypeError(f"invalid shape {value!r}; all dimensions must be positive")
    return shape


def validate_projection_fusion_shapes(
    *, pattern: str, a_shape: tuple[int, ...], b_shape: tuple[int, ...], side_shape: tuple[int, ...]
) -> None:
    if pattern not in FUSION_PATTERNS:
        raise SystemExit(f"unknown fusion pattern {pattern!r}; available={', '.join(sorted(FUSION_PATTERNS))}")
    if len(a_shape) != 3:
        raise SystemExit("projection fusion harness currently expects rank-3 left input: batch,frames,channels")
    if len(b_shape) != 2:
        raise SystemExit("projection right-hand input must be rank-2")
    if a_shape[-1] != b_shape[0]:
        raise SystemExit(f"incompatible projection shapes: {a_shape} x {b_shape}")
    out_shape = (a_shape[0], a_shape[1], b_shape[1])
    if pattern == "add-bias" and side_shape != (b_shape[1],):
        raise SystemExit(f"add-bias side shape must be trailing bias shape {(b_shape[1],)}, got {side_shape}")
    if pattern == "mul-same-shape" and side_shape != out_shape:
        raise SystemExit(f"mul-same-shape side shape must match output shape {out_shape}, got {side_shape}")


def default_side_shape(pattern: str, a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> tuple[int, ...]:
    if pattern == "add-bias":
        return (b_shape[1],)
    if pattern == "mul-same-shape":
        return (a_shape[0], a_shape[1], b_shape[1])
    raise SystemExit(f"unknown fusion pattern {pattern!r}; available={', '.join(sorted(FUSION_PATTERNS))}")


def deterministic_projection_fusion_data(
    *, pattern: str, a_shape: tuple[int, ...], b_shape: tuple[int, ...], side_shape: tuple[int, ...]
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20260603)
    inputs = {"a": rng.normal(loc=0.0, scale=0.2, size=a_shape).astype(np.float32)}
    weights = rng.normal(loc=0.0, scale=0.2, size=b_shape).astype(np.float32)
    side = rng.normal(loc=0.0, scale=0.2, size=side_shape).astype(np.float32)
    if pattern == "mul-same-shape":
        inputs["side"] = side
    return inputs, weights, side


def create_projection_fusion_model(
    *,
    path: Path,
    pattern: str,
    a_shape: tuple[int, ...],
    b_weights: np.ndarray,
    side_values: np.ndarray,
    fused_custom_op: bool = False,
) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    b_shape = tuple(int(dim) for dim in b_weights.shape)
    side_shape = tuple(int(dim) for dim in side_values.shape)
    validate_projection_fusion_shapes(pattern=pattern, a_shape=a_shape, b_shape=b_shape, side_shape=side_shape)
    y_shape = ["batch", "frames", b_shape[1]]
    side_name = "projection_bias" if pattern == "add-bias" else "side"
    elementwise_op = "Add" if pattern == "add-bias" else "Mul"
    initializers = [numpy_helper.from_array(b_weights, name="projection_weight")]
    inputs = [helper.make_tensor_value_info("a", TensorProto.FLOAT, ["batch", "frames", a_shape[-1]])]
    if pattern == "add-bias":
        initializers.append(numpy_helper.from_array(side_values, name=side_name))
    else:
        inputs.append(helper.make_tensor_value_info(side_name, TensorProto.FLOAT, y_shape))

    if fused_custom_op:
        fused_op = "VulkanProjectionFusedAdd" if pattern == "add-bias" else "VulkanProjectionFusedMul"
        nodes = [
            helper.make_node(
                fused_op, ["a", "projection_weight", side_name], ["y"], name=fused_op, domain="com.microsoft"
            )
        ]
        opsets = [helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)]
    else:
        nodes = [
            helper.make_node("MatMul", ["a", "projection_weight"], ["matmul_y"], name="ProjectionFusion_MatMul"),
            helper.make_node(elementwise_op, ["matmul_y", side_name], ["y"], name=f"ProjectionFusion_{elementwise_op}"),
        ]
        opsets = [helper.make_operatorsetid("", 17)]

    graph = helper.make_graph(
        nodes=nodes,
        name=f"parakeet_vulkan_projection_fusion_{pattern.replace('-', '_')}",
        inputs=inputs,
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, y_shape)],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def run_session(
    model_path: Path,
    providers: list[str],
    inputs: dict[str, np.ndarray],
    *,
    profile: bool = False,
    elementwise_op: str,
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    import onnxruntime as ort

    session_options = ort.SessionOptions()
    session_options.enable_profiling = profile
    session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
    output = session.run(None, inputs)[0]
    matmul_providers: tuple[str, ...] = ()
    elementwise_providers: tuple[str, ...] = ()
    fused_providers: tuple[str, ...] = ()
    if profile:
        profile_path = Path(session.end_profiling())
        matmul_providers = extract_profile_kernel_providers(profile_path, {"MatMul"})
        elementwise_providers = extract_profile_kernel_providers(profile_path, {elementwise_op})
        fused_providers = extract_profile_kernel_providers(
            profile_path, {"VulkanProjectionFusedAdd", "VulkanProjectionFusedMul"}
        )
        profile_path.unlink(missing_ok=True)
    return output, tuple(session.get_providers()), matmul_providers, elementwise_providers, fused_providers


def verify_projection_fusion(
    *,
    provider: str,
    model_path: Path,
    pattern: str,
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    side_shape: tuple[int, ...],
    rtol: float,
    atol: float,
    require_provider_matmul: bool,
    require_provider_elementwise: bool,
    fused_custom_op: bool = False,
    require_provider_fused: bool = False,
) -> ProjectionFusionVerification:
    validate_projection_fusion_shapes(pattern=pattern, a_shape=a_shape, b_shape=b_shape, side_shape=side_shape)
    ensure_provider_available(provider)

    inputs, weights, side = deterministic_projection_fusion_data(
        pattern=pattern, a_shape=a_shape, b_shape=b_shape, side_shape=side_shape
    )
    elementwise_op = "Add" if pattern == "add-bias" else "Mul"
    reference_model_path = model_path.with_suffix(".reference.onnx") if fused_custom_op else model_path
    create_projection_fusion_model(
        path=reference_model_path, pattern=pattern, a_shape=a_shape, b_weights=weights, side_values=side
    )
    if fused_custom_op:
        create_projection_fusion_model(
            path=model_path,
            pattern=pattern,
            a_shape=a_shape,
            b_weights=weights,
            side_values=side,
            fused_custom_op=True,
        )
    cpu_output, cpu_session_providers, _, _, _ = run_session(
        reference_model_path, [CPU_EXECUTION_PROVIDER], inputs, elementwise_op=elementwise_op
    )
    provider_output, provider_session_providers, matmul_providers, elementwise_providers, fused_providers = run_session(
        model_path,
        session_providers_for(provider),
        inputs,
        profile=True,
        elementwise_op=elementwise_op,
    )

    np.testing.assert_allclose(provider_output, cpu_output, rtol=rtol, atol=atol)
    max_abs_error = float(np.max(np.abs(provider_output - cpu_output)))
    provider_matmul_observed = provider in matmul_providers
    provider_elementwise_observed = provider in elementwise_providers
    provider_fused_kernel_observed = provider in fused_providers
    if require_provider_matmul and provider != CPU_EXECUTION_PROVIDER and not provider_matmul_observed:
        raise SystemExit(
            f"Projection MatMul did not execute on {provider}; observed providers={matmul_providers or 'none'}"
        )
    if require_provider_elementwise and provider != CPU_EXECUTION_PROVIDER and not provider_elementwise_observed:
        raise SystemExit(
            f"Projection {elementwise_op} did not execute on {provider}; "
            f"observed providers={elementwise_providers or 'none'}"
        )
    if require_provider_fused and provider != CPU_EXECUTION_PROVIDER and not provider_fused_kernel_observed:
        raise SystemExit(
            f"Projection fused custom op did not execute on {provider}; observed providers={fused_providers or 'none'}"
        )

    return ProjectionFusionVerification(
        provider=provider,
        model_path=model_path,
        pattern=pattern,
        a_shape=a_shape,
        b_shape=b_shape,
        side_shape=side_shape,
        max_abs_error=max_abs_error,
        cpu_session_providers=cpu_session_providers,
        provider_session_providers=provider_session_providers,
        matmul_kernel_providers=matmul_providers,
        elementwise_kernel_providers=elementwise_providers,
        fused_kernel_providers=fused_providers,
        provider_matmul_observed=provider_matmul_observed,
        provider_elementwise_observed=provider_elementwise_observed,
        provider_fused_kernel_observed=provider_fused_kernel_observed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default=VULKAN_EXECUTION_PROVIDER)
    parser.add_argument("--pattern", choices=sorted(FUSION_PATTERNS), default="add-bias")
    parser.add_argument("--a-shape", type=parse_shape, default=(1, 8, 1024))
    parser.add_argument("--b-shape", type=parse_shape, default=(1024, 1024))
    parser.add_argument("--side-shape", type=parse_shape)
    parser.add_argument("--model-out", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--allow-cpu-matmul", action="store_true")
    parser.add_argument("--require-provider-elementwise", action="store_true")
    parser.add_argument(
        "--fused-custom-op",
        action="store_true",
        help=(
            "Run the provider against com.microsoft::VulkanProjectionFusedAdd/Mul and CPU against the unfused "
            "reference graph."
        ),
    )
    parser.add_argument("--require-provider-fused", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    side_shape = args.side_shape or default_side_shape(args.pattern, args.a_shape, args.b_shape)
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = args.model_out or (Path(tmpdir) / f"projection_fusion_{args.pattern}.onnx")
        result = verify_projection_fusion(
            provider=args.provider,
            model_path=model_path,
            pattern=args.pattern,
            a_shape=args.a_shape,
            b_shape=args.b_shape,
            side_shape=side_shape,
            rtol=args.rtol,
            atol=args.atol,
            require_provider_matmul=not args.allow_cpu_matmul,
            require_provider_elementwise=args.require_provider_elementwise,
            fused_custom_op=args.fused_custom_op,
            require_provider_fused=args.require_provider_fused,
        )

    details: dict[str, Any] = asdict(result)
    details["model_path"] = str(result.model_path)
    if args.json:
        print(json.dumps(details, indent=2))
        return

    print(f"provider: {result.provider}")
    print(f"pattern: {result.pattern}")
    print(f"shape: {result.a_shape} x {result.b_shape} +/x {result.side_shape}")
    print(f"max_abs_error: {result.max_abs_error:.8g}")
    print(f"CPU session providers: {', '.join(result.cpu_session_providers)}")
    print(f"provider session providers: {', '.join(result.provider_session_providers)}")
    matmul = ", ".join(result.matmul_kernel_providers) if result.matmul_kernel_providers else "none"
    elementwise = ", ".join(result.elementwise_kernel_providers) if result.elementwise_kernel_providers else "none"
    fused = ", ".join(result.fused_kernel_providers) if result.fused_kernel_providers else "none"
    print(f"MatMul kernel providers: {matmul}")
    print(f"elementwise kernel providers: {elementwise}")
    print(f"fused custom-op providers: {fused}")


if __name__ == "__main__":
    main()
