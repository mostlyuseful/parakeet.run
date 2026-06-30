#!/usr/bin/env python
"""Verify a dynamic-left fp32 encoder projection MatMul on Vulkan.

This harness models the next Parakeet encoder partition step more closely than
`verify_vulkan_matmul.py`: the right-hand projection is an initializer and the
left-hand input has symbolic batch/time dimensions in the ONNX graph. Runtime
feeds still use a concrete Parakeet-representative shape.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from verify_vulkan_matmul import CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER, extract_kernel_providers


@dataclass(frozen=True)
class EncoderProjectionVerification:
    provider: str
    model_path: Path
    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    max_abs_error: float
    cpu_session_providers: tuple[str, ...]
    provider_session_providers: tuple[str, ...]
    kernel_providers: tuple[str, ...]
    provider_kernel_observed: bool


def parse_shape(value: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(part) for part in value.split(",") if part)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid shape {value!r}; expected comma-separated integers") from exc
    if not shape or any(dim <= 0 for dim in shape):
        raise argparse.ArgumentTypeError(f"invalid shape {value!r}; all dimensions must be positive")
    return shape


def validate_projection_shapes(a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> None:
    if len(a_shape) not in {2, 3}:
        raise SystemExit("encoder projection harness supports rank-2 or rank-3 left input only")
    if len(b_shape) != 2:
        raise SystemExit("encoder projection right-hand input must be rank-2")
    if a_shape[-1] != b_shape[0]:
        raise SystemExit(f"incompatible projection shapes: {a_shape} x {b_shape}")


def deterministic_projection_inputs(
    a_shape: tuple[int, ...], b_shape: tuple[int, ...]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(20260602)
    inputs = {"a": rng.normal(loc=0.0, scale=0.2, size=a_shape).astype(np.float32)}
    weights = rng.normal(loc=0.0, scale=0.2, size=b_shape).astype(np.float32)
    return inputs, weights


def create_dynamic_projection_model(
    path: Path,
    a_shape: tuple[int, ...],
    b_weights: np.ndarray,
) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    b_shape = tuple(int(dim) for dim in b_weights.shape)
    validate_projection_shapes(a_shape, b_shape)

    if len(a_shape) == 2:
        symbolic_a_shape: list[str | int] = ["tokens", a_shape[-1]]
        symbolic_y_shape: list[str | int] = ["tokens", b_shape[1]]
    else:
        symbolic_a_shape = ["batch", "frames", a_shape[-1]]
        symbolic_y_shape = ["batch", "frames", b_shape[1]]

    graph = helper.make_graph(
        nodes=[helper.make_node("MatMul", ["a", "projection_weight"], ["y"], name="EncoderProjection_MatMul")],
        name="parakeet_vulkan_dynamic_encoder_projection",
        inputs=[helper.make_tensor_value_info("a", TensorProto.FLOAT, symbolic_a_shape)],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, symbolic_y_shape)],
        initializer=[numpy_helper.from_array(b_weights, name="projection_weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def run_session(
    model_path: Path,
    providers: list[str],
    inputs: dict[str, np.ndarray],
    *,
    profile: bool = False,
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    import onnxruntime as ort

    session_options = ort.SessionOptions()
    session_options.enable_profiling = profile
    session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
    output = session.run(None, inputs)[0]
    kernel_providers: tuple[str, ...] = ()
    if profile:
        profile_path = Path(session.end_profiling())
        kernel_providers = extract_kernel_providers(profile_path)
        profile_path.unlink(missing_ok=True)
    return output, tuple(session.get_providers()), kernel_providers


def verify_projection(
    *,
    provider: str,
    model_path: Path,
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    rtol: float,
    atol: float,
    require_provider_kernel: bool,
) -> EncoderProjectionVerification:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if CPU_EXECUTION_PROVIDER not in available:
        raise SystemExit(f"{CPU_EXECUTION_PROVIDER} is required but not available; available={sorted(available)}")
    if provider not in available:
        raise SystemExit(f"{provider} is required but not available; available={sorted(available)}")

    inputs, weights = deterministic_projection_inputs(a_shape, b_shape)
    create_dynamic_projection_model(model_path, a_shape, weights)
    cpu_output, cpu_session_providers, _ = run_session(model_path, [CPU_EXECUTION_PROVIDER], inputs)
    provider_output, provider_session_providers, kernel_providers = run_session(
        model_path,
        [provider, CPU_EXECUTION_PROVIDER] if provider != CPU_EXECUTION_PROVIDER else [CPU_EXECUTION_PROVIDER],
        inputs,
        profile=True,
    )

    np.testing.assert_allclose(provider_output, cpu_output, rtol=rtol, atol=atol)
    max_abs_error = float(np.max(np.abs(provider_output - cpu_output)))
    provider_kernel_observed = provider in kernel_providers
    if require_provider_kernel and provider != CPU_EXECUTION_PROVIDER and not provider_kernel_observed:
        raise SystemExit(
            f"Encoder projection MatMul did not execute on {provider}; "
            f"observed kernel providers={kernel_providers or 'none'}"
        )

    return EncoderProjectionVerification(
        provider=provider,
        model_path=model_path,
        a_shape=a_shape,
        b_shape=b_shape,
        max_abs_error=max_abs_error,
        cpu_session_providers=cpu_session_providers,
        provider_session_providers=provider_session_providers,
        kernel_providers=kernel_providers,
        provider_kernel_observed=provider_kernel_observed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default=VULKAN_EXECUTION_PROVIDER)
    parser.add_argument("--a-shape", type=parse_shape, default=(1, 32, 1024))
    parser.add_argument("--b-shape", type=parse_shape, default=(1024, 1024))
    parser.add_argument("--model-out", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--allow-cpu-kernel", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    validate_projection_shapes(args.a_shape, args.b_shape)
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = args.model_out or (Path(tmpdir) / "dynamic_encoder_projection.onnx")
        result = verify_projection(
            provider=args.provider,
            model_path=model_path,
            a_shape=args.a_shape,
            b_shape=args.b_shape,
            rtol=args.rtol,
            atol=args.atol,
            require_provider_kernel=not args.allow_cpu_kernel,
        )

    details: dict[str, Any] = asdict(result)
    details["model_path"] = str(result.model_path)
    if args.json:
        print(json.dumps(details, indent=2))
        return

    print(f"provider: {result.provider}")
    print(f"shape: {result.a_shape} x {result.b_shape}")
    print(f"max_abs_error: {result.max_abs_error:.8g}")
    print(f"CPU session providers: {', '.join(result.cpu_session_providers)}")
    print(f"provider session providers: {', '.join(result.provider_session_providers)}")
    print(f"MatMul kernel providers: {', '.join(result.kernel_providers) if result.kernel_providers else 'none'}")


if __name__ == "__main__":
    main()
