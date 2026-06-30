#!/usr/bin/env python
"""Build and verify a narrow fp32 ONNX MatMul model for Vulkan EP work.

The harness compares CPUExecutionProvider output against a requested provider and
can require ONNX Runtime profiling evidence that the MatMul kernel actually ran
on that provider. It is intentionally focused on one encoder-representative fp32
projection shape before wider Vulkan partitioning is attempted.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"
VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"

# Representative of Parakeet encoder projection MatMul work: the audit records
# fp32 encoder tensors with 1024 channel width and 289 MatMul nodes. Keep batch
# and frame counts modest so the harness is quick while preserving the 1024x1024
# projection dimension targeted by the first Vulkan kernel task.
REPRESENTATIVE_SHAPES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "parakeet-encoder-1024-projection": ((1, 32, 1024), (1024, 1024)),
    "tiny": ((2, 3), (3, 4)),
}


@dataclass(frozen=True)
class MatMulVerification:
    provider: str
    model_path: Path
    shape_name: str
    a_shape: tuple[int, ...]
    b_shape: tuple[int, ...]
    max_abs_error: float
    cpu_session_providers: tuple[str, ...]
    provider_session_providers: tuple[str, ...]
    kernel_providers: tuple[str, ...]
    provider_kernel_observed: bool


def parse_shape(value: str) -> tuple[int, ...]:
    """Parse a comma-separated positive integer tensor shape."""

    try:
        shape = tuple(int(part) for part in value.split(",") if part)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid shape {value!r}; expected comma-separated integers") from exc
    if not shape or any(dim <= 0 for dim in shape):
        raise argparse.ArgumentTypeError(f"invalid shape {value!r}; all dimensions must be positive")
    return shape


def resolve_shapes(
    shape_name: str, a_shape: tuple[int, ...] | None, b_shape: tuple[int, ...] | None
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if (a_shape is None) != (b_shape is None):
        raise SystemExit("--a-shape and --b-shape must be provided together")
    if a_shape is not None and b_shape is not None:
        validate_matmul_shapes(a_shape, b_shape)
        return a_shape, b_shape
    try:
        return REPRESENTATIVE_SHAPES[shape_name]
    except KeyError as exc:
        raise SystemExit(
            f"unknown shape preset {shape_name!r}; available={', '.join(sorted(REPRESENTATIVE_SHAPES))}"
        ) from exc


def validate_matmul_shapes(a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> None:
    """Validate the subset of MatMul shapes used by this harness."""

    if len(a_shape) < 2 or len(b_shape) < 2:
        raise SystemExit("MatMul inputs must both have rank >= 2")
    if a_shape[-1] != b_shape[-2]:
        raise SystemExit(f"incompatible MatMul shapes: {a_shape} x {b_shape}")


def create_matmul_model(path: Path, a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> None:
    """Create a simple fp32 ONNX MatMul model at *path*."""

    import onnx
    from onnx import TensorProto, helper

    validate_matmul_shapes(a_shape, b_shape)
    # NumPy matmul captures ONNX MatMul's broadcasted batch semantics for these
    # concrete shape presets and custom validation inputs.
    out_shape = tuple(np.matmul(np.zeros(a_shape, dtype=np.float32), np.zeros(b_shape, dtype=np.float32)).shape)

    graph = helper.make_graph(
        nodes=[helper.make_node("MatMul", ["a", "b"], ["y"], name="MatMul_fp32")],
        name="parakeet_vulkan_matmul_verification",
        inputs=[
            helper.make_tensor_value_info("a", TensorProto.FLOAT, list(a_shape)),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, list(b_shape)),
        ],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, list(out_shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    # Keep the IR version conservative for the project's ONNX Runtime 1.26 pin.
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def deterministic_inputs(a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Return deterministic non-trivial fp32 MatMul inputs."""

    rng = np.random.default_rng(20260601)
    return {
        "a": rng.normal(loc=0.0, scale=0.2, size=a_shape).astype(np.float32),
        "b": rng.normal(loc=0.0, scale=0.2, size=b_shape).astype(np.float32),
    }


def extract_kernel_providers(profile_path: Path) -> tuple[str, ...]:
    """Extract provider names for MatMul kernel events from an ORT profile."""

    if not profile_path.exists():
        return ()
    events = json.loads(profile_path.read_text())
    providers: list[str] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        name = str(event.get("name", ""))
        if "MatMul" not in name or "kernel_time" not in name:
            continue
        args = event.get("args", {})
        if isinstance(args, dict):
            provider = args.get("provider")
            if isinstance(provider, str):
                providers.append(provider)
    return tuple(providers)


def run_session(
    model_path: Path, providers: list[str], inputs: dict[str, np.ndarray], *, profile: bool = False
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


def verify_matmul(
    *,
    provider: str,
    model_path: Path,
    shape_name: str,
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
    rtol: float,
    atol: float,
    require_provider_kernel: bool,
) -> MatMulVerification:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if CPU_EXECUTION_PROVIDER not in available:
        raise SystemExit(f"{CPU_EXECUTION_PROVIDER} is required but not available; available={sorted(available)}")
    if provider not in available:
        raise SystemExit(f"{provider} is required but not available; available={sorted(available)}")

    inputs = deterministic_inputs(a_shape, b_shape)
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
            f"MatMul did not execute on {provider}; observed kernel providers={kernel_providers or 'none'}"
        )

    return MatMulVerification(
        provider=provider,
        model_path=model_path,
        shape_name=shape_name,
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
    parser.add_argument("--provider", default=VULKAN_EXECUTION_PROVIDER, help="Provider to compare against CPU")
    parser.add_argument(
        "--shape-name",
        default="parakeet-encoder-1024-projection",
        help="Representative shape preset to use when custom shapes are not provided",
    )
    parser.add_argument("--a-shape", type=parse_shape, help="Custom left input shape, e.g. 1,32,1024")
    parser.add_argument("--b-shape", type=parse_shape, help="Custom right input shape, e.g. 1024,1024")
    parser.add_argument("--model-out", type=Path, help="Optional path for the generated ONNX model")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument(
        "--allow-cpu-kernel",
        action="store_true",
        help="Allow provider sessions that keep MatMul on CPU; useful before the Vulkan kernel lands",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable details")
    args = parser.parse_args()

    a_shape, b_shape = resolve_shapes(args.shape_name, args.a_shape, args.b_shape)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = args.model_out or (Path(tmpdir) / "matmul_fp32.onnx")
        create_matmul_model(model_path, a_shape, b_shape)
        result = verify_matmul(
            provider=args.provider,
            model_path=model_path,
            shape_name=args.shape_name,
            a_shape=a_shape,
            b_shape=b_shape,
            rtol=args.rtol,
            atol=args.atol,
            require_provider_kernel=not args.allow_cpu_kernel,
        )

    details: dict[str, Any] = {
        "provider": result.provider,
        "shape_name": result.shape_name,
        "a_shape": result.a_shape,
        "b_shape": result.b_shape,
        "max_abs_error": result.max_abs_error,
        "cpu_session_providers": result.cpu_session_providers,
        "provider_session_providers": result.provider_session_providers,
        "kernel_providers": result.kernel_providers,
        "provider_kernel_observed": result.provider_kernel_observed,
    }
    if args.json:
        print(json.dumps(details, indent=2))
        return

    print(f"provider: {result.provider}")
    print(f"shape: {result.shape_name} {result.a_shape} x {result.b_shape}")
    print(f"max_abs_error: {result.max_abs_error:.8g}")
    print(f"CPU session providers: {', '.join(result.cpu_session_providers)}")
    print(f"provider session providers: {', '.join(result.provider_session_providers)}")
    print(
        f"MatMul kernel providers: {', '.join(result.kernel_providers) if result.kernel_providers else 'none observed'}"
    )


if __name__ == "__main__":
    main()
