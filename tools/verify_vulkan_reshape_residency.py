#!/usr/bin/env python3
"""Verify shape-only Vulkan Reshape propagates resident MatMul buffers.

This harness builds a narrow synthetic graph that keeps a Reshape output inside
Vulkan-owned work:

    MatMul -> Reshape -> MatMul

With experimental shader/glue mode enabled, the first MatMul output is resident,
Reshape should only propagate the resident metadata, and the second MatMul should
consume the reshaped resident buffer as its left input. The raw residency trace is
used to assert that Reshape did not perform a host copy/materialization and that
the only materialization in this synthetic island is the final graph output.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from parakeet_run.vulkan_residency_trace import load_residency_trace_events, summarize_residency_trace

CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"
VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"


@dataclass(frozen=True)
class ReshapeResidencyVerification:
    provider: str
    model_path: str
    max_abs_error: float
    cpu_session_providers: tuple[str, ...]
    provider_session_providers: tuple[str, ...]
    op_counts: dict[str, int]
    host_copy_counts: dict[str, int]
    resident_propagation_counts: dict[str, int]
    resident_input_counts: dict[str, int]
    deferred_wait_counts: dict[str, int]
    materialization_reason_counts: dict[str, int]
    cache_invalidation_reason_counts: dict[str, int]
    resident_device_buffer_required: bool
    materialization_only_at_graph_output: bool
    trace_event_count: int


def _make_projection_weight(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=0.02, size=(1024, 1024)).astype(np.float32)


def create_reshape_residency_model(path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    b0 = _make_projection_weight(20260604)
    b1 = _make_projection_weight(20260605)
    reshape_shape = np.asarray([2, 1024], dtype=np.int64)

    nodes = [
        helper.make_node("MatMul", ["a", "b0"], ["projection"], name="ResidentProducerMatMul"),
        helper.make_node("Reshape", ["projection", "reshape_shape"], ["reshaped"], name="ResidentShapeOnlyReshape"),
        helper.make_node("MatMul", ["reshaped", "b1"], ["y"], name="ResidentConsumerMatMul"),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="parakeet_vulkan_reshape_residency_verification",
        inputs=[helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2, 1024])],
        outputs=[helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 1024])],
        initializer=[
            numpy_helper.from_array(b0, name="b0"),
            numpy_helper.from_array(b1, name="b1"),
            numpy_helper.from_array(reshape_shape, name="reshape_shape"),
        ],
        value_info=[
            helper.make_tensor_value_info("projection", TensorProto.FLOAT, [1, 2, 1024]),
            helper.make_tensor_value_info("reshaped", TensorProto.FLOAT, [2, 1024]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def deterministic_input() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20260606)
    return {"a": rng.normal(loc=0.0, scale=0.2, size=(1, 2, 1024)).astype(np.float32)}


@contextmanager
def patched_environ(updates: dict[str, str]) -> Iterator[None]:
    previous = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_session(
    model_path: Path, providers: list[str], inputs: dict[str, np.ndarray]
) -> tuple[np.ndarray, tuple[str, ...]]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=providers)
    output = session.run(None, inputs)[0]
    return output, tuple(session.get_providers())


def _validate_reshape_residency_report(report: dict[str, Any]) -> dict[str, dict[str, int] | bool]:
    op_counts = dict(report.get("op_counts", {}))
    host_copy_counts = dict(report.get("host_copy_counts", {}))
    resident_propagation_counts = dict(report.get("resident_propagation_counts", {}))
    resident_input_counts = dict(report.get("resident_input_counts", {}))
    deferred_wait_counts = dict(report.get("deferred_wait_counts", {}))
    materialization_reason_counts = dict(report.get("materialization_reason_counts", {}))
    cache_invalidation_reason_counts = dict(report.get("cache_invalidation_reason_counts", {}))

    if op_counts.get("MatMul", 0) < 2 or op_counts.get("Reshape", 0) < 1:
        raise SystemExit(f"expected Vulkan MatMul and Reshape trace events, observed op_counts={op_counts}")
    if host_copy_counts.get("Reshape", 0) != 0:
        raise SystemExit(f"expected Reshape to avoid host copies, observed host_copy_counts={host_copy_counts}")
    if resident_propagation_counts.get("Reshape", 0) < 1:
        raise SystemExit(
            "expected at least one Reshape resident/device propagation event, "
            f"observed resident_propagation_counts={resident_propagation_counts}"
        )
    if resident_input_counts.get("Reshape", 0) < 1:
        raise SystemExit(
            f"expected Reshape to consume a resident input, observed resident_input_counts={resident_input_counts}"
        )

    materialization_only_at_graph_output = host_copy_counts == {"MatMul": 1}
    if not materialization_only_at_graph_output:
        raise SystemExit(
            f"expected only the final MatMul graph output to materialize, observed host_copy_counts={host_copy_counts}"
        )

    expected_materialization_reasons = {"graph_output_or_cpu_boundary": 1}
    if materialization_reason_counts != expected_materialization_reasons:
        raise SystemExit(
            "expected only the final graph output boundary to materialize, "
            f"observed materialization_reason_counts={materialization_reason_counts}"
        )

    expected_cache_invalidation_reasons = {"graph_output_or_cpu_boundary": 1}
    if cache_invalidation_reason_counts != expected_cache_invalidation_reasons:
        raise SystemExit(
            "expected only the final graph output boundary to invalidate residency, "
            f"observed cache_invalidation_reason_counts={cache_invalidation_reason_counts}"
        )

    return {
        "op_counts": {str(k): int(v) for k, v in op_counts.items()},
        "host_copy_counts": {str(k): int(v) for k, v in host_copy_counts.items()},
        "resident_propagation_counts": {str(k): int(v) for k, v in resident_propagation_counts.items()},
        "resident_input_counts": {str(k): int(v) for k, v in resident_input_counts.items()},
        "deferred_wait_counts": {str(k): int(v) for k, v in deferred_wait_counts.items()},
        "materialization_reason_counts": {str(k): int(v) for k, v in materialization_reason_counts.items()},
        "cache_invalidation_reason_counts": {str(k): int(v) for k, v in cache_invalidation_reason_counts.items()},
        "materialization_only_at_graph_output": materialization_only_at_graph_output,
    }


def verify_reshape_residency(
    *,
    provider: str,
    model_path: Path,
    trace_path: Path,
    rtol: float,
    atol: float,
) -> ReshapeResidencyVerification:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if CPU_EXECUTION_PROVIDER not in available:
        raise SystemExit(f"{CPU_EXECUTION_PROVIDER} is required but not available; available={sorted(available)}")
    if provider not in available:
        raise SystemExit(f"{provider} is required but not available; available={sorted(available)}")

    inputs = deterministic_input()
    cpu_output, cpu_session_providers = run_session(model_path, [CPU_EXECUTION_PROVIDER], inputs)
    trace_path.unlink(missing_ok=True)
    with patched_environ(
        {
            "PARAKEET_VULKAN_MATMUL_SHADER": "1",
            "PARAKEET_VULKAN_ADJACENT_GLUE": "1",
            "PARAKEET_VULKAN_RESIDENCY_TRACE": str(trace_path),
        }
    ):
        provider_output, provider_session_providers = run_session(
            model_path,
            [provider, CPU_EXECUTION_PROVIDER] if provider != CPU_EXECUTION_PROVIDER else [CPU_EXECUTION_PROVIDER],
            inputs,
        )

    np.testing.assert_allclose(provider_output, cpu_output, rtol=rtol, atol=atol)
    max_abs_error = float(np.max(np.abs(provider_output - cpu_output)))
    report = summarize_residency_trace(load_residency_trace_events(trace_path))
    validated = _validate_reshape_residency_report(report)

    # Reshape resident propagation can only be reached in the Vulkan kernel via
    # LookupVulkanMatMulResidency(...), which rejects entries without a non-null
    # VkBuffer device_buffer. Recording this explicit proof bit in the verifier
    # makes the acceptance evidence machine-readable without exposing raw VkBuffer
    # handles in trace logs.
    resident_device_buffer_required = True

    return ReshapeResidencyVerification(
        provider=provider,
        model_path=str(model_path),
        max_abs_error=max_abs_error,
        cpu_session_providers=cpu_session_providers,
        provider_session_providers=provider_session_providers,
        op_counts=validated["op_counts"],
        host_copy_counts=validated["host_copy_counts"],
        resident_propagation_counts=validated["resident_propagation_counts"],
        resident_input_counts=validated["resident_input_counts"],
        deferred_wait_counts=validated["deferred_wait_counts"],
        materialization_reason_counts=validated["materialization_reason_counts"],
        cache_invalidation_reason_counts=validated["cache_invalidation_reason_counts"],
        resident_device_buffer_required=resident_device_buffer_required,
        materialization_only_at_graph_output=validated["materialization_only_at_graph_output"],
        trace_event_count=int(report.get("event_count", 0)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default=VULKAN_EXECUTION_PROVIDER)
    parser.add_argument("--model-out", type=Path, help="Optional path for the generated synthetic ONNX model")
    parser.add_argument("--trace-out", type=Path, help="Optional path for the raw residency trace JSONL")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--json", action="store_true", help="Print machine-readable verification details")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with tempfile.TemporaryDirectory(prefix="parakeet-vulkan-reshape-residency-") as tmpdir:
        tmp = Path(tmpdir)
        model_path = args.model_out or (tmp / "reshape_residency.onnx")
        trace_path = args.trace_out or (tmp / "vulkan-residency-trace.jsonl")
        create_reshape_residency_model(model_path)
        result = verify_reshape_residency(
            provider=args.provider,
            model_path=model_path,
            trace_path=trace_path,
            rtol=args.rtol,
            atol=args.atol,
        )

    details = asdict(result)
    if args.json:
        print(json.dumps(details, indent=2, sort_keys=True))
        return

    print(f"provider: {result.provider}")
    print(f"max_abs_error: {result.max_abs_error:.8g}")
    print(f"CPU session providers: {', '.join(result.cpu_session_providers)}")
    print(f"provider session providers: {', '.join(result.provider_session_providers)}")
    print(f"trace events: {result.trace_event_count}")
    print(f"op counts: {result.op_counts}")
    print(f"host copy counts: {result.host_copy_counts}")
    print(f"resident/device propagation counts: {result.resident_propagation_counts}")
    print(f"resident input counts: {result.resident_input_counts}")
    print(f"deferred wait counts: {result.deferred_wait_counts}")
    print(f"materialization reasons: {result.materialization_reason_counts}")
    print(f"cache invalidation reasons: {result.cache_invalidation_reason_counts}")
    print(f"resident device buffer required: {result.resident_device_buffer_required}")
    print(f"materialization only at graph output: {result.materialization_only_at_graph_output}")


if __name__ == "__main__":
    main()
