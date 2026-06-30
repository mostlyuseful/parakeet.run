#!/usr/bin/env python
"""Verify synthetic audited attention-layout fusion patterns.

This harness creates tiny ONNX graphs for the three audited runtime shape families
from `docs/vulkan-reshape-transpose-shapes.md` and compares a CPU reference
`Reshape -> Transpose -> MatMul` path against the rewritten
`com.microsoft::VulkanProjectionAttentionMatMul` path.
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


@dataclass(frozen=True)
class AttentionLayoutCase:
    name: str
    reshape_dims: tuple[int, int, int, int]
    perm: tuple[int, int, int, int]
    lhs_shape: tuple[int, int, int, int]
    expected_output_shape: tuple[int, int, int, int]
    with_shape_consumer: bool


AUDITED_CASES: dict[str, AttentionLayoutCase] = {
    "qk-4": AttentionLayoutCase(
        name="qk-4",
        reshape_dims=(1, 4, 8, 128),
        perm=(0, 2, 3, 1),
        lhs_shape=(1, 8, 4, 128),
        expected_output_shape=(1, 8, 4, 4),
        with_shape_consumer=False,
    ),
    "qk-7": AttentionLayoutCase(
        name="qk-7",
        reshape_dims=(1, 7, 8, 128),
        perm=(0, 2, 3, 1),
        lhs_shape=(1, 8, 4, 128),
        expected_output_shape=(1, 8, 4, 7),
        with_shape_consumer=False,
    ),
    "value-128": AttentionLayoutCase(
        name="value-128",
        reshape_dims=(1, 4, 8, 128),
        perm=(0, 2, 1, 3),
        lhs_shape=(1, 8, 4, 4),
        expected_output_shape=(1, 8, 4, 128),
        with_shape_consumer=True,
    ),
}


@dataclass(frozen=True)
class AttentionLayoutVerification:
    case: str
    provider: str
    reshape_dims: tuple[int, int, int, int]
    perm: tuple[int, int, int, int]
    lhs_shape: tuple[int, int, int, int]
    expected_output_shape: tuple[int, int, int, int]
    with_shape_consumer: bool
    cpu_session_providers: tuple[str, ...]
    provider_session_providers: tuple[str, ...]
    fused_kernel_providers: tuple[str, ...]
    provider_fused_kernel_observed: bool
    max_abs_error: float
    shape_exact_match: bool


def _transposed_shape(case: AttentionLayoutCase) -> tuple[int, int, int, int]:
    return tuple(case.reshape_dims[index] for index in case.perm)


def _shape_vector(case: AttentionLayoutCase) -> np.ndarray:
    return np.asarray(case.reshape_dims, dtype=np.int64)


def _deterministic_inputs(case: AttentionLayoutCase) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(20260603)
    projection_input = rng.normal(loc=0.0, scale=0.2, size=(case.reshape_dims[0], case.reshape_dims[1], 1024)).astype(
        np.float32
    )
    lhs = rng.normal(loc=0.0, scale=0.2, size=case.lhs_shape).astype(np.float32)
    weights = rng.normal(loc=0.0, scale=0.2, size=(1024, 1024)).astype(np.float32)
    return {
        "projection_input": projection_input,
        "lhs": lhs,
        "shape": _shape_vector(case),
    }, weights


def _create_reference_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    outputs = [helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, list(case.expected_output_shape))]
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node("Reshape", ["projection_output", "shape"], ["reshape_out"], name="ProjectionReshape"),
        helper.make_node(
            "Transpose", ["reshape_out"], ["transpose_out"], name="ProjectionTranspose", perm=list(case.perm)
        ),
    ]
    if case.with_shape_consumer:
        outputs.append(helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4]))
        nodes.extend(
            [
                helper.make_node("Shape", ["transpose_out"], ["transpose_shape"], name="TransposeShapeConsumer"),
                helper.make_node("Identity", ["transpose_shape"], ["shape_out"], name="ShapeSink"),
            ]
        )
    nodes.append(helper.make_node("MatMul", ["lhs", "transpose_out"], ["attn_out"], name="AttentionMatMul"))

    graph = helper.make_graph(
        nodes,
        f"attention_layout_reference_{case.name}",
        [
            helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
            helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
            helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
        ],
        outputs,
        initializer=[numpy_helper.from_array(weights, name="projection_weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _create_fused_model(path: Path, case: AttentionLayoutCase, weights: np.ndarray) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    outputs = [helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, list(case.expected_output_shape))]
    nodes = [
        helper.make_node(
            "MatMul", ["projection_input", "projection_weight"], ["projection_output"], name="ProjectionMatMul"
        ),
        helper.make_node(
            "VulkanProjectionAttentionMatMul",
            ["lhs", "projection_output", "shape"],
            ["attn_out", "transpose_shape"],
            name="VulkanProjectionAttentionMatMul",
            domain="com.microsoft",
            perm=list(case.perm),
        ),
    ]
    if case.with_shape_consumer:
        outputs.append(helper.make_tensor_value_info("shape_out", TensorProto.INT64, [4]))
        nodes.append(helper.make_node("Identity", ["transpose_shape"], ["shape_out"], name="ShapeSink"))

    graph = helper.make_graph(
        nodes,
        f"attention_layout_fused_{case.name}",
        [
            helper.make_tensor_value_info("projection_input", TensorProto.FLOAT, [*case.reshape_dims[:2], 1024]),
            helper.make_tensor_value_info("lhs", TensorProto.FLOAT, list(case.lhs_shape)),
            helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
        ],
        outputs,
        initializer=[numpy_helper.from_array(weights, name="projection_weight")],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _run_session(
    model_path: Path,
    providers: list[str],
    inputs: dict[str, np.ndarray],
    *,
    profile: bool,
) -> tuple[list[np.ndarray], tuple[str, ...], tuple[str, ...]]:
    import onnxruntime as ort

    session_options = ort.SessionOptions()
    session_options.enable_profiling = profile
    session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
    outputs = session.run(None, inputs)
    fused_providers: tuple[str, ...] = ()
    if profile:
        profile_path = Path(session.end_profiling())
        fused_providers = extract_profile_kernel_providers(profile_path, {"VulkanProjectionAttentionMatMul"})
        profile_path.unlink(missing_ok=True)
    return outputs, tuple(session.get_providers()), fused_providers


def verify_attention_layout_case(
    *,
    case: AttentionLayoutCase,
    provider: str,
    rtol: float,
    atol: float,
    require_provider_fused: bool,
) -> AttentionLayoutVerification:
    ensure_provider_available(provider)

    inputs, weights = _deterministic_inputs(case)
    with tempfile.TemporaryDirectory(prefix=f"vk-attn-layout-{case.name}-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        reference_model_path = tmp_path / "reference.onnx"
        fused_model_path = tmp_path / "fused.onnx"
        _create_reference_model(reference_model_path, case, weights)
        _create_fused_model(fused_model_path, case, weights)

        cpu_outputs, cpu_session_providers, _ = _run_session(
            reference_model_path, [CPU_EXECUTION_PROVIDER], inputs, profile=False
        )
        provider_outputs, provider_session_providers, fused_kernel_providers = _run_session(
            fused_model_path,
            session_providers_for(provider),
            inputs,
            profile=True,
        )

    if not np.allclose(cpu_outputs[0], provider_outputs[0], rtol=rtol, atol=atol):
        max_abs_error = float(np.max(np.abs(cpu_outputs[0] - provider_outputs[0])))
        raise SystemExit(f"{case.name}: attention output mismatch (max_abs_error={max_abs_error})")

    shape_exact_match = True
    if case.with_shape_consumer:
        shape_exact_match = np.array_equal(cpu_outputs[1], provider_outputs[1])
        if not shape_exact_match:
            raise SystemExit(
                f"{case.name}: shape output mismatch cpu={cpu_outputs[1].tolist()} "
                f"provider={provider_outputs[1].tolist()}"
            )

    provider_fused_kernel_observed = provider in fused_kernel_providers
    if require_provider_fused and not provider_fused_kernel_observed:
        raise SystemExit(
            f"{case.name}: expected VulkanProjectionAttentionMatMul on {provider}, "
            f"observed providers={list(fused_kernel_providers)}"
        )

    return AttentionLayoutVerification(
        case=case.name,
        provider=provider,
        reshape_dims=case.reshape_dims,
        perm=case.perm,
        lhs_shape=case.lhs_shape,
        expected_output_shape=case.expected_output_shape,
        with_shape_consumer=case.with_shape_consumer,
        cpu_session_providers=cpu_session_providers,
        provider_session_providers=provider_session_providers,
        fused_kernel_providers=fused_kernel_providers,
        provider_fused_kernel_observed=provider_fused_kernel_observed,
        max_abs_error=float(np.max(np.abs(cpu_outputs[0] - provider_outputs[0]))),
        shape_exact_match=shape_exact_match,
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=[*sorted(AUDITED_CASES), "all"],
        default="all",
        help="audited synthetic attention-layout case to verify",
    )
    parser.add_argument("--provider", default=VULKAN_EXECUTION_PROVIDER)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--json-out", type=Path, help="optional path to write machine-readable JSON")
    parser.add_argument(
        "--no-require-provider-fused",
        action="store_true",
        help="allow fused custom op profiling evidence to be absent",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    case_names = sorted(AUDITED_CASES) if args.case == "all" else [args.case]
    reports = [
        asdict(
            verify_attention_layout_case(
                case=AUDITED_CASES[case_name],
                provider=args.provider,
                rtol=args.rtol,
                atol=args.atol,
                require_provider_fused=not args.no_require_provider_fused,
            )
        )
        for case_name in case_names
    ]
    payload = {"provider": args.provider, "cases": reports}
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=_json_default))
    else:
        for report in reports:
            print(
                f"{report['case']}: max_abs_error={report['max_abs_error']:.6g} "
                f"shape_exact_match={report['shape_exact_match']} "
                f"provider_fused_kernel_observed={report['provider_fused_kernel_observed']}"
            )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
