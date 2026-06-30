#!/usr/bin/env python
"""Audit fp32 Parakeet encoder MatMul nodes for the next Vulkan partition.

The Vulkan EP can execute a narrow fp32 MatMul shape family. The real Parakeet
encoder has dynamic batch/time axes, so this audit distinguishes nodes claimable
by the original static gate from high-value initializer-backed projection
MatMuls covered by the dynamic-left capability increment.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto

SUPPORTED_RHS_WIDTHS = {1024, 4096}


@dataclass(frozen=True)
class MatMulCandidate:
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    left_shape: tuple[int | str, ...] | None
    right_shape: tuple[int, ...] | None
    right_initializer: bool
    right_dtype: str | None
    current_static_claimable: bool
    dynamic_projection_candidate: bool
    projection_kind: str
    consumer_ops: tuple[str, ...]


@dataclass(frozen=True)
class EncoderPartitionAudit:
    model_path: str
    total_nodes: int
    total_matmul_nodes: int
    initializer_backed_matmul_nodes: int
    current_static_claimable_matmul_nodes: int
    dynamic_projection_candidate_nodes: int
    vulkan_projection_capability_nodes: int
    rhs_shape_counts: dict[str, int]
    projection_kind_counts: dict[str, int]
    consumer_op_counts: dict[str, int]
    recommended_next_partition: str
    candidates: tuple[MatMulCandidate, ...]


def _shape_from_value_info(value_info: onnx.ValueInfoProto) -> tuple[int | str, ...] | None:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None

    dims: list[int | str] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(dim.dim_value)
        elif dim.HasField("dim_param"):
            dims.append(dim.dim_param)
        else:
            dims.append("?")
    return tuple(dims)


def _dtype_name(dtype: int | None) -> str | None:
    if dtype is None:
        return None
    try:
        return TensorProto.DataType.Name(dtype)
    except ValueError:
        return str(dtype)


def _projection_kind(node_name: str) -> str:
    parts = [part for part in node_name.split("/") if part]
    if len(parts) >= 3 and parts[-1] == "MatMul":
        return "/".join(parts[-3:-1])
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return node_name or "<unnamed>"


def _all_positive_ints(shape: tuple[int | str, ...] | None) -> bool:
    return shape is not None and all(isinstance(dim, int) and dim > 0 for dim in shape)


def _current_static_matmul_supported(
    left_shape: tuple[int | str, ...] | None,
    right_shape: tuple[int, ...] | None,
    right_dtype: str | None,
) -> bool:
    """Mirror the currently registered Vulkan MatMul shape gate at audit level."""

    if right_dtype != "FLOAT" or right_shape is None or len(right_shape) != 2:
        return False
    if not _all_positive_ints(left_shape):
        return False
    assert left_shape is not None
    if len(left_shape) not in {2, 3}:
        return False
    return int(left_shape[-1]) == right_shape[0]


def audit_encoder_model(model_path: Path, *, include_candidates: bool = True) -> EncoderPartitionAudit:
    model = onnx.load(str(model_path), load_external_data=False)

    initializer_shapes: dict[str, tuple[int, ...]] = {
        init.name: tuple(int(dim) for dim in init.dims) for init in model.graph.initializer
    }
    initializer_dtypes: dict[str, str] = {
        init.name: _dtype_name(init.data_type) or "UNKNOWN" for init in model.graph.initializer
    }
    value_shapes: dict[str, tuple[int | str, ...] | None] = {
        value.name: _shape_from_value_info(value)
        for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]
    }

    consumers: dict[str, list[str]] = defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            consumers[input_name].append(node.op_type)

    candidates: list[MatMulCandidate] = []
    rhs_shape_counter: Counter[str] = Counter()
    projection_kind_counter: Counter[str] = Counter()
    consumer_op_counter: Counter[str] = Counter()

    total_matmul = 0
    initializer_backed = 0
    static_claimable = 0
    dynamic_candidates = 0

    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        total_matmul += 1
        inputs = tuple(node.input)
        outputs = tuple(node.output)
        left_shape = value_shapes.get(inputs[0]) if inputs else None
        right_name = inputs[1] if len(inputs) > 1 else ""
        right_shape = initializer_shapes.get(right_name)
        right_dtype = initializer_dtypes.get(right_name)
        right_initializer = right_shape is not None
        if right_initializer:
            initializer_backed += 1
            rhs_shape_counter[str(list(right_shape))] += 1

        current_static_claimable = _current_static_matmul_supported(left_shape, right_shape, right_dtype)
        if current_static_claimable:
            static_claimable += 1

        dynamic_projection_candidate = (
            right_initializer
            and right_dtype == "FLOAT"
            and right_shape is not None
            and len(right_shape) == 2
            and right_shape[0] in SUPPORTED_RHS_WIDTHS
            and right_shape[1] in SUPPORTED_RHS_WIDTHS
            and not current_static_claimable
        )
        if dynamic_projection_candidate:
            dynamic_candidates += 1

        projection_kind = _projection_kind(node.name)
        consumer_ops = tuple(consumers.get(outputs[0], ())) if outputs else ()
        if right_initializer:
            projection_kind_counter[projection_kind] += 1
            consumer_op_counter.update(consumer_ops)

        if include_candidates:
            candidates.append(
                MatMulCandidate(
                    name=node.name,
                    inputs=inputs,
                    outputs=outputs,
                    left_shape=left_shape,
                    right_shape=right_shape,
                    right_initializer=right_initializer,
                    right_dtype=right_dtype,
                    current_static_claimable=current_static_claimable,
                    dynamic_projection_candidate=dynamic_projection_candidate,
                    projection_kind=projection_kind,
                    consumer_ops=consumer_ops,
                )
            )

    recommendation = (
        "Start encoder partitioning with initializer-backed fp32 projection MatMuls "
        "(1024x1024, 1024x4096, 4096x1024). The audited fp32 encoder has no "
        "static left-hand value_info shapes, so static-only MatMul capability "
        "does not claim real encoder nodes; the dynamic-left provider increment "
        "should claim these constant-RHS projections while dynamic attention "
        "MatMuls stay on CPU until adjacent Add/Mul/layout kernels are ready."
    )

    vulkan_projection_capability_nodes = static_claimable + dynamic_candidates

    return EncoderPartitionAudit(
        model_path=str(model_path),
        total_nodes=len(model.graph.node),
        total_matmul_nodes=total_matmul,
        initializer_backed_matmul_nodes=initializer_backed,
        current_static_claimable_matmul_nodes=static_claimable,
        dynamic_projection_candidate_nodes=dynamic_candidates,
        vulkan_projection_capability_nodes=vulkan_projection_capability_nodes,
        rhs_shape_counts=dict(sorted(rhs_shape_counter.items())),
        projection_kind_counts=dict(sorted(projection_kind_counter.items())),
        consumer_op_counts=dict(sorted(consumer_op_counter.items())),
        recommended_next_partition=recommendation,
        candidates=tuple(candidates),
    )


def _resolve_encoder_model(path: Path) -> Path:
    if path.is_dir():
        return path / "encoder-model.onnx"
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to encoder-model.onnx or the Parakeet ONNX model directory")
    parser.add_argument("--json-out", type=Path, help="Optional path to write the full JSON audit")
    parser.add_argument(
        "--no-candidates",
        action="store_true",
        help="Omit per-node candidate details from stdout/JSON for a shorter report",
    )
    args = parser.parse_args()

    model_path = _resolve_encoder_model(args.model)
    if not model_path.exists():
        raise SystemExit(f"encoder model not found: {model_path}")

    audit = audit_encoder_model(model_path, include_candidates=not args.no_candidates)
    payload: dict[str, Any] = asdict(audit)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")

    summary = {key: value for key, value in payload.items() if key != "candidates"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
