"""Verify rewritten Vulkan model dirs against CPU-expanded reference models."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.vulkan_rewrite_reference import prepare_cpu_reference_model_dir

try:
    import onnx
except ImportError:  # pragma: no cover
    onnx = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ExpandedReferenceParityReport:
    source_reference_model_path: Path
    rewritten_reference_model_path: Path
    input_names: tuple[str, ...]
    output_shapes: tuple[tuple[int, ...], ...]
    max_abs_errors: tuple[float, ...]


def _resolve_model_path(path: Path) -> Path:
    return path / "encoder-model.onnx" if path.is_dir() else path


def _resolve_dim_value(*, value_info_name: str, dim_index: int, dim: Any, batch: int, frames: int) -> int:
    if dim.HasField("dim_value") and int(dim.dim_value) > 0:
        return int(dim.dim_value)
    if dim.HasField("dim_param"):
        dim_param = str(dim.dim_param)
        lowered_name = value_info_name.lower()
        if dim_index == 0 or dim_param.endswith("_1") or "batch" in dim_param.lower():
            return batch
        if lowered_name == "audio_signal" and dim_index == 2:
            return frames
        if lowered_name == "length" and dim_index == 0:
            return batch
    raise RuntimeError(
        f"graph input {value_info_name!r} has unsupported symbolic/empty dim at index {dim_index}; "
        "pass a model with concrete shapes or extend the symbolic-dim mapping"
    )


def _concrete_shape(value_info: Any, *, batch: int, frames: int) -> tuple[int, ...]:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        raise RuntimeError(f"graph input {value_info.name!r} is missing tensor shape")
    return tuple(
        _resolve_dim_value(value_info_name=value_info.name, dim_index=index, dim=dim, batch=batch, frames=frames)
        for index, dim in enumerate(tensor_type.shape.dim)
    )


def _graph_inputs(model_path: Path, *, batch: int, frames: int) -> list[tuple[str, int, tuple[int, ...]]]:
    if onnx is None:
        raise RuntimeError("onnx is required to inspect model graph inputs")
    model = onnx.load(str(model_path), load_external_data=False)
    initializer_names = {initializer.name for initializer in model.graph.initializer}
    inputs: list[tuple[str, int, tuple[int, ...]]] = []
    for value_info in model.graph.input:
        if value_info.name in initializer_names:
            continue
        tensor_type = value_info.type.tensor_type
        if not tensor_type.HasField("elem_type"):
            raise RuntimeError(f"graph input {value_info.name!r} is missing tensor element type")
        inputs.append(
            (value_info.name, int(tensor_type.elem_type), _concrete_shape(value_info, batch=batch, frames=frames))
        )
    return inputs


def create_deterministic_reference_inputs(
    model_path: Path,
    *,
    seed: int = 20260607,
    batch: int = 1,
    frames: int = 32,
) -> dict[str, np.ndarray]:
    if onnx is None:
        raise RuntimeError("onnx is required to inspect model graph inputs")

    from onnx import TensorProto

    resolved_model_path = _resolve_model_path(model_path)
    specs = _graph_inputs(resolved_model_path, batch=batch, frames=frames)
    rng = np.random.default_rng(seed)
    inferred_sequence_length = 1
    for _name, elem_type, shape in specs:
        if elem_type == TensorProto.FLOAT and len(shape) >= 2:
            inferred_sequence_length = shape[-1]
            break

    feeds: dict[str, np.ndarray] = {}
    for name, elem_type, shape in specs:
        if elem_type == TensorProto.FLOAT:
            feeds[name] = rng.normal(loc=0.0, scale=0.2, size=shape).astype(np.float32)
            continue
        if elem_type == TensorProto.BOOL:
            pattern = (np.indices(shape).sum(axis=0) % 2) == 1
            feeds[name] = pattern.astype(bool)
            continue
        if elem_type == TensorProto.INT64:
            if name.lower() == "length" or name.lower().endswith("_length"):
                feeds[name] = np.full(shape, inferred_sequence_length, dtype=np.int64)
            else:
                feeds[name] = np.zeros(shape, dtype=np.int64)
            continue
        if elem_type == TensorProto.INT32:
            feeds[name] = np.zeros(shape, dtype=np.int32)
            continue
        raise RuntimeError(f"unsupported graph input type for expanded reference parity: {name} elem_type={elem_type}")
    return feeds


def _run_cpu_model(model_path: Path, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    return session.run(None, feeds)


def verify_expanded_reference_parity(
    source_model_dir: Path,
    rewritten_model_dir: Path,
    *,
    seed: int = 20260607,
    batch: int = 1,
    frames: int = 32,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> ExpandedReferenceParityReport:
    source_model_dir = source_model_dir.expanduser()
    rewritten_model_dir = rewritten_model_dir.expanduser()
    if not source_model_dir.is_dir():
        raise RuntimeError(f"source_model_dir must be a directory: {source_model_dir}")
    if not rewritten_model_dir.is_dir():
        raise RuntimeError(f"rewritten_model_dir must be a directory: {rewritten_model_dir}")

    with tempfile.TemporaryDirectory(prefix="vk-expanded-reference-parity-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        source_reference_dir = tmp_path / "source-reference"
        rewritten_reference_dir = tmp_path / "rewritten-reference"
        prepare_cpu_reference_model_dir(source_model_dir, source_reference_dir)
        prepare_cpu_reference_model_dir(rewritten_model_dir, rewritten_reference_dir)

        source_reference_model = _resolve_model_path(source_reference_dir)
        rewritten_reference_model = _resolve_model_path(rewritten_reference_dir)
        feeds = create_deterministic_reference_inputs(
            source_reference_model,
            seed=seed,
            batch=batch,
            frames=frames,
        )
        expected = _run_cpu_model(source_reference_model, feeds)
        actual = _run_cpu_model(rewritten_reference_model, feeds)
        if len(expected) != len(actual):
            raise RuntimeError(
                f"expanded reference output count mismatch: expected={len(expected)} actual={len(actual)}"
            )
        for expected_output, actual_output in zip(expected, actual, strict=True):
            np.testing.assert_allclose(actual_output, expected_output, rtol=rtol, atol=atol)
        max_abs_errors = tuple(
            float(np.max(np.abs(expected_output - actual_output)))
            for expected_output, actual_output in zip(expected, actual, strict=True)
        )
        return ExpandedReferenceParityReport(
            source_reference_model_path=source_reference_model,
            rewritten_reference_model_path=rewritten_reference_model,
            input_names=tuple(feeds.keys()),
            output_shapes=tuple(tuple(int(dim) for dim in output.shape) for output in actual),
            max_abs_errors=max_abs_errors,
        )
