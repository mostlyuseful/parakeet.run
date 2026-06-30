from __future__ import annotations

import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = ROOT / "cpp" / "nemotron_int4_encoder"
FIXTURE_TOOL_PATH = ROOT / "tools" / "export_nemotron_int4_block_slice_fixture.py"
FIXTURE_TOOL_SPEC = importlib.util.spec_from_file_location(
    "export_nemotron_int4_block_slice_fixture", FIXTURE_TOOL_PATH
)
export_nemotron_int4_block_slice_fixture = importlib.util.module_from_spec(FIXTURE_TOOL_SPEC)
sys.modules[FIXTURE_TOOL_SPEC.name] = export_nemotron_int4_block_slice_fixture
assert FIXTURE_TOOL_SPEC.loader is not None
FIXTURE_TOOL_SPEC.loader.exec_module(export_nemotron_int4_block_slice_fixture)


def _pack_int4(values: list[int]) -> bytes:
    assert len(values) % 2 == 0
    payload = bytearray()
    for low, high in zip(values[0::2], values[1::2], strict=True):
        payload.append((low & 0x0F) | ((high & 0x0F) << 4))
    return bytes(payload)


def _write_tiny_artifact(path: Path) -> None:
    (path / "steady" / "tensors").mkdir(parents=True)
    # Weight layout follows the exporter/ORT MatMulNBits convention used by the C++ primitive:
    # [N, blocks, block_size / 2], low nibble first within each packed byte.
    weight = _pack_int4([8, 9, 10, 11, 7, 8, 9, 10])
    scales = np.array([[1.0], [0.5]], dtype=np.float32)
    zero_points = np.array([[8], [8]], dtype=np.uint8)
    (path / "steady" / "tensors" / "weight.bin").write_bytes(weight)
    (path / "steady" / "tensors" / "scales.bin").write_bytes(scales.tobytes(order="C"))
    (path / "steady" / "tensors" / "zero_points.bin").write_bytes(zero_points.tobytes(order="C"))
    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "tiny.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["output"],
                "node_count": 1,
                "initializer_count": 3,
                "matmul_nbits_count": 1,
                "execution_plan_version": 1,
                "nodes": [
                    {
                        "index": 0,
                        "name": "tiny/MatMul_Q4",
                        "op_type": "MatMulNBits",
                        "domain": "com.microsoft",
                        "inputs": ["input", "tiny.weight_Q4", "tiny.weight_scales", "tiny.weight_zero_points"],
                        "outputs": ["output"],
                        "attributes": {"bits": 4, "block_size": 4, "k": 4, "n": 2},
                    }
                ],
                "matmul_nbits": [
                    {
                        "node_name": "tiny/MatMul_Q4",
                        "input": "input",
                        "output": "output",
                        "weight": "tiny.weight_Q4",
                        "scales": "tiny.weight_scales",
                        "zero_points": "tiny.weight_zero_points",
                        "bits": 4,
                        "block_size": 4,
                        "axis": None,
                        "k": 4,
                        "n": 2,
                        "accuracy_level": 4,
                    }
                ],
                "tensors": [
                    {
                        "name": "tiny.weight_Q4",
                        "file": "steady/tensors/weight.bin",
                        "role": "matmul_nbits_weight_packed_int4",
                        "onnx_data_type": 2,
                        "onnx_data_type_name": "UINT8",
                        "numpy_dtype": "|u1",
                        "shape": [2, 1, 2],
                        "byte_size": len(weight),
                        "sha256": "unused",
                        "consumers": ["tiny/MatMul_Q4"],
                    },
                    {
                        "name": "tiny.weight_scales",
                        "file": "steady/tensors/scales.bin",
                        "role": "matmul_nbits_scales",
                        "onnx_data_type": 1,
                        "onnx_data_type_name": "FLOAT",
                        "numpy_dtype": "<f4",
                        "shape": [2, 1],
                        "byte_size": int(scales.nbytes),
                        "sha256": "unused",
                        "consumers": ["tiny/MatMul_Q4"],
                    },
                    {
                        "name": "tiny.weight_zero_points",
                        "file": "steady/tensors/zero_points.bin",
                        "role": "matmul_nbits_zero_points",
                        "onnx_data_type": 2,
                        "onnx_data_type_name": "UINT8",
                        "numpy_dtype": "|u1",
                        "shape": [2, 1],
                        "byte_size": int(zero_points.nbytes),
                        "sha256": "unused",
                        "consumers": ["tiny/MatMul_Q4"],
                    },
                ],
            }
        ],
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_rank4_softmax_artifact(path: Path) -> None:
    path.mkdir(parents=True)
    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "rank4-softmax.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["output"],
                "node_count": 1,
                "initializer_count": 0,
                "matmul_nbits_count": 0,
                "execution_plan_version": 1,
                "nodes": [
                    {
                        "index": 0,
                        "name": "softmax",
                        "op_type": "Softmax",
                        "domain": "",
                        "inputs": ["input"],
                        "outputs": ["output"],
                        "attributes": {"axis": -1},
                    }
                ],
                "matmul_nbits": [],
                "tensors": [],
            }
        ],
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _reference_linear(inputs: np.ndarray) -> np.ndarray:
    dequantized = np.array(
        [
            [0.0, -0.5],
            [1.0, 0.0],
            [2.0, 0.5],
            [3.0, 1.0],
        ],
        dtype=np.float32,
    )
    return inputs @ dequantized


def _packed_weight_from_dequant(weight: np.ndarray, *, scale: float = 0.5, zero_point: int = 8) -> bytes:
    # Convert [K, N] reference matrix into MatMulNBits artifact layout [N, 1, K/2].
    packed = bytearray()
    q = np.rint(weight / scale + zero_point).astype(np.uint8)
    for output_index in range(q.shape[1]):
        packed.extend(_pack_int4(q[:, output_index].tolist()))
    return bytes(packed)


def _tensor_record(
    name: str, file: str, role: str, shape: list[int], byte_size: int, dtype: str = "<f4"
) -> dict[str, object]:
    return {
        "name": name,
        "file": file,
        "role": role,
        "onnx_data_type": 1 if dtype == "<f4" else 2,
        "onnx_data_type_name": "FLOAT" if dtype == "<f4" else "UINT8",
        "numpy_dtype": dtype,
        "shape": shape,
        "byte_size": byte_size,
        "sha256": "unused",
        "consumers": [],
    }


def _write_ffn_artifact(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    layer_norm_weight = np.array([1.0, 1.5, -0.5, 0.75], dtype=np.float32)
    layer_norm_bias = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    linear1_weight = np.array(
        [
            [0.0, 1.0, -1.0, 0.5],
            [1.0, 0.5, 0.0, -0.5],
            [-1.0, 0.0, 1.0, 1.0],
            [0.5, -1.0, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    linear2_weight = np.array(
        [
            [0.5, -0.5, 1.0, 0.0],
            [0.0, 1.0, -1.0, 0.5],
            [1.0, 0.0, 0.5, -0.5],
            [-0.5, 0.5, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    scale = np.full((4, 1), 0.5, dtype=np.float32)
    zero_points = np.full((4, 1), 8, dtype=np.uint8)

    graphs = []
    for label in ("steady", "step0"):
        tensor_dir = path / label / "tensors"
        tensor_dir.mkdir(parents=True)
        files = {
            "ln_w": f"{label}/tensors/ln_weight.bin",
            "ln_b": f"{label}/tensors/ln_bias.bin",
            "w1": f"{label}/tensors/linear1_q4.bin",
            "s1": f"{label}/tensors/linear1_scales.bin",
            "z1": f"{label}/tensors/linear1_zero_points.bin",
            "w2": f"{label}/tensors/linear2_q4.bin",
            "s2": f"{label}/tensors/linear2_scales.bin",
            "z2": f"{label}/tensors/linear2_zero_points.bin",
            "constant_scale": f"{label}/tensors/residual_scale_constant.bin",
        }
        path.joinpath(files["ln_w"]).write_bytes(layer_norm_weight.tobytes(order="C"))
        path.joinpath(files["ln_b"]).write_bytes(layer_norm_bias.tobytes(order="C"))
        path.joinpath(files["w1"]).write_bytes(_packed_weight_from_dequant(linear1_weight))
        path.joinpath(files["s1"]).write_bytes(scale.tobytes(order="C"))
        path.joinpath(files["z1"]).write_bytes(zero_points.tobytes(order="C"))
        path.joinpath(files["w2"]).write_bytes(_packed_weight_from_dequant(linear2_weight))
        path.joinpath(files["s2"]).write_bytes(scale.tobytes(order="C"))
        path.joinpath(files["z2"]).write_bytes(zero_points.tobytes(order="C"))
        path.joinpath(files["constant_scale"]).write_bytes(np.array(0.5, dtype=np.float32).tobytes(order="C"))
        prefix = f"layers.0.{label}.feed_forward1"
        graphs.append(
            {
                "label": label,
                "source_model": "tiny.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["output"],
                "node_count": 8,
                "initializer_count": 8,
                "matmul_nbits_count": 2,
                "execution_plan_version": 1,
                "nodes": [
                    {
                        "index": 0,
                        "name": f"{prefix}/residual/Constant",
                        "op_type": "Constant",
                        "domain": "",
                        "inputs": [],
                        "outputs": ["residual_scale"],
                        "attributes": {"value": {"kind": "tensor", "tensor": f"{label}.residual_scale::value"}},
                    },
                    {
                        "index": 1,
                        "name": f"{prefix}/norm/LayerNormalization",
                        "op_type": "LayerNormalization",
                        "domain": "",
                        "inputs": ["input", f"{label}.norm.weight", f"{label}.norm.bias"],
                        "outputs": ["ln_out"],
                        "attributes": {"epsilon": 1.0e-5},
                    },
                    {
                        "index": 2,
                        "name": f"{prefix}/linear1/MatMul_Q4",
                        "op_type": "MatMulNBits",
                        "domain": "",
                        "inputs": ["ln_out", f"{label}.ffn.linear1_Q4", f"{label}.ffn.linear1_scales"],
                        "outputs": ["hidden"],
                        "attributes": {"bits": 4, "block_size": 4, "K": 4, "N": 4},
                    },
                    {
                        "index": 3,
                        "name": f"{prefix}/activation/Sigmoid",
                        "op_type": "Sigmoid",
                        "domain": "",
                        "inputs": ["hidden"],
                        "outputs": ["sigmoid"],
                        "attributes": {},
                    },
                    {
                        "index": 4,
                        "name": f"{prefix}/activation/Mul",
                        "op_type": "Mul",
                        "domain": "",
                        "inputs": ["hidden", "sigmoid"],
                        "outputs": ["silu"],
                        "attributes": {},
                    },
                    {
                        "index": 5,
                        "name": f"{prefix}/linear2/MatMul_Q4",
                        "op_type": "MatMulNBits",
                        "domain": "",
                        "inputs": ["silu", f"{label}.ffn.linear2_Q4", f"{label}.ffn.linear2_scales"],
                        "outputs": ["projection"],
                        "attributes": {"bits": 4, "block_size": 4, "K": 4, "N": 4},
                    },
                    {
                        "index": 6,
                        "name": f"{prefix}/residual/Mul",
                        "op_type": "Mul",
                        "domain": "",
                        "inputs": ["projection", "residual_scale"],
                        "outputs": ["scaled_projection"],
                        "attributes": {},
                    },
                    {
                        "index": 7,
                        "name": f"{prefix}/residual/Add",
                        "op_type": "Add",
                        "domain": "",
                        "inputs": ["input", "scaled_projection"],
                        "outputs": ["output"],
                        "attributes": {},
                    },
                ],
                "matmul_nbits": [
                    {
                        "node_name": f"{prefix}/linear1/MatMul_Q4",
                        "input": "ln_out",
                        "output": "hidden",
                        "weight": f"{label}.ffn.linear1_Q4",
                        "scales": f"{label}.ffn.linear1_scales",
                        "zero_points": f"{label}.ffn.linear1_zero_points",
                        "bits": 4,
                        "block_size": 4,
                        "axis": None,
                        "k": 4,
                        "n": 4,
                        "accuracy_level": 4,
                    },
                    {
                        "node_name": f"{prefix}/linear2/MatMul_Q4",
                        "input": "silu",
                        "output": "projection",
                        "weight": f"{label}.ffn.linear2_Q4",
                        "scales": f"{label}.ffn.linear2_scales",
                        "zero_points": f"{label}.ffn.linear2_zero_points",
                        "bits": 4,
                        "block_size": 4,
                        "axis": None,
                        "k": 4,
                        "n": 4,
                        "accuracy_level": 4,
                    },
                ],
                "tensors": [
                    _tensor_record(f"{label}.norm.weight", files["ln_w"], "initializer", [4], 16),
                    _tensor_record(f"{label}.norm.bias", files["ln_b"], "initializer", [4], 16),
                    _tensor_record(
                        f"{label}.ffn.linear1_Q4", files["w1"], "matmul_nbits_weight_packed_int4", [4, 1, 2], 8, "|u1"
                    ),
                    _tensor_record(f"{label}.ffn.linear1_scales", files["s1"], "matmul_nbits_scales", [4, 1], 16),
                    _tensor_record(
                        f"{label}.ffn.linear1_zero_points", files["z1"], "matmul_nbits_zero_points", [4, 1], 4, "|u1"
                    ),
                    _tensor_record(
                        f"{label}.ffn.linear2_Q4", files["w2"], "matmul_nbits_weight_packed_int4", [4, 1, 2], 8, "|u1"
                    ),
                    _tensor_record(f"{label}.ffn.linear2_scales", files["s2"], "matmul_nbits_scales", [4, 1], 16),
                    _tensor_record(
                        f"{label}.ffn.linear2_zero_points", files["z2"], "matmul_nbits_zero_points", [4, 1], 4, "|u1"
                    ),
                    _tensor_record(
                        f"{label}.residual_scale::value",
                        files["constant_scale"],
                        "constant_node_attribute",
                        [],
                        4,
                    ),
                ],
            }
        )
    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": graphs,
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return layer_norm_weight, layer_norm_bias, linear1_weight, linear2_weight


def _write_shape_ops_artifact(path: Path) -> None:
    tensor_dir = path / "steady" / "tensors"
    tensor_dir.mkdir(parents=True)
    idx0 = np.array(0, dtype=np.int64)
    dim2 = np.array(2, dtype=np.int64)
    path.joinpath("steady/tensors/idx0.bin").write_bytes(idx0.tobytes(order="C"))
    path.joinpath("steady/tensors/dim2.bin").write_bytes(dim2.tobytes(order="C"))
    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "shape.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["output"],
                "node_count": 7,
                "initializer_count": 0,
                "matmul_nbits_count": 0,
                "execution_plan_version": 1,
                "nodes": [
                    {
                        "index": 0,
                        "name": "shape/Shape",
                        "op_type": "Shape",
                        "domain": "",
                        "inputs": ["input"],
                        "outputs": ["input_shape"],
                        "attributes": {},
                    },
                    {
                        "index": 1,
                        "name": "shape/Idx0",
                        "op_type": "Constant",
                        "domain": "",
                        "inputs": [],
                        "outputs": ["idx0"],
                        "attributes": {"value": {"kind": "tensor", "tensor": "idx0::value"}},
                    },
                    {
                        "index": 2,
                        "name": "shape/GatherRows",
                        "op_type": "Gather",
                        "domain": "",
                        "inputs": ["input_shape", "idx0"],
                        "outputs": ["rows"],
                        "attributes": {"axis": 0},
                    },
                    {
                        "index": 3,
                        "name": "shape/Dim2",
                        "op_type": "Constant",
                        "domain": "",
                        "inputs": [],
                        "outputs": ["dim2"],
                        "attributes": {"value": {"kind": "tensor", "tensor": "dim2::value"}},
                    },
                    {
                        "index": 4,
                        "name": "shape/Concat",
                        "op_type": "Concat",
                        "domain": "",
                        "inputs": ["rows", "dim2"],
                        "outputs": ["target_shape"],
                        "attributes": {"axis": 0},
                    },
                    {
                        "index": 5,
                        "name": "shape/Reshape",
                        "op_type": "Reshape",
                        "domain": "",
                        "inputs": ["input", "target_shape"],
                        "outputs": ["reshaped"],
                        "attributes": {},
                    },
                    {
                        "index": 6,
                        "name": "shape/Transpose",
                        "op_type": "Transpose",
                        "domain": "",
                        "inputs": ["reshaped"],
                        "outputs": ["output"],
                        "attributes": {"perm": [1, 0]},
                    },
                ],
                "matmul_nbits": [],
                "tensors": [
                    _tensor_record("idx0::value", "steady/tensors/idx0.bin", "constant_node_attribute", [], 8, "<i8"),
                    _tensor_record("dim2::value", "steady/tensors/dim2.bin", "constant_node_attribute", [], 8, "<i8"),
                ],
            }
        ],
    }
    path.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_elementwise_ops_artifact(path: Path) -> None:
    tensor_dir = path / "steady" / "tensors"
    tensor_dir.mkdir(parents=True)
    zero = np.array(0.0, dtype=np.float32)
    one = np.array(1.0, dtype=np.float32)
    path.joinpath("steady/tensors/zero.bin").write_bytes(zero.tobytes(order="C"))
    path.joinpath("steady/tensors/one.bin").write_bytes(one.tobytes(order="C"))

    def node(
        index: int,
        name: str,
        op_type: str,
        inputs: list[str],
        outputs: list[str],
        attrs: dict[str, object] | None = None,
    ):
        return {
            "index": index,
            "name": name,
            "op_type": op_type,
            "domain": "",
            "inputs": inputs,
            "outputs": outputs,
            "attributes": attrs or {},
        }

    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "elementwise.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["output"],
                "node_count": 20,
                "initializer_count": 0,
                "matmul_nbits_count": 0,
                "execution_plan_version": 1,
                "nodes": [
                    node(
                        0,
                        "constant/zero",
                        "Constant",
                        [],
                        ["zero"],
                        {"value": {"kind": "tensor", "tensor": "zero::value"}},
                    ),
                    node(
                        1,
                        "constant/one",
                        "Constant",
                        [],
                        ["one"],
                        {"value": {"kind": "tensor", "tensor": "one::value"}},
                    ),
                    node(2, "cast/input", "Cast", ["input"], ["casted"]),
                    node(3, "less/input_zero", "Less", ["casted", "zero"], ["negative_mask"]),
                    node(4, "neg/input", "Neg", ["casted"], ["negated"]),
                    node(5, "sub/input_one", "Sub", ["casted", "one"], ["shifted"]),
                    node(6, "div/shifted_one", "Div", ["shifted", "one"], ["divided"]),
                    node(7, "clip/divided", "Clip", ["divided", "zero", "one"], ["clipped"]),
                    node(8, "where/mask", "Where", ["negative_mask", "negated", "clipped"], ["output"]),
                    node(9, "shape/input", "Shape", ["input"], ["input_shape"]),
                    node(
                        10,
                        "constant_of_shape/ones",
                        "ConstantOfShape",
                        ["input_shape"],
                        ["ones_like"],
                        {"value": {"kind": "tensor", "tensor": "one::value"}},
                    ),
                    node(11, "equal/zero_zero", "Equal", ["zero", "zero"], ["equal"]),
                    node(12, "not/equal", "Not", ["equal"], ["not_equal"]),
                    node(13, "and/equal_equal", "And", ["equal", "equal"], ["and_equal"]),
                    node(14, "greater_equal/input_zero", "GreaterOrEqual", ["input", "zero"], ["ge"]),
                    node(15, "less_equal/input_one", "LessOrEqual", ["input", "one"], ["le"]),
                    node(16, "relu/input", "Relu", ["input"], ["relu"]),
                    node(17, "range/zero_one_one", "Range", ["zero", "one", "one"], ["range"]),
                    node(18, "mul/unused", "Mul", ["ones_like", "input"], ["mul_unused"]),
                    node(19, "add/unused", "Add", ["mul_unused", "zero"], ["add_unused"]),
                ],
                "matmul_nbits": [],
                "tensors": [
                    _tensor_record("zero::value", "steady/tensors/zero.bin", "constant_node_attribute", [], 4),
                    _tensor_record("one::value", "steady/tensors/one.bin", "constant_node_attribute", [], 4),
                ],
            }
        ],
    }
    path.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_conv_plan_artifact(path: Path) -> tuple[np.ndarray, np.ndarray]:
    tensor_dir = path / "steady" / "tensors"
    tensor_dir.mkdir(parents=True)
    conv1_input = (np.arange(1 * 2 * 4, dtype=np.float32).reshape(1, 2, 4) - 2.0) / 3.0
    conv1_weight = np.array([[[1.0, -0.5, 0.25]], [[-1.0, 0.5, 0.75]]], dtype=np.float32)
    conv1_bias = np.array([0.1, -0.2], dtype=np.float32)
    conv2_input = (np.arange(1 * 2 * 3 * 4, dtype=np.float32).reshape(1, 2, 3, 4) - 3.0) / 5.0
    conv2_weight = np.arange(2 * 1 * 2 * 2, dtype=np.float32).reshape(2, 1, 2, 2) / 4.0
    conv2_bias = np.array([0.25, -0.25], dtype=np.float32)
    tensors = {
        "conv1_input": conv1_input,
        "conv1_weight": conv1_weight,
        "conv1_bias": conv1_bias,
        "conv2_input": conv2_input,
        "conv2_weight": conv2_weight,
        "conv2_bias": conv2_bias,
    }
    for name, value in tensors.items():
        path.joinpath(f"steady/tensors/{name}.bin").write_bytes(value.tobytes(order="C"))

    def constant(index: int, name: str) -> dict[str, object]:
        return {
            "index": index,
            "name": f"constant/{name}",
            "op_type": "Constant",
            "domain": "",
            "inputs": [],
            "outputs": [name],
            "attributes": {"value": {"kind": "tensor", "tensor": f"{name}::value"}},
        }

    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "conv.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["conv2_output"],
                "node_count": 4,
                "initializer_count": 4,
                "matmul_nbits_count": 0,
                "execution_plan_version": 1,
                "nodes": [
                    constant(0, "conv1_input"),
                    {
                        "index": 1,
                        "name": "conv1",
                        "op_type": "Conv",
                        "domain": "",
                        "inputs": ["conv1_input", "conv1_weight", "conv1_bias"],
                        "outputs": ["conv1_output"],
                        "attributes": {"group": 2, "pads": [1, 1], "strides": [1], "dilations": [1]},
                    },
                    constant(2, "conv2_input"),
                    {
                        "index": 3,
                        "name": "conv2",
                        "op_type": "Conv",
                        "domain": "",
                        "inputs": ["conv2_input", "conv2_weight", "conv2_bias"],
                        "outputs": ["conv2_output"],
                        "attributes": {"group": 2, "pads": [1, 1, 1, 1], "strides": [1, 2], "dilations": [1, 1]},
                    },
                ],
                "matmul_nbits": [],
                "tensors": [
                    _tensor_record(
                        "conv1_input::value", "steady/tensors/conv1_input.bin", "constant_node_attribute", [1, 2, 4], 32
                    ),
                    _tensor_record("conv1_weight", "steady/tensors/conv1_weight.bin", "initializer", [2, 1, 3], 24),
                    _tensor_record("conv1_bias", "steady/tensors/conv1_bias.bin", "initializer", [2], 8),
                    _tensor_record(
                        "conv2_input::value",
                        "steady/tensors/conv2_input.bin",
                        "constant_node_attribute",
                        [1, 2, 3, 4],
                        96,
                    ),
                    _tensor_record("conv2_weight", "steady/tensors/conv2_weight.bin", "initializer", [2, 1, 2, 2], 32),
                    _tensor_record("conv2_bias", "steady/tensors/conv2_bias.bin", "initializer", [2], 8),
                ],
            }
        ],
    }
    path.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    expected_conv1 = np.stack(
        [
            _numpy_conv1d(
                conv1_input[0, channel : channel + 1],
                conv1_weight[channel : channel + 1],
                conv1_bias[channel : channel + 1],
                pad_left=1,
                pad_right=1,
            )[0]
            for channel in range(2)
        ],
        axis=0,
    )[None, :, :]
    expected_conv2 = np.stack(
        [
            _numpy_conv2d(
                conv2_input[0, channel : channel + 1],
                conv2_weight[channel : channel + 1],
                conv2_bias[channel : channel + 1],
                pads=(1, 1, 1, 1),
                strides=(1, 2),
            )[0]
            for channel in range(2)
        ],
        axis=0,
    )[None, :, :, :]
    return expected_conv1, expected_conv2


def _write_rank3_split_where_artifact(path: Path) -> None:
    tensor_dir = path / "steady" / "tensors"
    tensor_dir.mkdir(parents=True)
    condition = np.array([[[0.0, 1.0, 0.0, 1.0]]], dtype=np.float32)
    zero = np.array(0.0, dtype=np.float32)
    tensor_dir.joinpath("condition.bin").write_bytes(condition.tobytes(order="C"))
    tensor_dir.joinpath("zero.bin").write_bytes(zero.tobytes(order="C"))

    def constant(index: int, name: str) -> dict[str, object]:
        return {
            "index": index,
            "name": f"constant/{name}",
            "op_type": "Constant",
            "domain": "",
            "inputs": [],
            "outputs": [name],
            "attributes": {"value": {"kind": "tensor", "tensor": f"{name}::value"}},
        }

    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "rank3-split-where.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["output"],
                "node_count": 4,
                "initializer_count": 0,
                "matmul_nbits_count": 0,
                "execution_plan_version": 1,
                "nodes": [
                    constant(0, "condition"),
                    constant(1, "zero"),
                    {
                        "index": 2,
                        "name": "split",
                        "op_type": "Split",
                        "domain": "",
                        "inputs": ["input"],
                        "outputs": ["left", "right"],
                        "attributes": {"axis": 1},
                    },
                    {
                        "index": 3,
                        "name": "where",
                        "op_type": "Where",
                        "domain": "",
                        "inputs": ["condition", "zero", "left"],
                        "outputs": ["output"],
                        "attributes": {},
                    },
                ],
                "matmul_nbits": [],
                "tensors": [
                    _tensor_record(
                        "condition::value", "steady/tensors/condition.bin", "constant_node_attribute", [1, 1, 4], 16
                    ),
                    _tensor_record("zero::value", "steady/tensors/zero.bin", "constant_node_attribute", [], 4),
                ],
            }
        ],
    }
    path.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_named_input_artifact(path: Path) -> None:
    (path / "steady" / "tensors").mkdir(parents=True)
    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "named.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["left", "right"],
                "output_names": ["sum"],
                "node_count": 1,
                "initializer_count": 0,
                "matmul_nbits_count": 0,
                "execution_plan_version": 1,
                "nodes": [
                    {
                        "index": 0,
                        "name": "add",
                        "op_type": "Add",
                        "domain": "",
                        "inputs": ["left", "right"],
                        "outputs": ["sum"],
                        "attributes": {},
                    }
                ],
                "matmul_nbits": [],
                "tensors": [],
            }
        ],
    }
    path.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_rank3_movement_ops_artifact(path: Path) -> None:
    tensor_dir = path / "steady" / "tensors"
    tensor_dir.mkdir(parents=True)
    tensors = {
        "reshape_shape": np.array([2, 2, 6], dtype=np.int64),
        "unsqueeze_axes": np.array([1], dtype=np.int64),
        "squeeze_axes": np.array([1], dtype=np.int64),
        "pads": np.array([0, 1, 0, 0, 0, 0], dtype=np.int64),
        "pad_value": np.array(-1.0, dtype=np.float32),
        "tile_repeats": np.array([1, 1, 1], dtype=np.int64),
    }
    for name, value in tensors.items():
        path.joinpath(f"steady/tensors/{name}.bin").write_bytes(value.tobytes(order="C"))

    def constant(index: int, name: str) -> dict[str, object]:
        return {
            "index": index,
            "name": f"constant/{name}",
            "op_type": "Constant",
            "domain": "",
            "inputs": [],
            "outputs": [name],
            "attributes": {"value": {"kind": "tensor", "tensor": f"{name}::value"}},
        }

    def node(index: int, name: str, op_type: str, inputs: list[str], outputs: list[str], attrs=None):
        return {
            "index": index,
            "name": name,
            "op_type": op_type,
            "domain": "",
            "inputs": inputs,
            "outputs": outputs,
            "attributes": attrs or {},
        }

    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "rank3.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["output"],
                "node_count": 12,
                "initializer_count": 0,
                "matmul_nbits_count": 0,
                "execution_plan_version": 1,
                "nodes": [
                    constant(0, "reshape_shape"),
                    constant(1, "unsqueeze_axes"),
                    constant(2, "squeeze_axes"),
                    constant(3, "pads"),
                    constant(4, "pad_value"),
                    constant(5, "tile_repeats"),
                    node(6, "transpose", "Transpose", ["input"], ["transposed"], {"perm": [0, 2, 1]}),
                    node(7, "reshape", "Reshape", ["transposed", "reshape_shape"], ["reshaped"]),
                    node(8, "unsqueeze", "Unsqueeze", ["reshaped", "unsqueeze_axes"], ["unsqueezed"]),
                    node(9, "squeeze", "Squeeze", ["unsqueezed", "squeeze_axes"], ["squeezed"]),
                    node(10, "pad", "Pad", ["squeezed", "pads", "pad_value"], ["padded"]),
                    node(11, "tile", "Tile", ["padded", "tile_repeats"], ["output"]),
                ],
                "matmul_nbits": [],
                "tensors": [
                    _tensor_record(
                        "reshape_shape::value",
                        "steady/tensors/reshape_shape.bin",
                        "constant_node_attribute",
                        [3],
                        24,
                        "<i8",
                    ),
                    _tensor_record(
                        "unsqueeze_axes::value",
                        "steady/tensors/unsqueeze_axes.bin",
                        "constant_node_attribute",
                        [1],
                        8,
                        "<i8",
                    ),
                    _tensor_record(
                        "squeeze_axes::value",
                        "steady/tensors/squeeze_axes.bin",
                        "constant_node_attribute",
                        [1],
                        8,
                        "<i8",
                    ),
                    _tensor_record("pads::value", "steady/tensors/pads.bin", "constant_node_attribute", [6], 48, "<i8"),
                    _tensor_record(
                        "pad_value::value", "steady/tensors/pad_value.bin", "constant_node_attribute", [], 4
                    ),
                    _tensor_record(
                        "tile_repeats::value",
                        "steady/tensors/tile_repeats.bin",
                        "constant_node_attribute",
                        [3],
                        24,
                        "<i8",
                    ),
                ],
            }
        ],
    }
    path.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_linalg_movement_ops_artifact(path: Path) -> None:
    tensor_dir = path / "steady" / "tensors"
    tensor_dir.mkdir(parents=True)
    tensors = {
        "starts": np.array([0, 0], dtype=np.int64),
        "ends": np.array([2, 2], dtype=np.int64),
        "axes": np.array([0, 1], dtype=np.int64),
        "steps": np.array([1, 1], dtype=np.int64),
        "pads": np.array([0, 1, 0, 1], dtype=np.int64),
        "pad_value": np.array(0.0, dtype=np.float32),
        "matmul_weight": np.eye(4, dtype=np.float32),
        "expand_shape": np.array([2, 2], dtype=np.int64),
        "tile_repeats": np.array([1, 1], dtype=np.int64),
    }
    for name, value in tensors.items():
        path.joinpath(f"steady/tensors/{name}.bin").write_bytes(value.tobytes(order="C"))

    def constant(index: int, name: str) -> dict[str, object]:
        return {
            "index": index,
            "name": f"constant/{name}",
            "op_type": "Constant",
            "domain": "",
            "inputs": [],
            "outputs": [name],
            "attributes": {"value": {"kind": "tensor", "tensor": f"{name}::value"}},
        }

    def node(
        index: int,
        name: str,
        op_type: str,
        inputs: list[str],
        outputs: list[str],
        attrs: dict[str, object] | None = None,
    ):
        return {
            "index": index,
            "name": name,
            "op_type": op_type,
            "domain": "",
            "inputs": inputs,
            "outputs": outputs,
            "attributes": attrs or {},
        }

    manifest = {
        "format": "parakeet-nemotron-int4-cpp-artifact",
        "format_version": 1,
        "streaming": {"chunk_size": [41], "shift_size": [32]},
        "graph_metadata": {},
        "source_runtime_dir": None,
        "graphs": [
            {
                "label": "steady",
                "source_model": "linalg.onnx",
                "source_model_sha256": "unused",
                "ir_version": 10,
                "producer_name": "test",
                "producer_version": "",
                "opset_imports": [{"domain": "", "version": 21}],
                "input_names": ["input"],
                "output_names": ["output"],
                "node_count": 16,
                "initializer_count": 0,
                "matmul_nbits_count": 0,
                "execution_plan_version": 1,
                "nodes": [
                    constant(0, "starts"),
                    constant(1, "ends"),
                    constant(2, "axes"),
                    constant(3, "steps"),
                    constant(4, "pads"),
                    constant(5, "pad_value"),
                    constant(6, "matmul_weight"),
                    constant(7, "expand_shape"),
                    constant(8, "tile_repeats"),
                    node(9, "slice", "Slice", ["input", "starts", "ends", "axes", "steps"], ["sliced"]),
                    node(10, "pad", "Pad", ["sliced", "pads", "pad_value"], ["padded"]),
                    node(11, "matmul", "MatMul", ["padded", "matmul_weight"], ["matmul"]),
                    node(12, "softmax", "Softmax", ["matmul"], ["softmax"]),
                    node(13, "split", "Split", ["softmax"], ["left", "right"], {"axis": 1}),
                    node(14, "expand", "Expand", ["left", "expand_shape"], ["expanded"]),
                    node(15, "tile", "Tile", ["expanded", "tile_repeats"], ["output"]),
                ],
                "matmul_nbits": [],
                "tensors": [
                    _tensor_record(
                        "starts::value", "steady/tensors/starts.bin", "constant_node_attribute", [2], 16, "<i8"
                    ),
                    _tensor_record("ends::value", "steady/tensors/ends.bin", "constant_node_attribute", [2], 16, "<i8"),
                    _tensor_record("axes::value", "steady/tensors/axes.bin", "constant_node_attribute", [2], 16, "<i8"),
                    _tensor_record(
                        "steps::value", "steady/tensors/steps.bin", "constant_node_attribute", [2], 16, "<i8"
                    ),
                    _tensor_record("pads::value", "steady/tensors/pads.bin", "constant_node_attribute", [4], 32, "<i8"),
                    _tensor_record(
                        "pad_value::value", "steady/tensors/pad_value.bin", "constant_node_attribute", [], 4
                    ),
                    _tensor_record(
                        "matmul_weight::value",
                        "steady/tensors/matmul_weight.bin",
                        "constant_node_attribute",
                        [4, 4],
                        64,
                    ),
                    _tensor_record(
                        "expand_shape::value",
                        "steady/tensors/expand_shape.bin",
                        "constant_node_attribute",
                        [2],
                        16,
                        "<i8",
                    ),
                    _tensor_record(
                        "tile_repeats::value",
                        "steady/tensors/tile_repeats.bin",
                        "constant_node_attribute",
                        [2],
                        16,
                        "<i8",
                    ),
                ],
            }
        ],
    }
    path.joinpath("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _reference_ffn_slice(
    inputs: np.ndarray,
    layer_norm_weight: np.ndarray,
    layer_norm_bias: np.ndarray,
    linear1_weight: np.ndarray,
    linear2_weight: np.ndarray,
) -> np.ndarray:
    mean = inputs.mean(axis=1, keepdims=True)
    variance = ((inputs - mean) ** 2).mean(axis=1, keepdims=True)
    normalized = (inputs - mean) / np.sqrt(variance + 1.0e-5)
    normalized = normalized * layer_norm_weight + layer_norm_bias
    hidden = normalized @ linear1_weight
    activated = hidden / (1.0 + np.exp(-hidden))
    projected = activated @ linear2_weight
    return inputs + 0.5 * projected


def _build_extension(tmp_path: Path):
    if shutil.which("cmake") is None:
        pytest.skip("cmake is required to build optional Nemotron int4 extension")
    try:
        import pybind11  # noqa: F401
    except ImportError:
        pytest.skip("pybind11 is required to build optional Nemotron int4 extension")
    build_dir = tmp_path / "build"
    configure = ["cmake", "-S", str(EXTENSION_DIR), "-B", str(build_dir), f"-DPython_EXECUTABLE={sys.executable}"]
    if ccache := shutil.which("ccache"):
        configure.append(f"-DCMAKE_CXX_COMPILER_LAUNCHER={ccache}")
    try:
        subprocess.run(configure, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--parallel", "2"],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=120,
        )
    except subprocess.CalledProcessError as exc:
        pytest.skip(f"optional Nemotron int4 extension could not be built:\n{exc.stdout}")
    built = sorted(build_dir.rglob("_nemotron_int4_encoder*.so"))
    if not built:
        pytest.skip("optional Nemotron int4 extension build produced no Python module")
    sys.path.insert(0, str(built[0].parent))
    try:
        return importlib.import_module("_nemotron_int4_encoder")
    finally:
        sys.path.remove(str(built[0].parent))


def test_extension_sources_do_not_reference_onnxruntime() -> None:
    source_files = [EXTENSION_DIR / "CMakeLists.txt", *EXTENSION_DIR.glob("src/*.cpp")]
    forbidden_dependency_patterns = [
        "#include <onnxruntime",
        "find_package(onnxruntime",
        "target_link_libraries(_nemotron_int4_encoder onnxruntime",
    ]
    for path in source_files:
        source = path.read_text(encoding="utf-8").lower()
        for pattern in forbidden_dependency_patterns:
            assert pattern not in source


def test_int4_linear_extension_matches_python_reference(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "artifact"
    _write_tiny_artifact(artifact)
    inputs = np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 0.5, 2.0]], dtype=np.float32)

    linear = module.Int4Linear(str(artifact), "steady", 0)
    info = linear.info()
    assert info["bits"] == 4
    assert info["block_size"] == 4
    assert info["k"] == 4
    assert info["n"] == 2
    assert "onnxruntime" not in info

    np.testing.assert_allclose(linear.run(inputs), _reference_linear(inputs), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        module.linear_from_artifact(str(artifact), inputs, "steady", 0),
        _reference_linear(inputs),
        rtol=1e-6,
        atol=1e-6,
    )
    assert module.build_info()["onnxruntime"] is False


def test_matmul_nbits_plan_subset_preserves_rank3_prefix_shape(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "artifact"
    _write_tiny_artifact(artifact)
    inputs = np.arange(16, dtype=np.float32).reshape(2, 2, 4) / 3.0

    output = module.execute_plan_subset(str(artifact), "steady", inputs)

    assert output.shape == (2, 2, 2)
    np.testing.assert_allclose(output, _reference_linear(inputs.reshape(-1, 4)).reshape(2, 2, 2), rtol=1e-6, atol=1e-6)


def test_feed_forward_residual_slice_matches_python_reference_for_steady_and_step0(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "ffn-artifact"
    layer_norm_weight, layer_norm_bias, linear1_weight, linear2_weight = _write_ffn_artifact(artifact)
    inputs = np.array([[1.0, 2.0, -1.0, 0.5], [-0.5, 1.5, 0.25, 3.0]], dtype=np.float32)
    expected = _reference_ffn_slice(inputs, layer_norm_weight, layer_norm_bias, linear1_weight, linear2_weight)

    for graph_label in ("steady", "step0"):
        prefix = f"layers.0.{graph_label}.feed_forward1"
        block = module.FeedForwardResidualSlice(
            str(artifact),
            graph_label,
            f"{graph_label}.norm.weight",
            f"{graph_label}.norm.bias",
            f"{prefix}/linear1/MatMul_Q4",
            f"{prefix}/linear2/MatMul_Q4",
            0.5,
            1.0e-5,
        )
        info = block.info()
        assert info["graph_label"] == graph_label
        assert info["scratch_buffers"] == 4
        np.testing.assert_allclose(block.run(inputs), expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            module.feed_forward_residual_from_artifact(
                str(artifact),
                inputs,
                graph_label,
                f"{graph_label}.norm.weight",
                f"{graph_label}.norm.bias",
                f"{prefix}/linear1/MatMul_Q4",
                f"{prefix}/linear2/MatMul_Q4",
                0.5,
                1.0e-5,
            ),
            expected,
            rtol=1e-6,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            module.execute_plan_subset(str(artifact), graph_label, inputs),
            expected,
            rtol=1e-6,
            atol=1e-6,
        )


def test_shape_rank_plan_subset_ops_match_numpy(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "shape-artifact"
    _write_shape_ops_artifact(artifact)
    inputs = np.arange(6, dtype=np.float32).reshape(3, 2)

    np.testing.assert_allclose(module.execute_plan_subset(str(artifact), "steady", inputs), inputs.reshape(3, 2).T)
    coverage = module.graph_plan_coverage_info(str(artifact), "steady")
    assert coverage["op_coverage_ready"] is True
    assert coverage["encode_chunk_ready"] is False
    assert coverage["supported_node_count"] == 7
    assert coverage["unsupported_node_count"] == 0
    constants = module.graph_plan_constant_info(str(artifact), "steady")
    assert constants["materialized_count"] == 2
    assert constants["materialized_bytes"] == 16


def test_elementwise_control_plan_subset_ops_match_numpy(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "elementwise-artifact"
    _write_elementwise_ops_artifact(artifact)
    inputs = np.array([[-2.0, -0.5, 0.25], [0.75, 1.5, 3.0]], dtype=np.float32)
    expected = np.where(inputs < 0.0, -inputs, np.clip((inputs - 1.0) / 1.0, 0.0, 1.0))

    np.testing.assert_allclose(module.execute_plan_subset(str(artifact), "steady", inputs), expected)
    coverage = module.graph_plan_coverage_info(str(artifact), "steady")
    assert coverage["op_coverage_ready"] is True
    assert coverage["encode_chunk_ready"] is False
    assert coverage["supported_node_count"] == 20
    assert coverage["unsupported_node_count"] == 0


def _numpy_conv1d(
    inputs: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    groups: int = 1,
    pad_left: int = 0,
    pad_right: int = 0,
    stride: int = 1,
    dilation: int = 1,
) -> np.ndarray:
    channels, input_time = inputs.shape
    output_channels, channels_per_group, kernel = weight.shape
    padded = np.pad(inputs, ((0, 0), (pad_left, pad_right)))
    effective_kernel = dilation * (kernel - 1) + 1
    output_time = (padded.shape[1] - effective_kernel) // stride + 1
    output = np.zeros((output_channels, output_time), dtype=np.float32)
    outputs_per_group = output_channels // groups
    for oc in range(output_channels):
        group = oc // outputs_per_group
        for ot in range(output_time):
            acc = 0.0 if bias is None else float(bias[oc])
            for icg in range(channels_per_group):
                ic = group * channels_per_group + icg
                for k in range(kernel):
                    acc += padded[ic, ot * stride + k * dilation] * weight[oc, icg, k]
            output[oc, ot] = acc
    return output


def _numpy_conv2d(
    inputs: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    groups: int = 1,
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    strides: tuple[int, int] = (1, 1),
    dilations: tuple[int, int] = (1, 1),
) -> np.ndarray:
    channels, input_h, input_w = inputs.shape
    output_channels, channels_per_group, kernel_h, kernel_w = weight.shape
    padded = np.pad(inputs, ((0, 0), (pads[0], pads[2]), (pads[1], pads[3])))
    effective_h = dilations[0] * (kernel_h - 1) + 1
    effective_w = dilations[1] * (kernel_w - 1) + 1
    output_h = (padded.shape[1] - effective_h) // strides[0] + 1
    output_w = (padded.shape[2] - effective_w) // strides[1] + 1
    output = np.zeros((output_channels, output_h, output_w), dtype=np.float32)
    outputs_per_group = output_channels // groups
    for oc in range(output_channels):
        group = oc // outputs_per_group
        for oh in range(output_h):
            for ow in range(output_w):
                acc = 0.0 if bias is None else float(bias[oc])
                for icg in range(channels_per_group):
                    ic = group * channels_per_group + icg
                    for kh in range(kernel_h):
                        for kw in range(kernel_w):
                            acc += (
                                padded[ic, oh * strides[0] + kh * dilations[0], ow * strides[1] + kw * dilations[1]]
                                * weight[oc, icg, kh, kw]
                            )
                output[oc, oh, ow] = acc
    return output


def test_conv1d_reference_matches_numpy_for_pointwise_and_grouped(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    inputs = np.arange(12, dtype=np.float32).reshape(3, 4) / 4.0
    pointwise = np.arange(6, dtype=np.float32).reshape(2, 3, 1) / 5.0
    bias = np.array([0.25, -0.5], dtype=np.float32)
    np.testing.assert_allclose(
        module.conv1d_reference(inputs, pointwise, bias, groups=1),
        _numpy_conv1d(inputs, pointwise, bias),
        rtol=1e-6,
        atol=1e-6,
    )

    depthwise = np.array([[[1.0, -1.0, 0.5]], [[0.5, 0.25, -0.5]], [[-1.0, 0.5, 1.0]]], dtype=np.float32)
    np.testing.assert_allclose(
        module.conv1d_reference(inputs, depthwise, None, groups=3, pad_left=1, pad_right=1),
        _numpy_conv1d(inputs, depthwise, None, groups=3, pad_left=1, pad_right=1),
        rtol=1e-6,
        atol=1e-6,
    )


def test_conv2d_reference_matches_numpy_for_preencoder_layouts(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    inputs = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5) / 7.0
    pointwise = np.arange(3 * 2 * 1 * 1, dtype=np.float32).reshape(3, 2, 1, 1) / 5.0
    bias = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    np.testing.assert_allclose(
        module.conv2d_reference(inputs, pointwise, bias, groups=1),
        _numpy_conv2d(inputs, pointwise, bias),
        rtol=1e-6,
        atol=1e-6,
    )

    depthwise = np.arange(2 * 1 * 3 * 3, dtype=np.float32).reshape(2, 1, 3, 3) / 9.0
    np.testing.assert_allclose(
        module.conv2d_reference(inputs, depthwise, None, groups=2, pads=(1, 1, 1, 1), strides=(2, 2)),
        _numpy_conv2d(inputs, depthwise, None, groups=2, pads=(1, 1, 1, 1), strides=(2, 2)),
        rtol=1e-6,
        atol=1e-6,
    )


def test_conv_plan_subset_ops_match_numpy(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "conv-plan"
    _expected_conv1, expected_conv2 = _write_conv_plan_artifact(artifact)
    dummy_input = np.zeros((1, 1), dtype=np.float32)
    np.testing.assert_allclose(
        module.execute_plan_subset(str(artifact), "steady", dummy_input),
        expected_conv2,
        rtol=1e-6,
        atol=1e-6,
    )
    coverage = module.graph_plan_coverage_info(str(artifact), "steady")
    assert coverage["op_coverage_ready"] is True
    assert coverage["encode_chunk_ready"] is False
    assert coverage["unsupported_node_count"] == 0


def test_rank3_split_and_broadcast_where_match_numpy(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "rank3-split-where-artifact"
    _write_rank3_split_where_artifact(artifact)
    inputs = np.arange(1 * 4 * 4, dtype=np.float32).reshape(1, 4, 4)
    expected_left = np.split(inputs, 2, axis=1)[0]
    condition = np.array([[[False, True, False, True]]])
    expected = np.where(condition, 0.0, expected_left)

    output = module.execute_plan_subset(str(artifact), "steady", inputs)

    assert output.shape == (1, 2, 4)
    np.testing.assert_allclose(output, expected)


def test_named_input_plan_subset_returns_requested_outputs(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "named-artifact"
    _write_named_input_artifact(artifact)
    left = np.arange(6, dtype=np.float32).reshape(2, 3)
    right = np.full((2, 3), 2.5, dtype=np.float32)

    outputs = module.execute_plan_subset_named(str(artifact), "steady", {"left": left, "right": right}, ["sum"])

    assert set(outputs) == {"sum"}
    np.testing.assert_allclose(outputs["sum"], left + right)


def test_rank3_movement_plan_subset_ops_match_numpy(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "rank3-artifact"
    _write_rank3_movement_ops_artifact(artifact)
    inputs = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    expected = inputs.transpose(0, 2, 1).reshape(2, 2, 6)
    expected = np.squeeze(np.expand_dims(expected, axis=1), axis=1)
    expected = np.pad(expected, ((0, 0), (1, 0), (0, 0)), constant_values=-1.0)

    np.testing.assert_allclose(module.execute_plan_subset(str(artifact), "steady", inputs), expected, rtol=1e-6)
    coverage = module.graph_plan_coverage_info(str(artifact), "steady")
    assert coverage["op_coverage_ready"] is True
    assert coverage["encode_chunk_ready"] is False
    assert coverage["unsupported_node_count"] == 0


def test_linalg_movement_plan_subset_ops_match_numpy(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "linalg-artifact"
    _write_linalg_movement_ops_artifact(artifact)
    inputs = np.arange(9, dtype=np.float32).reshape(3, 3)
    sliced = inputs[:2, :2]
    padded = np.pad(sliced, ((0, 0), (1, 1)))
    exp = np.exp(padded - padded.max(axis=1, keepdims=True))
    softmax = exp / exp.sum(axis=1, keepdims=True)
    expected = np.split(softmax, 2, axis=1)[0]

    np.testing.assert_allclose(module.execute_plan_subset(str(artifact), "steady", inputs), expected, rtol=1e-6)
    coverage = module.graph_plan_coverage_info(str(artifact), "steady")
    assert coverage["op_coverage_ready"] is True
    assert coverage["encode_chunk_ready"] is False
    assert coverage["supported_node_count"] == 16
    assert coverage["unsupported_node_count"] == 0


def test_rank4_softmax_plan_subset_normalizes_last_axis(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "rank4-softmax-artifact"
    _write_rank4_softmax_artifact(artifact)
    inputs = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5) / 7.0
    exp = np.exp(inputs - inputs.max(axis=-1, keepdims=True))
    expected = exp / exp.sum(axis=-1, keepdims=True)

    np.testing.assert_allclose(module.execute_plan_subset(str(artifact), "steady", inputs), expected, rtol=1e-6)


def test_block_slice_fixture_tool_materializes_reference_npz(tmp_path: Path) -> None:
    artifact = tmp_path / "ffn-artifact"
    layer_norm_weight, layer_norm_bias, linear1_weight, linear2_weight = _write_ffn_artifact(artifact)
    output_npz = tmp_path / "fixture.npz"

    report = export_nemotron_int4_block_slice_fixture.write_fixture(
        artifact_dir=artifact,
        output_npz=output_npz,
        graph_label="steady",
        rows=2,
        seed=123,
        layer_norm_weight="steady.norm.weight",
        layer_norm_bias="steady.norm.bias",
        linear1_node="layers.0.steady.feed_forward1/linear1/MatMul_Q4",
        linear2_node="layers.0.steady.feed_forward1/linear2/MatMul_Q4",
    )

    assert report.graph_label == "steady"
    assert report.input_shape == (2, 4)
    assert report.output_shape == (2, 4)
    with np.load(output_npz) as data:
        expected = _reference_ffn_slice(
            data["inputs"],
            layer_norm_weight,
            layer_norm_bias,
            linear1_weight,
            linear2_weight,
        )
        np.testing.assert_allclose(data["expected"], expected, rtol=1e-6, atol=1e-6)


def test_real_nemotron_ffn_slice_fixture_matches_cpp_when_artifact_is_available(tmp_path: Path) -> None:
    artifact = ROOT / ".tmp" / "nemotron-cpp-int4-artifact-export" / "artifact"
    if not artifact.joinpath("manifest.json").is_file():
        pytest.skip("real Nemotron int4 C++ artifact is not available")
    module = _build_extension(tmp_path)
    for graph_label in ("steady", "step0"):
        output_npz = tmp_path / f"real-{graph_label}.npz"
        export_nemotron_int4_block_slice_fixture.write_fixture(
            artifact_dir=artifact,
            output_npz=output_npz,
            graph_label=graph_label,
            rows=2,
            seed=17,
        )
        with np.load(output_npz) as data:
            block = module.FeedForwardResidualSlice(
                str(artifact),
                graph_label,
                str(data["layer_norm_weight"]),
                str(data["layer_norm_bias"]),
                str(data["linear1_node"]),
                str(data["linear2_node"]),
                float(data["residual_scale"]),
                float(data["layer_norm_epsilon"]),
            )
            np.testing.assert_allclose(block.run(data["inputs"]), data["expected"], rtol=1e-5, atol=1e-4)


def test_int4_encoder_plan_matches_execute_plan_subset(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "artifact"
    _write_tiny_artifact(artifact)
    inputs = np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 0.5, 2.0]], dtype=np.float32)

    plan = module.Int4EncoderPlan(str(artifact), "steady")
    info = plan.info()
    assert info["linear_count"] == 1
    assert info["constant_count"] == 0

    direct = module.execute_plan_subset(str(artifact), "steady", inputs)
    cached = plan.encode_chunk({"input": inputs})["output"]

    np.testing.assert_allclose(cached, direct, rtol=1e-6, atol=1e-6)


def test_int4_encoder_plan_preloads_constants_for_named_plan(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "ffn-artifact"
    layer_norm_weight, layer_norm_bias, linear1_weight, linear2_weight = _write_ffn_artifact(artifact)

    plan = module.Int4EncoderPlan(str(artifact), "steady")
    info = plan.info()
    assert info["linear_count"] == 2
    assert info["constant_count"] >= 1

    inputs = np.array([[1.0, 2.0, -1.0, 0.5], [-0.5, 1.5, 0.25, 3.0]], dtype=np.float32)
    expected = _reference_ffn_slice(inputs, layer_norm_weight, layer_norm_bias, linear1_weight, linear2_weight)

    direct = module.execute_plan_subset(str(artifact), "steady", inputs)
    cached = plan.encode_chunk({"input": inputs})["output"]

    np.testing.assert_allclose(cached, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(cached, direct, rtol=1e-6, atol=1e-6)


def test_graph_plan_dependency_info_counts_pruned_nodes(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "named-artifact"
    _write_named_input_artifact(artifact)

    dependency = module.graph_plan_dependency_info(str(artifact), "steady", ["sum"], -1)

    assert dependency["prefix_node_count"] == 1
    assert dependency["required_node_count"] == 1
    assert dependency["skipped_node_count"] == 0
    assert dependency["required_ops"]["Add"] == 1


def test_graph_plan_info_loads_tiny_plan(tmp_path: Path) -> None:
    module = _build_extension(tmp_path)
    artifact = tmp_path / "ffn-artifact"
    _write_ffn_artifact(artifact)

    info = module.graph_plan_info(str(artifact), "steady")

    assert info["execution_plan_version"] == 1
    assert info["declared_node_count"] == 8
    assert info["node_count"] == 8
    assert info["matmul_nbits_count"] == 2
    assert info["op_counts"]["MatMulNBits"] == 2
    assert info["op_counts"]["LayerNormalization"] == 1
    assert info["op_counts"]["Constant"] == 1
    assert info["tensor_role_counts"]["matmul_nbits_weight_packed_int4"] == 2
    assert info["tensor_role_counts"]["constant_node_attribute"] == 1

    constants = module.graph_plan_constant_info(str(artifact), "steady")
    assert constants["constant_node_count"] == 1
    assert constants["materialized_count"] == 1
    assert constants["materialized_bytes"] == 4
    assert constants["constants"][0]["tensor"] == "steady.residual_scale::value"

    coverage = module.graph_plan_coverage_info(str(artifact), "steady")
    assert coverage["op_coverage_ready"] is True
    assert coverage["encode_chunk_ready"] is False
    assert coverage["unsupported_node_count"] == 0
    assert coverage["supported_node_count"] == 8


def test_real_nemotron_named_prefix_executes_first_input_op_when_artifact_is_available(tmp_path: Path) -> None:
    artifact = ROOT / ".tmp" / "nemotron-cpp-int4-graph-plan" / "artifact"
    if not artifact.joinpath("manifest.json").is_file():
        pytest.skip("real Nemotron graph-plan artifact is not available")
    module = _build_extension(tmp_path)
    audio = np.zeros((1, 128, 41), dtype=np.float32)

    outputs = module.execute_plan_subset_named(
        str(artifact),
        "steady",
        {"audio_signal": audio},
        ["/Transpose_2_output_0"],
        2354,
    )

    assert set(outputs) == {"/Transpose_2_output_0"}
    assert outputs["/Transpose_2_output_0"].shape == (1, 41, 128)
    np.testing.assert_allclose(outputs["/Transpose_2_output_0"], audio.transpose(0, 2, 1))


def test_real_nemotron_decoder_joint_step_matches_exported_fixture_when_artifact_is_available(tmp_path: Path) -> None:
    artifact = ROOT / ".tmp" / "nemotron-decoder-joint" / "artifact"
    fixture_path = ROOT / ".tmp" / "nemotron-decoder-joint" / "decoder_joint_one_step_fixture.npz"
    if not artifact.exists() or not fixture_path.exists():
        pytest.skip("real Nemotron decoder/joint artifact and fixture are not available")
    module = _build_extension(tmp_path)
    step = module.DirectDecoderJointStep(str(artifact))
    fixture = np.load(fixture_path)
    encoder_out = np.ascontiguousarray(fixture["encoder_out"].reshape(1, 1024, 1))
    targets = np.ascontiguousarray(fixture["targets"])
    target_length = np.ascontiguousarray(fixture["target_length"])
    input_states_1 = np.ascontiguousarray(fixture["input_states_1"])
    input_states_2 = np.ascontiguousarray(fixture["input_states_2"])
    result = step.run(
        encoder_out,
        targets,
        target_length,
        input_states_1,
        input_states_2,
    )
    outputs = np.asarray(result["outputs"])
    output_states_1 = np.asarray(result["output_states_1"])
    output_states_2 = np.asarray(result["output_states_2"])
    assert outputs.shape == tuple(fixture["outputs"].shape)
    assert output_states_1.shape == tuple(fixture["output_states_1"].shape)
    assert output_states_2.shape == tuple(fixture["output_states_2"].shape)
    assert np.max(np.abs(outputs - fixture["outputs"])) <= 2.0e-4
    assert np.mean(np.abs(outputs - fixture["outputs"])) <= 2.0e-5
    assert int(outputs.reshape(-1).argmax()) == int(fixture["outputs"].reshape(-1).argmax())
    assert np.max(np.abs(output_states_1 - fixture["output_states_1"])) <= 1.0e-5
    assert np.max(np.abs(output_states_2 - fixture["output_states_2"])) <= 1.0e-5

    argmax_result = step.run_argmax(
        encoder_out,
        targets,
        target_length,
        input_states_1,
        input_states_2,
    )
    assert int(argmax_result["argmax"]) == int(outputs.reshape(-1).argmax())
    assert float(argmax_result["top_logit"]) == pytest.approx(float(outputs.reshape(-1).max()), abs=1.0e-6)
    np.testing.assert_allclose(np.asarray(argmax_result["output_states_1"]), output_states_1, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(argmax_result["output_states_2"]), output_states_2, rtol=0.0, atol=0.0)


def test_real_nemotron_projected_kv_cache_matches_baseline_when_artifact_is_available(tmp_path: Path) -> None:
    artifact = ROOT / ".tmp" / "nemotron-cpp-int4-graph-plan" / "artifact"
    if not artifact.joinpath("manifest.json").is_file():
        pytest.skip("real Nemotron graph-plan artifact is not available")
    module = _build_extension(tmp_path)
    weight_mode = "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant"
    baseline = module.DirectMixedEncoderStreamingSession(str(artifact), weight_mode, False, 0)
    cached = module.DirectMixedEncoderStreamingSession(str(artifact), weight_mode, True, 4)
    assert cached.info()["projected_kv_cache_enabled"] is True
    assert cached.info()["projected_kv_cache_refresh_interval"] == 4

    rng = np.random.default_rng(20260626)
    max_abs_diffs: list[float] = []
    for _ in range(6):
        features = np.ascontiguousarray(rng.normal(0.0, 0.2, size=(1, 128, 41)).astype(np.float32))
        baseline_result = baseline.run(features)
        cached_result = cached.run(features)
        max_abs_diffs.append(
            float(np.max(np.abs(np.asarray(baseline_result["outputs"]) - np.asarray(cached_result["outputs"]))))
        )

    assert max(max_abs_diffs) <= 1.0e-2


def test_real_nemotron_graph_plan_info_loads_when_artifact_is_available(tmp_path: Path) -> None:
    artifact = ROOT / ".tmp" / "nemotron-cpp-int4-graph-plan" / "artifact"
    if not artifact.joinpath("manifest.json").is_file():
        pytest.skip("real Nemotron graph-plan artifact is not available")
    module = _build_extension(tmp_path)

    for graph_label, expected_nodes in (("steady", 6090), ("step0", 6081)):
        info = module.graph_plan_info(str(artifact), graph_label)
        assert info["execution_plan_version"] == 1
        assert info["declared_node_count"] == expected_nodes
        assert info["node_count"] == expected_nodes
        assert info["value_count"] > 5000
        assert info["matmul_nbits_count"] == 217
        assert info["op_counts"]["MatMulNBits"] == 217
        assert info["tensor_role_counts"]["constant_node_attribute"] > 2000
        constants = module.graph_plan_constant_info(str(artifact), graph_label)
        assert constants["constant_node_count"] > 2000
        assert constants["materialized_count"] == constants["constant_node_count"]
        assert constants["materialized_bytes"] > 0
        dependency = module.graph_plan_dependency_info(str(artifact), graph_label, ["/layers.0/Add_2_output_0"], 3615)
        assert dependency["required_node_count"] < dependency["prefix_node_count"]
        assert dependency["required_ops"]["MatMulNBits"] > 0
        coverage = module.graph_plan_coverage_info(str(artifact), graph_label)
        assert coverage["op_coverage_ready"] is True
        assert coverage["encode_chunk_ready"] is False
        assert coverage["supported_node_count"] == expected_nodes
        assert coverage["unsupported_node_count"] == 0
        assert dict(coverage["unsupported_ops"]) == {}
