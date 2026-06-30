"""Shared helpers for Vulkan verification tools."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx

CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"
VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"


def session_providers_for(provider: str) -> list[str]:
    return [provider, CPU_EXECUTION_PROVIDER] if provider != CPU_EXECUTION_PROVIDER else [CPU_EXECUTION_PROVIDER]


def ensure_provider_available(provider: str) -> None:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if CPU_EXECUTION_PROVIDER not in available:
        raise SystemExit(f"{CPU_EXECUTION_PROVIDER} is required but not available; available={sorted(available)}")
    if provider not in available:
        raise SystemExit(f"{provider} is required but not available; available={sorted(available)}")


def extract_profile_kernel_providers(profile_path: Path, op_names: set[str]) -> tuple[str, ...]:
    if not profile_path.exists():
        return ()
    events = json.loads(profile_path.read_text())
    providers: list[str] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        name = str(event.get("name", ""))
        if "kernel_time" not in name:
            continue
        args = event.get("args", {})
        if not isinstance(args, dict):
            continue
        provider = args.get("provider")
        if not isinstance(provider, str):
            continue
        op_name = args.get("op_name")
        if isinstance(op_name, str):
            if op_name in op_names:
                providers.append(provider)
            continue
        if set(name.split("_")).intersection(op_names):
            providers.append(provider)
    return tuple(providers)


def custom_ops_in_model(model_path: Path) -> tuple[str, ...]:
    model = onnx.load(str(model_path), load_external_data=False)
    return tuple(sorted({node.op_type for node in model.graph.node if node.domain == "com.microsoft"}))


def write_custom_op_probe_model(path: Path, *, op_type: str) -> None:
    from onnx import TensorProto, helper, numpy_helper

    if op_type == "VulkanProjectionFusedAdd":
        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    ["x", "weights", "bias"],
                    ["y"],
                    name=op_type,
                    domain="com.microsoft",
                )
            ],
            f"{op_type}-probe",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 1024])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 1024])],
            initializer=[
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="weights"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="bias"),
            ],
        )
    elif op_type == "VulkanProjectionFusedMul":
        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    ["x", "weights", "scale"],
                    ["y"],
                    name=op_type,
                    domain="com.microsoft",
                )
            ],
            f"{op_type}-probe",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 1024]),
                helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1, 2, 1024]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 1024])],
            initializer=[numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="weights")],
        )
    elif op_type == "VulkanProjectionFusedSiluKeepMatMul":
        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    ["x", "weights"],
                    ["matmul_out", "silu_out"],
                    name=op_type,
                    domain="com.microsoft",
                )
            ],
            f"{op_type}-probe",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 1024])],
            [
                helper.make_tensor_value_info("matmul_out", TensorProto.FLOAT, [1, 2, 4096]),
                helper.make_tensor_value_info("silu_out", TensorProto.FLOAT, [1, 2, 4096]),
            ],
            initializer=[numpy_helper.from_array(np.zeros((1024, 4096), dtype=np.float32), name="weights")],
        )
    elif op_type == "VulkanProjectionAttentionMatMul":
        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    ["lhs", "projection_output", "shape"],
                    ["attn_out", "transpose_shape"],
                    name=op_type,
                    domain="com.microsoft",
                    perm=[0, 2, 3, 1],
                )
            ],
            f"{op_type}-probe",
            [
                helper.make_tensor_value_info("lhs", TensorProto.FLOAT, [1, 8, 4, 128]),
                helper.make_tensor_value_info("projection_output", TensorProto.FLOAT, [1, 4, 1024]),
                helper.make_tensor_value_info("shape", TensorProto.INT64, [4]),
            ],
            [
                helper.make_tensor_value_info("attn_out", TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info("transpose_shape", TensorProto.INT64, [4]),
            ],
        )
    elif op_type == "VulkanResidualAddLayerNorm":
        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    ["x", "scale", "bias"],
                    ["y"],
                    name=op_type,
                    domain="com.microsoft",
                    axis=-1,
                    epsilon=1e-5,
                )
            ],
            f"{op_type}-probe",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 1024]),
                helper.make_tensor_value_info("scale", TensorProto.FLOAT, [1024]),
                helper.make_tensor_value_info("bias", TensorProto.FLOAT, [1024]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 1024])],
        )
    elif op_type == "VulkanAttentionMaskedSoftmax":
        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    ["scores", "mask"],
                    ["y"],
                    name=op_type,
                    domain="com.microsoft",
                )
            ],
            f"{op_type}-probe",
            [
                helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 8, 4, 4]),
                helper.make_tensor_value_info("mask", TensorProto.BOOL, [1, 1, 1, 4]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 4, 4])],
        )
    elif op_type == "VulkanEncoderAttentionBlock":
        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    [
                        "x",
                        "pos_enc",
                        "attn_mask",
                        "norm_self_att_weight",
                        "norm_self_att_bias",
                        "linear_q_weight",
                        "linear_k_weight",
                        "linear_v_weight",
                        "linear_pos_weight",
                        "pos_bias_u",
                        "pos_bias_v",
                        "out_proj_weight",
                        "norm_conv_weight",
                        "norm_conv_bias",
                    ],
                    ["y"],
                    name=op_type,
                    domain="com.microsoft",
                    hidden_size=1024,
                    num_heads=8,
                    head_size=128,
                    score_scale=11.313708,
                    softmax_axis=-1,
                    mask_fill_value=-10000.0,
                    mask_zero_value=0.0,
                )
            ],
            f"{op_type}-probe",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024]),
                helper.make_tensor_value_info("pos_enc", TensorProto.FLOAT, [1, 7, 1024]),
                helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, [1, 1, 4]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1024])],
            initializer=[
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_self_att_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_self_att_bias"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="linear_q_weight"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="linear_k_weight"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="linear_v_weight"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="linear_pos_weight"),
                numpy_helper.from_array(np.zeros((8, 128), dtype=np.float32), name="pos_bias_u"),
                numpy_helper.from_array(np.zeros((8, 128), dtype=np.float32), name="pos_bias_v"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="out_proj_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_conv_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_conv_bias"),
            ],
        )
    elif op_type == "VulkanEncoderLayerBlock":
        graph = helper.make_graph(
            [
                helper.make_node(
                    op_type,
                    [
                        "x",
                        "pos_enc",
                        "attn_mask",
                        "conv_mask",
                        "norm_ff1_weight",
                        "norm_ff1_bias",
                        "ff1_linear1_weight",
                        "ff1_linear2_weight",
                        "norm_self_att_weight",
                        "norm_self_att_bias",
                        "linear_q_weight",
                        "linear_k_weight",
                        "linear_v_weight",
                        "linear_pos_weight",
                        "pos_bias_u",
                        "pos_bias_v",
                        "out_proj_weight",
                        "norm_conv_weight",
                        "norm_conv_bias",
                        "conv_pw1_weight",
                        "conv_dw_weight",
                        "conv_dw_bias",
                        "conv_pw2_weight",
                        "norm_ff2_weight",
                        "norm_ff2_bias",
                        "ff2_linear1_weight",
                        "ff2_linear2_weight",
                        "norm_out_weight",
                        "norm_out_bias",
                    ],
                    ["y"],
                    name=op_type,
                    domain="com.microsoft",
                    hidden_size=1024,
                    num_heads=8,
                    head_size=128,
                    ffn_hidden_size=4096,
                    score_scale=11.313708,
                    softmax_axis=-1,
                    mask_fill_value=-10000.0,
                    mask_zero_value=0.0,
                )
            ],
            f"{op_type}-probe",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 1024]),
                helper.make_tensor_value_info("pos_enc", TensorProto.FLOAT, [1, 7, 1024]),
                helper.make_tensor_value_info("attn_mask", TensorProto.BOOL, [1, 1, 4]),
                helper.make_tensor_value_info("conv_mask", TensorProto.BOOL, [1, 4]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 1024])],
            initializer=[
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_ff1_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_ff1_bias"),
                numpy_helper.from_array(np.zeros((1024, 4096), dtype=np.float32), name="ff1_linear1_weight"),
                numpy_helper.from_array(np.zeros((4096, 1024), dtype=np.float32), name="ff1_linear2_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_self_att_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_self_att_bias"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="linear_q_weight"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="linear_k_weight"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="linear_v_weight"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="linear_pos_weight"),
                numpy_helper.from_array(np.zeros((8, 128), dtype=np.float32), name="pos_bias_u"),
                numpy_helper.from_array(np.zeros((8, 128), dtype=np.float32), name="pos_bias_v"),
                numpy_helper.from_array(np.zeros((1024, 1024), dtype=np.float32), name="out_proj_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_conv_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_conv_bias"),
                numpy_helper.from_array(np.zeros((2048, 1024, 1), dtype=np.float32), name="conv_pw1_weight"),
                numpy_helper.from_array(np.zeros((1024, 1, 3), dtype=np.float32), name="conv_dw_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="conv_dw_bias"),
                numpy_helper.from_array(np.zeros((1024, 1024, 1), dtype=np.float32), name="conv_pw2_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_ff2_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_ff2_bias"),
                numpy_helper.from_array(np.zeros((1024, 4096), dtype=np.float32), name="ff2_linear1_weight"),
                numpy_helper.from_array(np.zeros((4096, 1024), dtype=np.float32), name="ff2_linear2_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_out_weight"),
                numpy_helper.from_array(np.zeros((1024,), dtype=np.float32), name="norm_out_bias"),
            ],
        )
    else:
        raise ValueError(f"unsupported custom op probe: {op_type}")

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("com.microsoft", 1)],
    )
    model.ir_version = 10
    onnx.save(model, path)


def registered_custom_ops_for_provider(*, custom_ops: tuple[str, ...], provider: str) -> tuple[str, ...]:
    import tempfile

    import onnxruntime as ort

    registered: list[str] = []
    providers = session_providers_for(provider)
    with tempfile.TemporaryDirectory(prefix="vk-custom-op-probe-") as tmp_dir:
        temp_dir = Path(tmp_dir)
        for op_type in custom_ops:
            probe_model = temp_dir / f"{op_type}.onnx"
            write_custom_op_probe_model(probe_model, op_type=op_type)
            try:
                ort.InferenceSession(str(probe_model), providers=providers)
            except Exception:
                continue
            registered.append(op_type)
    return tuple(sorted(registered))


def custom_op_coverage_for_model(*, model_path: Path, provider: str) -> dict[str, tuple[str, ...]]:
    emitted = custom_ops_in_model(model_path)
    if not emitted:
        return {"emitted": (), "registered": (), "missing": ()}
    registered = registered_custom_ops_for_provider(custom_ops=emitted, provider=provider)
    missing = tuple(sorted(set(emitted) - set(registered)))
    return {"emitted": emitted, "registered": registered, "missing": missing}


def ensure_custom_op_coverage(*, model_path: Path, provider: str) -> dict[str, tuple[str, ...]]:
    coverage = custom_op_coverage_for_model(model_path=model_path, provider=provider)
    if coverage["missing"]:
        raise SystemExit(
            "selected ONNX Runtime wheel/provider is missing rewritten custom-op coverage for "
            f"{model_path}: missing={list(coverage['missing'])}; emitted={list(coverage['emitted'])}; "
            f"registered={list(coverage['registered'])}; rebuild the ORT patch queue or disable the emitting rewrites"
        )
    return coverage
