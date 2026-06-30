#!/usr/bin/env python3
"""Inspect Nemotron decoder/joint ONNX and optionally export one-step ORT fixtures.

This is a feasibility helper for the no-ORT decoder/joint migration. It does not
implement decoder math; it captures the graph boundary, initializer inventory, op
counts, and deterministic single-step ORT input/output fixtures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, numpy_helper

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir
from parakeet_run.nemotron_onnx_backend import (
    _make_nemotron_ort_session_options_from_env,
    _NemotronDecoderStepInputs,
)


def _dtype_name(dtype: int) -> str:
    try:
        return TensorProto.DataType.Name(dtype)
    except ValueError:
        return f"UNKNOWN_{dtype}"


def _value_info(item: Any) -> dict[str, Any]:
    tensor_type = item.type.tensor_type
    shape: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            shape.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            shape.append(str(dim.dim_param))
        else:
            shape.append(None)
    return {
        "name": item.name,
        "dtype": _dtype_name(tensor_type.elem_type),
        "shape": shape,
    }


def _initializer_info(initializer: onnx.TensorProto) -> dict[str, Any]:
    dims = [int(value) for value in initializer.dims]
    array = numpy_helper.to_array(initializer)
    return {
        "name": initializer.name,
        "dtype": _dtype_name(initializer.data_type),
        "shape": dims,
        "bytes": int(array.nbytes),
    }


def inspect_model(model_path: Path) -> dict[str, Any]:
    model = onnx.load(model_path, load_external_data=True)
    graph = model.graph
    op_counts: dict[str, int] = {}
    for node in graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
    initializers = [_initializer_info(init) for init in graph.initializer]
    return {
        "model_path": str(model_path),
        "ir_version": int(model.ir_version),
        "opset_import": [{"domain": item.domain, "version": int(item.version)} for item in model.opset_import],
        "inputs": [_value_info(item) for item in graph.input],
        "outputs": [_value_info(item) for item in graph.output],
        "node_count": len(graph.node),
        "op_counts": dict(sorted(op_counts.items())),
        "initializer_count": len(initializers),
        "initializer_total_bytes": sum(item["bytes"] for item in initializers),
        "initializers": initializers,
    }


def _session_boundary(session: ort.InferenceSession) -> dict[str, Any]:
    def item_info(item: Any) -> dict[str, Any]:
        return {"name": item.name, "type": item.type, "shape": list(item.shape)}

    return {
        "inputs": [item_info(item) for item in session.get_inputs()],
        "outputs": [item_info(item) for item in session.get_outputs()],
    }


def export_one_step_fixture(
    *,
    model_path: Path,
    output_dir: Path,
    seed: int,
    previous_token: int,
    blank_idx: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    session = ort.InferenceSession(
        str(model_path),
        sess_options=_make_nemotron_ort_session_options_from_env(),
        providers=["CPUExecutionProvider"],
    )
    shapes = {item.name: list(item.shape) for item in session.get_inputs()}
    encoder_dim = int(shapes["encoder_outputs"][1])
    state1_shape = (int(shapes["input_states_1"][0]), 1, int(shapes["input_states_1"][2]))
    state2_shape = (int(shapes["input_states_2"][0]), 1, int(shapes["input_states_2"][2]))

    encoder_out = rng.standard_normal(encoder_dim, dtype=np.float32) * np.float32(0.1)
    state1 = rng.standard_normal(state1_shape, dtype=np.float32) * np.float32(0.01)
    state2 = rng.standard_normal(state2_shape, dtype=np.float32) * np.float32(0.01)
    decoder_inputs = _NemotronDecoderStepInputs()
    prev_tokens = [] if previous_token < 0 else [int(previous_token)]
    feeds = decoder_inputs.feeds(
        blank_idx=blank_idx,
        prev_tokens=prev_tokens,
        prev_state=(state1, state2),
        encoder_out=encoder_out,
    )
    outputs, output_state1, output_state2 = session.run(
        ["outputs", "output_states_1", "output_states_2"],
        feeds,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = output_dir / "decoder_joint_one_step_fixture.npz"
    np.savez_compressed(
        fixture_path,
        encoder_out=encoder_out,
        targets=feeds["targets"],
        target_length=feeds["target_length"],
        input_states_1=state1,
        input_states_2=state2,
        outputs=outputs,
        output_states_1=output_state1,
        output_states_2=output_state2,
        logits=np.squeeze(outputs),
    )
    return {
        "fixture_path": str(fixture_path),
        "seed": seed,
        "previous_token": previous_token,
        "blank_idx": blank_idx,
        "argmax": int(np.squeeze(outputs).argmax()),
        "output_shapes": {
            "outputs": list(outputs.shape),
            "output_states_1": list(output_state1.shape),
            "output_states_2": list(output_state2.shape),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path(".tmp/nemotron-dual-export-fresh"))
    parser.add_argument("--output-json", type=Path, default=Path(".tmp/nemotron-decoder-joint/inspection.json"))
    parser.add_argument("--fixture-dir", type=Path, default=Path(".tmp/nemotron-decoder-joint"))
    parser.add_argument("--export-fixture", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--previous-token", type=int, default=-1, help="Use -1 for blank/no previous token")
    parser.add_argument("--blank-idx", type=int, default=1024)
    args = parser.parse_args()

    runtime = validate_nemotron_runtime_dir(args.model_path)
    model_path = runtime.decoder_joint_model
    session = ort.InferenceSession(
        str(model_path),
        sess_options=_make_nemotron_ort_session_options_from_env(),
        providers=["CPUExecutionProvider"],
    )
    payload = inspect_model(model_path)
    payload["session_boundary"] = _session_boundary(session)
    if args.export_fixture:
        payload["one_step_fixture"] = export_one_step_fixture(
            model_path=model_path,
            output_dir=args.fixture_dir,
            seed=args.seed,
            previous_token=args.previous_token,
            blank_idx=args.blank_idx,
        )
    text = json.dumps(payload, indent=2)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
