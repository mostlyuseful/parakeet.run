#!/usr/bin/env python3
"""Evaluate a NumPy no-ORT reference for one Nemotron decoder/joint step."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _load_initializers(model_path: Path) -> dict[str, np.ndarray]:
    model = onnx.load(model_path, load_external_data=True)
    return {init.name: numpy_helper.to_array(init).astype(np.float32, copy=False) for init in model.graph.initializer}


def _lstm_one_step(
    x: np.ndarray,
    h0: np.ndarray,
    c0: np.ndarray,
    w: np.ndarray,
    r: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-direction ONNX LSTM step.

    ONNX gate order is [input, output, forget, cell]. Inputs are one time step:
    x [B, I], h0/c0 [B, H], W [1, 4H, I], R [1, 4H, H], B [1, 8H].
    """
    w0 = w[0]
    r0 = r[0]
    b0 = b[0]
    hidden = h0.shape[1]
    gates = x @ w0.T + h0 @ r0.T + b0[: 4 * hidden] + b0[4 * hidden :]
    i = _sigmoid(gates[:, 0:hidden])
    o = _sigmoid(gates[:, hidden : 2 * hidden])
    f = _sigmoid(gates[:, 2 * hidden : 3 * hidden])
    c_bar = np.tanh(gates[:, 3 * hidden : 4 * hidden])
    c = f * c0 + i * c_bar
    h = o * np.tanh(c)
    return h.astype(np.float32), h.astype(np.float32), c.astype(np.float32)


def run_numpy_step(initializers: dict[str, np.ndarray], fixture: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    targets = fixture["targets"].astype(np.int64, copy=False)
    encoder_out = fixture["encoder_out"].astype(np.float32, copy=False)
    input_states_1 = fixture["input_states_1"].astype(np.float32, copy=False)
    input_states_2 = fixture["input_states_2"].astype(np.float32, copy=False)

    embed = initializers["decoder.prediction.embed.weight"]
    token_embed = embed[targets]  # [B, U, 640]
    x0 = np.transpose(token_embed, (1, 0, 2))[0]  # [B, 640], U=1

    h1, hn1, cn1 = _lstm_one_step(
        x0,
        input_states_1[0],
        input_states_2[0],
        initializers["onnx::LSTM_205"],
        initializers["onnx::LSTM_206"],
        initializers["onnx::LSTM_207"],
    )
    h2, hn2, cn2 = _lstm_one_step(
        h1,
        input_states_1[1],
        input_states_2[1],
        initializers["onnx::LSTM_225"],
        initializers["onnx::LSTM_226"],
        initializers["onnx::LSTM_227"],
    )
    output_states_1 = np.stack([hn1[0], hn2[0]], axis=0)[:, None, :].astype(np.float32)
    output_states_2 = np.stack([cn1[0], cn2[0]], axis=0)[:, None, :].astype(np.float32)

    enc = encoder_out[None, None, :]  # [B, T=1, 1024]
    pred = h2[:, None, :]  # [B, U=1, 640]
    enc_proj = enc @ initializers["onnx::MatMul_228"] + initializers["joint.enc.bias"]
    pred_proj = pred @ initializers["onnx::MatMul_229"] + initializers["joint.pred.bias"]
    joint = np.maximum(enc_proj[:, :, None, :] + pred_proj[:, None, :, :], 0.0)
    outputs = joint @ initializers["onnx::MatMul_230"] + initializers["joint.joint_net.2.bias"]
    return {
        "outputs": outputs.astype(np.float32),
        "output_states_1": output_states_1,
        "output_states_2": output_states_2,
        "logits": np.squeeze(outputs).astype(np.float32),
    }


def _metrics(name: str, actual: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    diff = actual.astype(np.float64) - expected.astype(np.float64)
    return {
        "name": name,
        "shape": list(actual.shape),
        "max_abs": float(np.max(np.abs(diff))),
        "mean_abs": float(np.mean(np.abs(diff))),
        "actual_argmax": int(np.squeeze(actual).argmax()) if actual.size > 1000 else None,
        "expected_argmax": int(np.squeeze(expected).argmax()) if expected.size > 1000 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path(".tmp/nemotron-dual-export-fresh"))
    parser.add_argument(
        "--fixture",
        type=Path,
        default=Path(".tmp/nemotron-decoder-joint/decoder_joint_one_step_fixture.npz"),
    )
    parser.add_argument("--output-json", type=Path, default=Path(".tmp/nemotron-decoder-joint/numpy-parity.json"))
    args = parser.parse_args()

    runtime = validate_nemotron_runtime_dir(args.model_path)
    initializers = _load_initializers(runtime.decoder_joint_model)
    fixture = dict(np.load(args.fixture))
    actual = run_numpy_step(initializers, fixture)
    metrics = [
        _metrics("outputs", actual["outputs"], fixture["outputs"]),
        _metrics("output_states_1", actual["output_states_1"], fixture["output_states_1"]),
        _metrics("output_states_2", actual["output_states_2"], fixture["output_states_2"]),
    ]
    payload = {
        "model_path": str(runtime.decoder_joint_model),
        "fixture": str(args.fixture),
        "metrics": metrics,
        "argmax_match": metrics[0]["actual_argmax"] == metrics[0]["expected_argmax"],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
