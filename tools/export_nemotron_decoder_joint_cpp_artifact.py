#!/usr/bin/env python3
"""Export a simple no-ORT decoder/joint artifact from the Nemotron runtime ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
from onnx import numpy_helper

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir

TENSOR_NAMES = [
    "decoder.prediction.embed.weight",
    "onnx::LSTM_205",
    "onnx::LSTM_206",
    "onnx::LSTM_207",
    "onnx::LSTM_225",
    "onnx::LSTM_226",
    "onnx::LSTM_227",
    "onnx::MatMul_228",
    "joint.enc.bias",
    "onnx::MatMul_229",
    "joint.pred.bias",
    "onnx::MatMul_230",
    "joint.joint_net.2.bias",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path(".tmp/nemotron-dual-export-fresh"))
    parser.add_argument("--output-dir", type=Path, default=Path(".tmp/nemotron-decoder-joint/artifact"))
    args = parser.parse_args()

    runtime = validate_nemotron_runtime_dir(args.model_path)
    model = onnx.load(runtime.decoder_joint_model, load_external_data=True)
    tensors = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    missing = [name for name in TENSOR_NAMES if name not in tensors]
    if missing:
        raise RuntimeError(f"decoder/joint export missing initializers: {missing}")

    tensor_dir = args.output_dir / "tensors"
    tensor_dir.mkdir(parents=True, exist_ok=True)
    manifest_tensors = []
    total_bytes = 0
    for name in TENSOR_NAMES:
        array = tensors[name]
        if array.dtype != "float32":
            array = array.astype("float32")
        filename = f"{name.replace('/', '__slash__').replace(':', '_').replace('.', '_')}.bin"
        (tensor_dir / filename).write_bytes(array.tobytes(order="C"))
        total_bytes += int(array.nbytes)
        manifest_tensors.append(
            {
                "name": name,
                "file": f"tensors/{filename}",
                "numpy_dtype": "float32",
                "shape": [int(v) for v in array.shape],
                "sha256": None,
            }
        )

    manifest = {
        "format": "parakeet-nemotron-decoder-joint-cpp-artifact",
        "format_version": 1,
        "source_runtime_dir": str(args.model_path),
        "source_model": str(runtime.decoder_joint_model),
        "hidden_size": 640,
        "encoder_dim": 1024,
        "vocab_size": 13088,
        "tensor_count": len(manifest_tensors),
        "tensor_total_bytes": total_bytes,
        "tensors": manifest_tensors,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), "tensor_total_bytes": total_bytes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
