#!/usr/bin/env python3
"""Run the Nemotron pre-encoder conv stack through ggml, then decode tokens.

This is an incremental porting runner: it executes the 8 pre_encode convolutional
compute nodes with the ggml bench binary and uses ONNX only for the remaining
encoder graph. It is intended as a low-memory proof/measurement path while the
full encoder is being ported.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnx.helper as oh

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from parakeet_run.nemotron_onnx_backend import _load_pcm_wav, _StandaloneNemoLogMelPreprocessor  # noqa: E402

PREENCODE_GGML_NODES = [
    {
        "node": "/pre_encode/conv/conv.0/Conv",
        "output": "/pre_encode/conv/conv.0/Conv_output_0",
        "input": "/pre_encode/conv/conv.0/Pad_output_0",
        "seam": "seam-_pre_encode_conv_conv_0_Conv.nggb",
    },
    {
        "node": "/pre_encode/conv/conv.1/Relu",
        "output": "/pre_encode/conv/conv.1/Relu_output_0",
        "input": "/pre_encode/conv/Mul_7_output_0",
        "seam": "seam-_pre_encode_conv_conv_1_Relu.nggb",
    },
    {
        "node": "/pre_encode/conv/conv.2/Conv",
        "output": "/pre_encode/conv/conv.2/Conv_output_0",
        "input": "/pre_encode/conv/conv.2/Pad_output_0",
        "seam": "seam-_pre_encode_conv_conv_2_Conv.nggb",
    },
    {
        "node": "/pre_encode/conv/conv.3/Conv",
        "output": "/pre_encode/conv/conv.3/Conv_output_0",
        "input": "/pre_encode/conv/Mul_13_output_0",
        "seam": "seam-_pre_encode_conv_conv_3_Conv.nggb",
    },
    {
        "node": "/pre_encode/conv/conv.1_1/Relu",
        "output": "/pre_encode/conv/conv.1_1/Relu_output_0",
        "input": "/pre_encode/conv/Mul_15_output_0",
        "seam": "seam-_pre_encode_conv_conv_1_1_Relu.nggb",
    },
    {
        "node": "/pre_encode/conv/conv.5/Conv",
        "output": "/pre_encode/conv/conv.5/Conv_output_0",
        "input": "/pre_encode/conv/conv.5/Pad_output_0",
        "seam": "seam-_pre_encode_conv_conv_5_Conv.nggb",
    },
    {
        "node": "/pre_encode/conv/conv.6/Conv",
        "output": "/pre_encode/conv/conv.6/Conv_output_0",
        "input": "/pre_encode/conv/Mul_21_output_0",
        "seam": "seam-_pre_encode_conv_conv_6_Conv.nggb",
    },
    {
        "node": "/pre_encode/conv/conv.1_2/Relu",
        "output": "/pre_encode/conv/conv.1_2/Relu_output_0",
        "input": "/pre_encode/conv/Mul_23_output_0",
        "seam": "seam-_pre_encode_conv_conv_1_2_Relu.nggb",
    },
    {
        "node": "/pre_encode/out/MatMul",
        "output": "/pre_encode/out/MatMul_output_0",
        "input": "/pre_encode/Reshape_output_0",
        "seam": "seam-_pre_encode_out_MatMul.nggb",
    },
    {
        "node": "/pre_encode/out/Add",
        "output": "/pre_encode/out/Add_output_0",
        "input": "/pre_encode/out/MatMul_output_0",
        "seam": "seam-_pre_encode_out_Add.nggb",
    },
]


def _pad_conv_stride2_input(x: np.ndarray) -> np.ndarray:
    """Pad the width/features axis by +3 as exported before stride-2 pre_encode convs."""
    if x.ndim != 4:
        raise ValueError(f"expected rank-4 conv input, got {x.shape}")
    return np.pad(x, ((0, 0), (0, 0), (0, 0), (0, 3))).astype(np.float32, copy=False)


def _ensure_single_node_seam(
    *,
    encoder_model: Path,
    converter: Path,
    seam_dir: Path,
    node_name: str,
    seam_name: str,
) -> Path:
    seam_path = seam_dir / seam_name
    if seam_path.exists():
        return seam_path
    seam_dir.mkdir(parents=True, exist_ok=True)
    model = onnx.load(str(encoder_model), load_external_data=True)
    node = next((candidate for candidate in model.graph.node if candidate.name == node_name), None)
    if node is None:
        raise ValueError(f"node not found in encoder model: {node_name}")
    initializers = [initializer for initializer in model.graph.initializer if initializer.name in set(node.input)]
    inputs = [
        oh.make_tensor_value_info(input_name, onnx.TensorProto.FLOAT, None)
        for input_name in node.input
        if input_name and input_name not in {initializer.name for initializer in initializers}
    ]
    outputs = [oh.make_tensor_value_info(node.output[0], onnx.TensorProto.FLOAT, None)]
    single = oh.make_model(
        oh.make_graph([node], f"single_{node.name.replace('/', '_').replace('.', '_')}", inputs, outputs, initializers),
        opset_imports=list(model.opset_import),
    )
    single.ir_version = model.ir_version
    seam_onnx = seam_dir / f"{seam_path.stem}.onnx"
    onnx.save_model(single, str(seam_onnx))
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            str(converter),
            "--source-onnx-path",
            str(seam_onnx),
            "--output",
            str(seam_path),
            "--precision",
            "fp32",
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    return seam_path


def _write_remainder_model(encoder_model: Path, output_model: Path) -> Path:
    model = onnx.load(str(encoder_model), load_external_data=False)
    remove_names = {item["node"] for item in PREENCODE_GGML_NODES}
    kept_nodes = [node for node in model.graph.node if node.name not in remove_names]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)

    existing_inputs = {value.name for value in model.graph.input}
    for item in PREENCODE_GGML_NODES:
        if item["output"] not in existing_inputs:
            model.graph.input.append(oh.make_tensor_value_info(item["output"], onnx.TensorProto.FLOAT, None))
            existing_inputs.add(item["output"])
    onnx.save_model(model, str(output_model))
    return output_model


def _run_ggml(
    *,
    bench_binary: Path,
    seam_path: Path,
    input_name: str,
    input_array: np.ndarray,
    work_dir: Path,
) -> tuple[np.ndarray, dict[str, object]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(input_array, dtype=np.float32)
    (work_dir / "input.bin").write_bytes(arr.tobytes(order="C"))
    (work_dir / "fixture-manifest.json").write_text(
        json.dumps(
            {
                "encoder_model_path": "",
                "tensors": [
                    {
                        "name": input_name,
                        "role": "input",
                        "dtype": "float32",
                        "shape": list(arr.shape),
                        "path": "input.bin",
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    out_bin = work_dir / "output.bin"
    out_json = work_dir / "output.json"
    report_json = work_dir / "report.json"
    subprocess.run(
        [
            str(bench_binary),
            "--model",
            str(seam_path),
            "--fixture-manifest",
            str(work_dir / "fixture-manifest.json"),
            "--backend",
            "cpu",
            "--precision",
            "fp32",
            "--dump-output-bin",
            str(out_bin),
            "--dump-output-json",
            str(out_json),
            "--json-out",
            str(report_json),
        ],
        cwd=str(REPO),
        check=True,
        capture_output=True,
        text=True,
    )
    meta = json.loads(out_json.read_text(encoding="utf-8"))
    report = json.loads(report_json.read_text(encoding="utf-8"))
    return np.fromfile(out_bin, dtype=np.float32).reshape(tuple(meta["shape"])), report


def _decode_python(
    encoded: np.ndarray, encoded_lengths: np.ndarray, *, runtime_dir: Path, weights_npz: Path
) -> tuple[list[int], str]:
    weights = dict(np.load(weights_npz))
    embed = weights["decoder.prediction.embed.weight"]
    hidden = 640
    l1_w, l1_r, l1_b = weights["onnx::LSTM_205"], weights["onnx::LSTM_206"], weights["onnx::LSTM_207"]
    l2_w, l2_r, l2_b = weights["onnx::LSTM_225"], weights["onnx::LSTM_226"], weights["onnx::LSTM_227"]
    enc_w, enc_b = weights["onnx::MatMul_228"], weights["joint.enc.bias"]
    pred_w, pred_b = weights["onnx::MatMul_229"], weights["joint.pred.bias"]
    joint_w, joint_b = weights["onnx::MatMul_230"], weights["joint.joint_net.2.bias"]
    vocab = (runtime_dir / "vocab.txt").read_text(encoding="utf-8").strip().split("\n")

    def lstm_step(x: np.ndarray, h: np.ndarray, c: np.ndarray, w: np.ndarray, r: np.ndarray, b: np.ndarray):
        gates = x @ w[0].T + h @ r[0].T + b[0, : 4 * hidden]
        i = 1 / (1 + np.exp(-gates[:, :hidden]))
        o = 1 / (1 + np.exp(-gates[:, hidden : 2 * hidden]))
        f = 1 / (1 + np.exp(-gates[:, 2 * hidden : 3 * hidden]))
        u = np.tanh(gates[:, 3 * hidden :])
        c_next = f * c + i * u
        return o * np.tanh(c_next), c_next

    valid = max(int(np.asarray(encoded_lengths).flat[0]), 1)
    enc_frames = np.asarray(encoded, dtype=np.float32).transpose(0, 2, 1)[:, :valid, :]
    h1 = c1 = h2 = c2 = np.zeros((1, hidden), dtype=np.float32)
    tokens: list[int] = []
    for frame_index in range(enc_frames.shape[1]):
        enc_proj = enc_frames[0, frame_index].reshape(1, 1024) @ enc_w + enc_b
        emitted = 0
        while emitted < 10:
            pred = np.zeros((1, hidden), dtype=np.float32) if not tokens else embed[[tokens[-1]]]
            h1, c1 = lstm_step(pred, h1, c1, l1_w, l1_r, l1_b)
            h2, c2 = lstm_step(h1, h2, c2, l2_w, l2_r, l2_b)
            pred_proj = h2 @ pred_w + pred_b
            logits = np.maximum(0, enc_proj + pred_proj) @ joint_w + joint_b
            token = int(np.argmax(logits[0]))
            if token == 0:
                break
            tokens.append(token)
            emitted += 1
    text = " ".join(vocab[token] for token in tokens[:80] if token < len(vocab))
    return tokens, text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, default=REPO / ".tmp/nemotron-dual-export-fresh")
    parser.add_argument(
        "--audio-path", type=Path, default=REPO / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"
    )
    parser.add_argument(
        "--bench-binary",
        type=Path,
        default=REPO / ".tmp/build-nemotron-ggml-encoder-bench-test/nemotron-ggml-encoder-bench",
    )
    parser.add_argument("--seam-dir", type=Path, default=REPO / ".tmp/ggml-pure-enc")
    parser.add_argument(
        "--decoder-weights", type=Path, default=REPO / ".tmp/ggml-pure-decoder-weights/decoder_weights.npz"
    )
    parser.add_argument("--converter", type=Path, default=REPO / "tools/convert_nemotron_encoder_to_ggml.py")
    parser.add_argument("--work-dir", type=Path, default=REPO / ".tmp/ggml-preencode-proof")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_json or args.work_dir / "result.json"
    encoder_model = args.runtime_dir / "encoder-step0" / "encoder-model.onnx"
    remainder_model = args.runtime_dir / "encoder-step0" / "encoder-ggml-preencode-remainder.onnx"
    _write_remainder_model(encoder_model, remainder_model)
    for item in PREENCODE_GGML_NODES:
        _ensure_single_node_seam(
            encoder_model=encoder_model,
            converter=args.converter,
            seam_dir=args.seam_dir,
            node_name=item["node"],
            seam_name=item["seam"],
        )

    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    t = time.perf_counter()
    audio = _load_pcm_wav(args.audio_path, sample_rate=16000)
    audio_duration_s = float(audio.shape[0]) / 16000.0
    preprocessor = _StandaloneNemoLogMelPreprocessor(features_size=128, sample_rate=16000)
    features, feature_lengths = preprocessor(audio[None, :], np.array([audio.shape[0]], dtype=np.int64))
    features = features.astype(np.float32, copy=False)
    timings["feature_extract_s"] = time.perf_counter() - t

    tensors: dict[str, np.ndarray] = {}
    reports: dict[str, dict[str, object]] = {}

    # The exported pre_encode conv pads only the final/features axis by +3 before
    # each stride-2 conv in this path. For this full fixture clip, validity masks
    # are all-true for these early tensors, so the Mul mask inputs equal the prior
    # activation tensors.
    conv0_input = _pad_conv_stride2_input(features.transpose(0, 2, 1)[:, None, :, :])
    conv0, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[0]["seam"],
        input_name=PREENCODE_GGML_NODES[0]["input"],
        input_array=conv0_input,
        work_dir=args.work_dir / "00-conv0",
    )
    tensors[PREENCODE_GGML_NODES[0]["output"]] = conv0
    reports[PREENCODE_GGML_NODES[0]["node"]] = report

    relu1, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[1]["seam"],
        input_name=PREENCODE_GGML_NODES[1]["input"],
        input_array=conv0,
        work_dir=args.work_dir / "01-relu1",
    )
    tensors[PREENCODE_GGML_NODES[1]["output"]] = relu1
    reports[PREENCODE_GGML_NODES[1]["node"]] = report

    conv2, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[2]["seam"],
        input_name=PREENCODE_GGML_NODES[2]["input"],
        input_array=_pad_conv_stride2_input(relu1),
        work_dir=args.work_dir / "02-conv2",
    )
    tensors[PREENCODE_GGML_NODES[2]["output"]] = conv2
    reports[PREENCODE_GGML_NODES[2]["node"]] = report

    conv3, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[3]["seam"],
        input_name=PREENCODE_GGML_NODES[3]["input"],
        input_array=conv2,
        work_dir=args.work_dir / "03-conv3",
    )
    tensors[PREENCODE_GGML_NODES[3]["output"]] = conv3
    reports[PREENCODE_GGML_NODES[3]["node"]] = report

    relu1_1, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[4]["seam"],
        input_name=PREENCODE_GGML_NODES[4]["input"],
        input_array=conv3,
        work_dir=args.work_dir / "04-relu1_1",
    )
    tensors[PREENCODE_GGML_NODES[4]["output"]] = relu1_1
    reports[PREENCODE_GGML_NODES[4]["node"]] = report

    conv5, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[5]["seam"],
        input_name=PREENCODE_GGML_NODES[5]["input"],
        input_array=_pad_conv_stride2_input(relu1_1),
        work_dir=args.work_dir / "05-conv5",
    )
    tensors[PREENCODE_GGML_NODES[5]["output"]] = conv5
    reports[PREENCODE_GGML_NODES[5]["node"]] = report

    conv6, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[6]["seam"],
        input_name=PREENCODE_GGML_NODES[6]["input"],
        input_array=conv5,
        work_dir=args.work_dir / "06-conv6",
    )
    tensors[PREENCODE_GGML_NODES[6]["output"]] = conv6
    reports[PREENCODE_GGML_NODES[6]["node"]] = report

    relu1_2, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[7]["seam"],
        input_name=PREENCODE_GGML_NODES[7]["input"],
        input_array=conv6,
        work_dir=args.work_dir / "07-relu1_2",
    )
    tensors[PREENCODE_GGML_NODES[7]["output"]] = relu1_2
    reports[PREENCODE_GGML_NODES[7]["node"]] = report

    # /pre_encode/Reshape is pure shape plumbing:
    #   relu1_2 [B,C,T,F] -> Transpose [B,T,C,F] -> Reshape [B,T,C*F]
    matmul_input = relu1_2.transpose(0, 2, 1, 3).reshape(relu1_2.shape[0], relu1_2.shape[2], -1)
    matmul, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[8]["seam"],
        input_name=PREENCODE_GGML_NODES[8]["input"],
        input_array=matmul_input,
        work_dir=args.work_dir / "08-preencode-out-matmul",
    )
    tensors[PREENCODE_GGML_NODES[8]["output"]] = matmul
    reports[PREENCODE_GGML_NODES[8]["node"]] = report

    preencode_out, report = _run_ggml(
        bench_binary=args.bench_binary,
        seam_path=args.seam_dir / PREENCODE_GGML_NODES[9]["seam"],
        input_name=PREENCODE_GGML_NODES[9]["input"],
        input_array=matmul,
        work_dir=args.work_dir / "09-preencode-out-add",
    )
    tensors[PREENCODE_GGML_NODES[9]["output"]] = preencode_out
    reports[PREENCODE_GGML_NODES[9]["node"]] = report
    timings["ggml_preencode_stack_s"] = time.perf_counter() - t - timings["feature_extract_s"]

    t = time.perf_counter()
    import onnxruntime as ort

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(remainder_model), sess_options=session_options, providers=["CPUExecutionProvider"]
    )
    timings["remainder_session_init_s"] = time.perf_counter() - t

    t = time.perf_counter()
    feeds = {
        "audio_signal": features,
        "length": np.array([features.shape[2]], dtype=np.int64),
        "cache_last_channel": np.zeros((1, 24, 56, 1024), dtype=np.float32),
        "cache_last_time": np.zeros((1, 24, 1024, 8), dtype=np.float32),
        "cache_last_channel_len": np.zeros((1,), dtype=np.int64),
        **tensors,
    }
    encoded, encoded_lengths, *_ = session.run(
        [
            "outputs",
            "encoded_lengths",
            "cache_last_channel_next",
            "cache_last_time_next",
            "cache_last_channel_next_len",
        ],
        feeds,
    )
    timings["remainder_run_s"] = time.perf_counter() - t
    session = None
    gc.collect()

    t = time.perf_counter()
    tokens, text = _decode_python(
        encoded, encoded_lengths, runtime_dir=args.runtime_dir, weights_npz=args.decoder_weights
    )
    timings["python_decoder_s"] = time.perf_counter() - t

    total_s = time.perf_counter() - t0
    kernel_median_s = sum(float(report["row"]["median_wall_seconds"]) for report in reports.values())
    result = {
        "audio_path": str(args.audio_path),
        "audio_duration_s": audio_duration_s,
        "ggml_ops_executed": len(PREENCODE_GGML_NODES),
        "ggml_nodes": [item["node"] for item in PREENCODE_GGML_NODES],
        "ggml_output_shapes": {name: list(value.shape) for name, value in tensors.items()},
        "ggml_kernel_median_s": kernel_median_s,
        "power_source": next(iter(reports.values())).get("power_source") if reports else None,
        "cpu_scaling_governor": next(iter(reports.values())).get("cpu_scaling_governor") if reports else None,
        "platform_profile": next(iter(reports.values())).get("platform_profile") if reports else None,
        "encoded_shape": list(encoded.shape),
        "encoded_lengths": encoded_lengths.tolist(),
        "token_count": len(tokens),
        "tokens": tokens[:80],
        "text": text[:400],
        "timings_s": timings,
        "total_wall_s": total_s,
        "total_rtf": total_s / audio_duration_s,
        "steady_wall_excluding_session_init_s": total_s - timings["remainder_session_init_s"],
        "steady_rtf_excluding_session_init": (total_s - timings["remainder_session_init_s"]) / audio_duration_s,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not tokens:
        raise SystemExit("ggml preencode path produced zero tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
