#!/usr/bin/env python3
"""Evaluate the standalone encoder bridge using onnx-asr's built-in TDT decoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import load_parakeet_onnx_asr_model
from parakeet_run.providers import resolve_onnxruntime_providers
from parakeet_run.vulkan_encoder_bridge import (
    extract_encoder_bridge_inputs,
    run_numpy_encoder_bridge,
    run_vulkan_encoder_bridge,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", default="tests/fixtures/librispeech_dummy_1272-128104-0000.wav")
    parser.add_argument("--model", default=".tmp/clean-path-cpu-reference")
    parser.add_argument("--weights", default=".tmp/encoder-floor-weights-0048")
    parser.add_argument("--mapping", default=".tmp/encoder-layer-weight-mapping.json")
    parser.add_argument("--runtime", choices=("numpy", "vulkan", "both"), default="both")
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    model_path = Path(args.model)
    weight_dir = Path(args.weights)
    mapping_path = Path(args.mapping)

    providers = resolve_onnxruntime_providers(Provider.cpu).providers
    adapter = load_parakeet_onnx_asr_model(
        model_path=model_path,
        precision=Precision.fp32,
        providers=list(providers),
    )
    ort_transcript = str(adapter.recognize(str(audio_path)))

    bridge = extract_encoder_bridge_inputs(
        audio_path=audio_path,
        model_path=model_path,
        precision=Precision.fp32,
        provider=Provider.cpu,
    )
    report = {
        "audio": str(audio_path),
        "runtime": args.runtime,
        "subsampled_features_shape": list(map(int, bridge.subsampled_features.shape)),
        "pos_enc_shape": list(map(int, bridge.pos_enc.shape)),
        "encoder_outputs_shape": list(map(int, bridge.encoder_outputs.shape)),
        "encoder_lengths": [int(x) for x in bridge.encoder_lengths.tolist()],
        "ort_transcript": ort_transcript,
    }

    if args.runtime in {"numpy", "both"}:
        numpy_result = run_numpy_encoder_bridge(
            audio_path=audio_path,
            model_path=model_path,
            weight_dir=weight_dir,
            precision=Precision.fp32,
            provider=Provider.cpu,
        )
        report["numpy_bridge_transcript"] = numpy_result.transcript
        report["numpy_transcript_exact_match"] = numpy_result.transcript == ort_transcript
        report["numpy_vs_ort_encoder_max_abs_diff"] = float(
            np.max(np.abs(numpy_result.encoder_outputs - bridge.encoder_outputs))
        )

    if args.runtime in {"vulkan", "both"}:
        vulkan_result = run_vulkan_encoder_bridge(
            audio_path=audio_path,
            model_path=model_path,
            weight_dir=weight_dir,
            mapping_path=mapping_path,
            precision=Precision.fp32,
            provider=Provider.cpu,
        )
        report["vulkan_bridge_transcript"] = vulkan_result.transcript
        report["vulkan_transcript_exact_match"] = vulkan_result.transcript == ort_transcript
        report["vulkan_vs_ort_encoder_max_abs_diff"] = float(
            np.max(np.abs(vulkan_result.encoder_outputs - bridge.encoder_outputs))
        )

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    print(f"audio: {audio_path}")
    print(f"subsampled features: {bridge.subsampled_features.shape}")
    print(f"pos enc: {bridge.pos_enc.shape}")
    print(f"encoder out: {bridge.encoder_outputs.shape}, lengths={bridge.encoder_lengths.tolist()}")
    print(f"ort transcript: {ort_transcript}")
    if args.runtime in {"numpy", "both"}:
        print(f"numpy vs ort encoder max abs diff: {report['numpy_vs_ort_encoder_max_abs_diff']:.2e}")
        print(f"numpy bridge transcript: {report['numpy_bridge_transcript']}")
        print(f"numpy exact transcript match: {report['numpy_transcript_exact_match']}")
    if args.runtime in {"vulkan", "both"}:
        print(f"vulkan vs ort encoder max abs diff: {report['vulkan_vs_ort_encoder_max_abs_diff']:.2e}")
        print(f"vulkan bridge transcript: {report['vulkan_bridge_transcript']}")
        print(f"vulkan exact transcript match: {report['vulkan_transcript_exact_match']}")


if __name__ == "__main__":
    main()
