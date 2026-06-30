#!/usr/bin/env python3
"""Compare standalone Vulkan encoder prefix layers against the exact NumPy encoder on real features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from parakeet_run.config import Precision, Provider
from parakeet_run.encoder_floor import ConformerEncoder, _layer_forward, _make_attn_mask, _make_conv_mask
from parakeet_run.standalone_vulkan_backend import run_vulkan_encoder_outputs
from parakeet_run.vulkan_encoder_bridge import extract_encoder_bridge_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", default="tests/fixtures/librispeech_dummy_1272-128104-0000.wav")
    parser.add_argument("--model", default=".tmp/clean-path-cpu-reference")
    parser.add_argument("--weights", default=".tmp/encoder-floor-weights-0048")
    parser.add_argument("--mapping", default=".tmp/encoder-layer-weight-mapping.json")
    parser.add_argument("--max-layers", type=int, default=24)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    audio_path = Path(args.audio)
    model_path = Path(args.model)
    weight_dir = Path(args.weights)
    mapping_path = Path(args.mapping)
    max_layers = max(1, min(24, int(args.max_layers)))

    bridge = extract_encoder_bridge_inputs(
        audio_path=audio_path,
        model_path=model_path,
        precision=Precision.fp32,
        provider=Provider.cpu,
    )
    encoder = ConformerEncoder.from_weight_dir(weight_dir)
    attn_mask = _make_attn_mask(bridge.subsampled_features.shape[1], bridge.encoder_lengths)
    conv_mask = _make_conv_mask(bridge.subsampled_features.shape[1], bridge.encoder_lengths)

    numpy_prefix_outputs: list[np.ndarray] = []
    x_np = np.asarray(bridge.subsampled_features, dtype=np.float32)
    for layer_idx in range(max_layers):
        x_np = _layer_forward(x_np, bridge.pos_enc, attn_mask, conv_mask, encoder.layers[layer_idx])
        numpy_prefix_outputs.append(np.asarray(x_np, dtype=np.float32).copy())

    rows: list[dict[str, object]] = []
    for layer_count in range(1, max_layers + 1):
        vk_out, vk_lengths = run_vulkan_encoder_outputs(
            subsampled_features=bridge.subsampled_features,
            encoder_lengths=bridge.encoder_lengths,
            weight_dir=weight_dir,
            mapping_path=mapping_path,
            num_layers=layer_count,
        )
        np_out = numpy_prefix_outputs[layer_count - 1]
        abs_diff = np.abs(vk_out - np_out)
        max_abs = float(abs_diff.max())
        mean_abs = float(abs_diff.mean())
        rel = float(max_abs / max(np.abs(np_out).max(), 1.0))
        rows.append(
            {
                "layer": layer_count,
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "relative_max_diff": rel,
                "lengths_match": bool(np.array_equal(vk_lengths, bridge.encoder_lengths)),
            }
        )

    report = {
        "audio": str(audio_path),
        "subsampled_features_shape": list(map(int, bridge.subsampled_features.shape)),
        "encoder_lengths": [int(x) for x in bridge.encoder_lengths.tolist()],
        "rows": rows,
    }

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    print(f"audio: {audio_path}")
    print(f"subsampled features: {bridge.subsampled_features.shape}")
    for row in rows:
        print(
            f"layer {row['layer']:2d}: max_abs={row['max_abs_diff']:.6f} "
            f"mean_abs={row['mean_abs_diff']:.6f} rel={row['relative_max_diff']:.6f} "
            f"lengths_match={row['lengths_match']}"
        )


if __name__ == "__main__":
    main()
