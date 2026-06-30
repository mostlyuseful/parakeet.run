#!/usr/bin/env python3
"""Prepare a full Parakeet model directory with stacked Vulkan rewrites applied to encoder-model.onnx."""

from __future__ import annotations

import argparse
from pathlib import Path

from parakeet_run.vulkan_stacked_rewrite import (
    STACKED_REWRITE_PRESETS,
    parse_layer_selection,
    prepare_stacked_vulkan_model_dir,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--encoder-source-model", type=Path)
    parser.add_argument(
        "--rewrite-preset",
        choices=STACKED_REWRITE_PRESETS,
        default="safe",
        help="named rewrite selection preset; default keeps only performance-positive rewrites",
    )
    parser.add_argument("--skip-elementwise-fusion", action="store_true")
    parser.add_argument(
        "--include-projection-add-fusion",
        action="store_true",
        help="opt into plain projection Add custom-op fusion; disabled by default because it is not a proven win",
    )
    parser.add_argument("--skip-multi-output-silu-fusion", action="store_true")
    parser.add_argument(
        "--skip-residual-add-layernorm-fusion",
        action="store_true",
        help="opt into residual Add -> LayerNormalization custom-op rewrite; disabled by default in safe profile",
    )
    parser.add_argument("--skip-attention-layout-fusion", action="store_true")
    parser.add_argument(
        "--include-attention-masked-softmax-fusion",
        action="store_true",
        help="opt into the audited attention score Where->Softmax->Where custom-op rewrite prototype",
    )
    parser.add_argument(
        "--include-layer-island-fusion",
        action="store_true",
        help="opt into the prototype large-region VulkanEncoderLayerBlock rewrite",
    )
    parser.add_argument(
        "--include-attention-block-island-fusion",
        action="store_true",
        help="opt into the prototype large-region VulkanEncoderAttentionBlock rewrite",
    )
    parser.add_argument(
        "--include-layers",
        help="restrict rewrites to encoder layer numbers/ranges, e.g. '0,2,4-6'; omits non-layer patterns",
    )
    args = parser.parse_args()

    result = prepare_stacked_vulkan_model_dir(
        args.model_dir,
        args.output_dir,
        encoder_source_model=args.encoder_source_model,
        rewrite_preset=args.rewrite_preset,
        include_elementwise_fusion=False if args.skip_elementwise_fusion else None,
        include_projection_add_fusion=True if args.include_projection_add_fusion else None,
        include_multi_output_silu_fusion=False if args.skip_multi_output_silu_fusion else None,
        include_residual_layernorm_fusion=False if args.skip_residual_add_layernorm_fusion else None,
        include_attention_layout_fusion=False if args.skip_attention_layout_fusion else None,
        include_attention_masked_softmax_fusion=True if args.include_attention_masked_softmax_fusion else None,
        include_layer_island_fusion=True if args.include_layer_island_fusion else None,
        include_attention_block_island_fusion=True if args.include_attention_block_island_fusion else None,
        include_layers=parse_layer_selection(args.include_layers),
    )
    print(f"prepared model dir: {result.output_model_dir}")
    print(f"rewrite preset: {args.rewrite_preset}")
    print(f"include layers: {args.include_layers or '<all>'}")
    print(f"elementwise rewritten nodes: {result.elementwise_rewrite.rewritten_nodes}")
    print(f"elementwise rewritten op counts: {result.elementwise_rewrite.rewritten_op_counts}")
    print(f"multi-output rewritten nodes: {result.multi_output_rewrite.rewritten_nodes}")
    print(f"multi-output rewritten op counts: {result.multi_output_rewrite.rewritten_op_counts}")
    print(f"residual-layernorm rewritten nodes: {result.residual_layernorm_rewrite.rewritten_nodes}")
    print(f"residual-layernorm rewritten op counts: {result.residual_layernorm_rewrite.rewritten_op_counts}")
    print(f"attention-layout rewritten nodes: {result.attention_layout_rewrite.rewritten_nodes}")
    print(f"attention-masked-softmax rewritten nodes: {result.attention_masked_softmax_rewrite.rewritten_nodes}")
    print(
        f"attention-masked-softmax rewritten op counts: {result.attention_masked_softmax_rewrite.rewritten_op_counts}"
    )
    print(f"layer-island rewritten nodes: {result.layer_island_rewrite.rewritten_nodes}")
    print(f"layer-island rewritten op counts: {result.layer_island_rewrite.rewritten_op_counts}")
    print(f"attention-block-island rewritten nodes: {result.attention_block_island_rewrite.rewritten_nodes}")
    print(f"attention-block-island rewritten op counts: {result.attention_block_island_rewrite.rewritten_op_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
