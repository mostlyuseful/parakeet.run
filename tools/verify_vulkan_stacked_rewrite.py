#!/usr/bin/env python
"""Prepare the stacked Vulkan rewrite model and verify combined profiling/parity."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from verify_vulkan_encoder_assignment import create_encoder_inputs, parse_kernel_events, resolve_encoder_model

from parakeet_run.vulkan_expanded_reference_parity import verify_expanded_reference_parity
from parakeet_run.vulkan_stacked_rewrite import (
    STACKED_REWRITE_PRESETS,
    parse_layer_selection,
    prepare_stacked_vulkan_model_dir,
)
from parakeet_run.vulkan_verify import (
    CPU_EXECUTION_PROVIDER,
    VULKAN_EXECUTION_PROVIDER,
    custom_ops_in_model,
    ensure_custom_op_coverage,
    ensure_provider_available,
    session_providers_for,
)

FUSED_OPS = {
    "VulkanProjectionFusedAdd",
    "VulkanProjectionFusedMul",
    "VulkanProjectionFusedSiluKeepMatMul",
    "VulkanProjectionAttentionMatMul",
    "VulkanResidualAddLayerNorm",
    "VulkanAttentionMaskedSoftmax",
    "VulkanEncoderLayerBlock",
    "VulkanEncoderAttentionBlock",
}
FOLDED_REWRITE_OPS = {"MulFoldedIntoMatMul", "MulVectorFoldedIntoMatMul"}
_CUSTOM_OP_IMPL_MISSING_RE = re.compile(r"Could not find an implementation for ([A-Za-z0-9_]+)\(1\)")


def _default_model_path() -> str | None:
    return os.environ.get("PARAKEET_TEST_MODEL_PATH")


_UNREGISTERED_CUSTOM_OP_RE = re.compile(r"com\.microsoft:([A-Za-z0-9_]+)\(-1\) is not a registered function/op")


def _run_session(
    *,
    model_path: Path,
    providers: list[str],
    inputs: dict[str, np.ndarray],
    profile: bool,
) -> tuple[list[np.ndarray], tuple[str, ...], Path | None]:
    import onnxruntime as ort

    session_options = ort.SessionOptions()
    session_options.enable_profiling = profile
    try:
        session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
    except Exception as exc:
        message = str(exc)
        match = _UNREGISTERED_CUSTOM_OP_RE.search(message)
        if match is not None:
            custom_ops = custom_ops_in_model(model_path)
            raise SystemExit(
                "installed ONNX Runtime wheel is missing a required custom op for "
                f"{model_path}: {match.group(1)}; model custom ops={list(custom_ops)}; "
                "use a raw/reference model, disable the emitting rewrite, or rebuild the ORT patch queue"
            ) from exc
        raise
    outputs = session.run(None, inputs)
    profile_path = Path(session.end_profiling()) if profile else None
    return outputs, tuple(session.get_providers()), profile_path


def _max_abs_errors(reference: list[np.ndarray], actual: list[np.ndarray]) -> list[float]:
    if len(reference) != len(actual):
        raise SystemExit(f"output count mismatch: reference={len(reference)} actual={len(actual)}")
    return [float(np.max(np.abs(ref - got))) for ref, got in zip(reference, actual, strict=True)]


def _split_elementwise_rewrite_counts(op_counts: dict[str, int]) -> dict[str, dict[str, int]]:
    return {
        "folded": {key: value for key, value in op_counts.items() if key in FOLDED_REWRITE_OPS},
        "custom_ops": {key: value for key, value in op_counts.items() if key not in FOLDED_REWRITE_OPS},
    }


def _gated_skip_counts(skipped_reasons: dict[str, int]) -> dict[str, int]:
    return {key: value for key, value in skipped_reasons.items() if "disabled" in key or "selector" in key}


def _model_contains_vulkan_custom_ops(model_path: Path) -> bool:
    model = onnx.load(str(model_path), load_external_data=False)
    return any(node.domain == "com.microsoft" and node.op_type in FUSED_OPS for node in model.graph.node)


def verify_stacked_rewrite(
    *,
    model_path: Path,
    provider: str,
    frames: int,
    batch: int,
    keep_profile: bool,
    rewritten_model_dir_out: Path | None,
    encoder_source_model: Path | None,
    rewrite_preset: str,
    include_elementwise_fusion: bool | None,
    include_projection_add_fusion: bool | None,
    include_multi_output_silu_fusion: bool | None,
    include_residual_layernorm_fusion: bool | None,
    include_attention_layout_fusion: bool | None,
    include_attention_masked_softmax_fusion: bool | None,
    include_layer_island_fusion: bool | None,
    include_attention_block_island_fusion: bool | None,
    include_layers: frozenset[int] | None,
    rtol: float,
    atol: float,
    expanded_reference_only: bool,
) -> dict[str, Any]:
    if not expanded_reference_only:
        ensure_provider_available(provider)

    resolved = resolve_encoder_model(model_path)
    reference_model = encoder_source_model if encoder_source_model is not None else resolved
    model_dir = resolved.parent
    inputs = create_encoder_inputs(batch=batch, frames=frames)

    with tempfile.TemporaryDirectory(prefix="vk-stacked-rewrite-") as tmp_dir:
        temp_output_dir = Path(tmp_dir) / "stacked-model"
        output_dir = rewritten_model_dir_out or temp_output_dir
        result = prepare_stacked_vulkan_model_dir(
            model_dir,
            output_dir,
            encoder_source_model=encoder_source_model,
            rewrite_preset=rewrite_preset,
            include_elementwise_fusion=include_elementwise_fusion,
            include_projection_add_fusion=include_projection_add_fusion,
            include_multi_output_silu_fusion=include_multi_output_silu_fusion,
            include_residual_layernorm_fusion=include_residual_layernorm_fusion,
            include_attention_layout_fusion=include_attention_layout_fusion,
            include_attention_masked_softmax_fusion=include_attention_masked_softmax_fusion,
            include_layer_island_fusion=include_layer_island_fusion,
            include_attention_block_island_fusion=include_attention_block_island_fusion,
            include_layers=include_layers,
        )
        rewritten_model_path = output_dir / "encoder-model.onnx"
        rewritten_model = onnx.load(str(rewritten_model_path), load_external_data=False)
        expected_op_counts = dict(
            sorted(
                Counter(node.op_type for node in rewritten_model.graph.node if node.domain == "com.microsoft").items()
            )
        )
        if rewritten_model_dir_out is None:
            report_output_dir = Path("<temporary>")
        else:
            report_output_dir = output_dir

        if expanded_reference_only:
            expanded_reference_parity = verify_expanded_reference_parity(
                model_dir,
                output_dir,
                batch=batch,
                frames=frames,
                rtol=rtol,
                atol=atol,
            )
            custom_op_coverage = {"emitted": (), "registered": (), "missing": ()}
            cpu_session_providers = (CPU_EXECUTION_PROVIDER,)
            provider_session_providers = (CPU_EXECUTION_PROVIDER,)
            provider_outputs = [np.zeros(shape, dtype=np.float32) for shape in expanded_reference_parity.output_shapes]
            max_abs_errors = list(expanded_reference_parity.max_abs_errors)
            kernel_events = ()
            kept_profile_path = None
        else:
            custom_op_coverage = ensure_custom_op_coverage(model_path=rewritten_model_path, provider=provider)
            reference_providers = [CPU_EXECUTION_PROVIDER]
            if _model_contains_vulkan_custom_ops(reference_model):
                reference_providers = session_providers_for(provider)
            cpu_outputs, cpu_session_providers, _ = _run_session(
                model_path=reference_model,
                providers=reference_providers,
                inputs=inputs,
                profile=False,
            )
            provider_outputs, provider_session_providers, profile_path = _run_session(
                model_path=rewritten_model_path,
                providers=session_providers_for(provider),
                inputs=inputs,
                profile=True,
            )
            for expected, actual in zip(cpu_outputs, provider_outputs, strict=True):
                np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
            max_abs_errors = _max_abs_errors(cpu_outputs, provider_outputs)
            assert profile_path is not None
            kernel_events = parse_kernel_events(profile_path)
            if keep_profile:
                kept_profile_path = profile_path
            else:
                profile_path.unlink(missing_ok=True)
                kept_profile_path = None
            expanded_reference_parity = None

    fused_events = [event for event in kernel_events if event.op_name in FUSED_OPS]
    fused_provider_counts = Counter(event.provider for event in fused_events)
    fused_op_counts = Counter(event.op_name for event in fused_events)
    if not expanded_reference_only and provider != CPU_EXECUTION_PROVIDER:
        for op_name in sorted(FUSED_OPS):
            expected_count = expected_op_counts.get(op_name, 0)
            observed_count = sum(1 for event in fused_events if event.op_name == op_name and event.provider == provider)
            if observed_count != expected_count:
                raise SystemExit(
                    f"expected {expected_count} {op_name} kernels on {provider}, observed {observed_count}; "
                    f"counts={dict(sorted(fused_op_counts.items()))}"
                )

    return {
        "provider": provider,
        "rewrite_preset": rewrite_preset,
        "expanded_reference_only": expanded_reference_only,
        "include_layers": sorted(include_layers) if include_layers is not None else None,
        "frames": frames,
        "batch": batch,
        "rewritten_model_dir": str(report_output_dir),
        "elementwise_rewrite": {
            "rewritten_nodes": result.elementwise_rewrite.rewritten_nodes,
            "rewritten_op_counts": result.elementwise_rewrite.rewritten_op_counts,
            "rewrite_count_breakdown": _split_elementwise_rewrite_counts(
                result.elementwise_rewrite.rewritten_op_counts
            ),
            "skipped_candidates": result.elementwise_rewrite.skipped_candidates,
            "skipped_reasons": result.elementwise_rewrite.skipped_reasons,
            "gated_skip_reasons": _gated_skip_counts(result.elementwise_rewrite.skipped_reasons),
        },
        "multi_output_rewrite": {
            "rewritten_nodes": result.multi_output_rewrite.rewritten_nodes,
            "rewritten_op_counts": result.multi_output_rewrite.rewritten_op_counts,
            "skipped_candidates": result.multi_output_rewrite.skipped_candidates,
            "skipped_reasons": result.multi_output_rewrite.skipped_reasons,
        },
        "residual_layernorm_rewrite": {
            "rewritten_nodes": result.residual_layernorm_rewrite.rewritten_nodes,
            "rewritten_op_counts": result.residual_layernorm_rewrite.rewritten_op_counts,
            "skipped_candidates": result.residual_layernorm_rewrite.skipped_candidates,
            "skipped_reasons": result.residual_layernorm_rewrite.skipped_reasons,
        },
        "attention_layout_rewrite": {
            "rewritten_nodes": result.attention_layout_rewrite.rewritten_nodes,
            "skipped_candidates": result.attention_layout_rewrite.skipped_candidates,
            "skipped_reasons": result.attention_layout_rewrite.skipped_reasons,
        },
        "attention_masked_softmax_rewrite": {
            "rewritten_nodes": result.attention_masked_softmax_rewrite.rewritten_nodes,
            "rewritten_op_counts": result.attention_masked_softmax_rewrite.rewritten_op_counts,
            "skipped_candidates": result.attention_masked_softmax_rewrite.skipped_candidates,
            "skipped_reasons": result.attention_masked_softmax_rewrite.skipped_reasons,
        },
        "layer_island_rewrite": {
            "rewritten_nodes": result.layer_island_rewrite.rewritten_nodes,
            "rewritten_op_counts": result.layer_island_rewrite.rewritten_op_counts,
            "skipped_candidates": result.layer_island_rewrite.skipped_candidates,
            "skipped_reasons": result.layer_island_rewrite.skipped_reasons,
        },
        "attention_block_island_rewrite": {
            "rewritten_nodes": result.attention_block_island_rewrite.rewritten_nodes,
            "rewritten_op_counts": result.attention_block_island_rewrite.rewritten_op_counts,
            "skipped_candidates": result.attention_block_island_rewrite.skipped_candidates,
            "skipped_reasons": result.attention_block_island_rewrite.skipped_reasons,
        },
        "custom_op_coverage": {
            "emitted": list(custom_op_coverage["emitted"]),
            "registered": list(custom_op_coverage["registered"]),
            "missing": list(custom_op_coverage["missing"]),
        },
        "expanded_reference_parity": (
            None
            if expanded_reference_parity is None
            else {
                "source_reference_model_path": str(expanded_reference_parity.source_reference_model_path),
                "rewritten_reference_model_path": str(expanded_reference_parity.rewritten_reference_model_path),
                "input_names": list(expanded_reference_parity.input_names),
                "output_shapes": [list(shape) for shape in expanded_reference_parity.output_shapes],
                "max_abs_errors": list(expanded_reference_parity.max_abs_errors),
            }
        ),
        "expected_fused_op_counts": expected_op_counts,
        "cpu_session_providers": cpu_session_providers,
        "provider_session_providers": provider_session_providers,
        "output_shapes": [tuple(int(dim) for dim in output.shape) for output in provider_outputs],
        "max_abs_errors": max_abs_errors,
        "total_kernel_events": len(kernel_events),
        "fused_kernel_events": len(fused_events),
        "fused_provider_counts": dict(sorted(fused_provider_counts.items())),
        "fused_op_counts": dict(sorted(fused_op_counts.items())),
        "profile_path": str(kept_profile_path) if kept_profile_path is not None else None,
    }


def report_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Vulkan stacked rewrite profile",
        "",
        (
            "This report prepares one temporary model directory with the projection-fusion rewrites and the audited "
            "attention-layout rewrite applied together, then verifies either provider-backed parity/profiling or "
            "CPU-expanded-reference parity for rewrite scaffolds that do not have native runtime support yet."
        ),
        "",
        "## Rewrite summary",
        "",
        f"- rewrite preset: `{report.get('rewrite_preset', 'unknown')}`",
        f"- expanded-reference-only: `{report.get('expanded_reference_only', False)}`",
        f"- include layers: `{report.get('include_layers') or '<all>'}`",
        f"- elementwise rewritten nodes: `{report['elementwise_rewrite']['rewritten_nodes']}`",
        f"- elementwise op counts: `{report['elementwise_rewrite']['rewritten_op_counts']}`",
        f"- elementwise folded counts: "
        f"`{report['elementwise_rewrite'].get('rewrite_count_breakdown', {}).get('folded', {})}`",
        f"- elementwise custom-op counts: "
        f"`{report['elementwise_rewrite'].get('rewrite_count_breakdown', {}).get('custom_ops', {})}`",
        f"- elementwise gated skips: `{report['elementwise_rewrite'].get('gated_skip_reasons', {})}`",
        f"- multi-output rewritten nodes: `{report['multi_output_rewrite']['rewritten_nodes']}`",
        f"- residual layernorm rewritten nodes: `{report['residual_layernorm_rewrite']['rewritten_nodes']}`",
        f"- attention-layout rewritten nodes: `{report['attention_layout_rewrite']['rewritten_nodes']}`",
        (
            "- attention-masked-softmax rewritten nodes: "
            f"`{report['attention_masked_softmax_rewrite']['rewritten_nodes']}`"
        ),
        (f"- layer-island rewritten nodes: `{report['layer_island_rewrite']['rewritten_nodes']}`"),
        (f"- attention-block-island rewritten nodes: `{report['attention_block_island_rewrite']['rewritten_nodes']}`"),
        f"- emitted custom ops: `{report.get('custom_op_coverage', {}).get('emitted', [])}`",
        f"- registered custom ops: `{report.get('custom_op_coverage', {}).get('registered', [])}`",
        f"- expected fused op counts: `{report['expected_fused_op_counts']}`",
        "",
        "## Profiling",
        "",
        f"- fused kernel events: `{report['fused_kernel_events']}`",
        f"- fused provider counts: `{report['fused_provider_counts']}`",
        f"- fused op counts: `{report['fused_op_counts']}`",
        f"- max abs errors: `{report['max_abs_errors']}`",
        f"- expanded reference parity: `{report.get('expanded_reference_parity')}`",
        "",
        "This is a graph-rewrite verification point, not an end-to-end ASR RTF benchmark.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", nargs="?", default=_default_model_path())
    parser.add_argument("--provider", default=VULKAN_EXECUTION_PROVIDER)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--rewritten-model-dir-out", type=Path)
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
        help=(
            "skip residual Add + LayerNormalization rewrite; disabled in safe preset "
            "unless opt-in is explicit elsewhere"
        ),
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
    parser.add_argument("--json-out", type=Path, default=Path("docs/vulkan-stacked-rewrite-profile.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("docs/vulkan-stacked-rewrite-profile.md"))
    parser.add_argument("--keep-profile", action="store_true")
    parser.add_argument(
        "--expanded-reference-only",
        action="store_true",
        help=(
            "verify CPU-expanded-reference parity only; useful before the emitted custom op has native runtime support"
        ),
    )
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path:
        raise SystemExit("model_path is required or set PARAKEET_TEST_MODEL_PATH")
    report = verify_stacked_rewrite(
        model_path=Path(args.model_path),
        provider=args.provider,
        frames=args.frames,
        batch=args.batch,
        keep_profile=args.keep_profile,
        rewritten_model_dir_out=args.rewritten_model_dir_out,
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
        rtol=args.rtol,
        atol=args.atol,
        expanded_reference_only=args.expanded_reference_only,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.write_text(report_to_markdown(report))
    print(f"fused_kernel_events: {report['fused_kernel_events']}")
    print(f"fused_provider_counts: {report['fused_provider_counts']}")
    print(f"fused_op_counts: {report['fused_op_counts']}")
    print(f"max_abs_errors: {report['max_abs_errors']}")
    print(f"Wrote JSON report: {args.json_out}")
    print(f"Wrote Markdown report: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
