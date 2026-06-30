#!/usr/bin/env python
"""Rewrite the real encoder to Vulkan projection fused custom ops and verify profiling."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from verify_vulkan_encoder_assignment import (
    CPU_EXECUTION_PROVIDER,
    VULKAN_EXECUTION_PROVIDER,
    create_encoder_inputs,
    parse_kernel_events,
    resolve_encoder_model,
)

from parakeet_run.vulkan_projection_fusion import rewrite_projection_elementwise_fusion_model

FUSED_OPS = {"VulkanProjectionFusedAdd", "VulkanProjectionFusedMul"}


def _default_model_path() -> str | None:
    return os.environ.get("PARAKEET_TEST_MODEL_PATH")


def _parse_ops(value: str) -> set[str]:
    if value == "all":
        return {"Add", "Mul"}
    ops = {part.strip() for part in value.split(",") if part.strip()}
    unknown = ops - {"Add", "Mul"}
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown ops: {', '.join(sorted(unknown))}")
    if not ops:
        raise argparse.ArgumentTypeError("at least one op is required")
    return ops


def _prepare_rewritten_model(model_path: Path, output_path: Path, include_ops: set[str]) -> dict[str, Any]:
    source_data = model_path.with_name(model_path.name + ".data")
    if source_data.exists():
        target_data = output_path.with_name(output_path.name + ".data")
        if not target_data.exists():
            try:
                os.link(source_data, target_data)
            except OSError:
                target_data.write_bytes(source_data.read_bytes())
    result = rewrite_projection_elementwise_fusion_model(model_path, output_path, include_ops=include_ops)
    return {
        "input_model_path": str(result.input_model_path),
        "output_model_path": str(result.output_model_path),
        "rewritten_nodes": result.rewritten_nodes,
        "rewritten_op_counts": result.rewritten_op_counts,
        "skipped_candidates": result.skipped_candidates,
        "skipped_reasons": result.skipped_reasons,
    }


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
    session = ort.InferenceSession(str(model_path), sess_options=session_options, providers=providers)
    outputs = session.run(None, inputs)
    profile_path = Path(session.end_profiling()) if profile else None
    return outputs, tuple(session.get_providers()), profile_path


def _max_abs_errors(reference: list[np.ndarray], actual: list[np.ndarray]) -> list[float]:
    if len(reference) != len(actual):
        raise SystemExit(f"output count mismatch: reference={len(reference)} actual={len(actual)}")
    return [float(np.max(np.abs(ref - got))) for ref, got in zip(reference, actual, strict=True)]


def verify_rewritten_encoder(
    *,
    model_path: Path,
    provider: str,
    frames: int,
    batch: int,
    include_ops: set[str],
    keep_profile: bool,
    rewritten_model_out: Path | None,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if CPU_EXECUTION_PROVIDER not in available:
        raise SystemExit(f"{CPU_EXECUTION_PROVIDER} is required but not available; available={sorted(available)}")
    if provider not in available:
        raise SystemExit(f"{provider} is required but not available; available={sorted(available)}")

    resolved = resolve_encoder_model(model_path)
    inputs = create_encoder_inputs(batch=batch, frames=frames)

    with tempfile.TemporaryDirectory() as tmpdir:
        rewritten_path = rewritten_model_out or (Path(tmpdir) / "encoder-model.onnx")
        rewrite_result = _prepare_rewritten_model(resolved, rewritten_path, include_ops)
        if rewritten_model_out is None:
            rewrite_result["output_model_path"] = "<temporary>"
        cpu_outputs, cpu_session_providers, _ = _run_session(
            model_path=resolved,
            providers=[CPU_EXECUTION_PROVIDER],
            inputs=inputs,
            profile=False,
        )
        provider_outputs, provider_session_providers, profile_path = _run_session(
            model_path=rewritten_path,
            providers=[provider, CPU_EXECUTION_PROVIDER]
            if provider != CPU_EXECUTION_PROVIDER
            else [CPU_EXECUTION_PROVIDER],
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

    fused_events = [event for event in kernel_events if event.op_name in FUSED_OPS]
    fused_provider_counts = Counter(event.provider for event in fused_events)
    fused_op_counts = Counter(event.op_name for event in fused_events)
    if (
        provider != CPU_EXECUTION_PROVIDER
        and fused_provider_counts.get(provider, 0) != rewrite_result["rewritten_nodes"]
    ):
        raise SystemExit(
            f"expected {rewrite_result['rewritten_nodes']} fused kernels on {provider}, "
            f"observed {dict(sorted(fused_provider_counts.items()))}"
        )

    return {
        "provider": provider,
        "frames": frames,
        "batch": batch,
        "include_ops": sorted(include_ops),
        "rewrite": rewrite_result,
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
    rewrite = report["rewrite"]
    lines = [
        "# Vulkan projection fusion rewrite profile",
        "",
        "This report rewrites a temporary copy of the real encoder graph to the experimental fused custom ops and ",
        "verifies synthetic encoder-output parity against the original CPU graph.",
        "",
        "## Rewrite",
        "",
        f"- rewritten nodes: `{rewrite['rewritten_nodes']}`",
        f"- rewritten op counts: `{rewrite['rewritten_op_counts']}`",
        f"- include ops: `{report['include_ops']}`",
        "",
        "## Profiling",
        "",
        f"- fused kernel events: `{report['fused_kernel_events']}`",
        f"- fused provider counts: `{report['fused_provider_counts']}`",
        f"- fused op counts: `{report['fused_op_counts']}`",
        f"- max abs errors: `{report['max_abs_errors']}`",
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
    parser.add_argument("--ops", type=_parse_ops, default={"Add", "Mul"})
    parser.add_argument("--rewritten-model-out", type=Path)
    parser.add_argument("--json-out", type=Path, default=Path("docs/vulkan-projection-fusion-rewrite-profile.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("docs/vulkan-projection-fusion-rewrite-profile.md"))
    parser.add_argument("--keep-profile", action="store_true")
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path:
        raise SystemExit("model_path is required or set PARAKEET_TEST_MODEL_PATH")
    report = verify_rewritten_encoder(
        model_path=Path(args.model_path),
        provider=args.provider,
        frames=args.frames,
        batch=args.batch,
        include_ops=args.ops,
        keep_profile=args.keep_profile,
        rewritten_model_out=args.rewritten_model_out,
        rtol=args.rtol,
        atol=args.atol,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.write_text(report_to_markdown(report))
    print(f"rewritten_nodes: {report['rewrite']['rewritten_nodes']}")
    print(f"fused_kernel_events: {report['fused_kernel_events']}")
    print(f"fused_provider_counts: {report['fused_provider_counts']}")
    print(f"max_abs_errors: {report['max_abs_errors']}")
    print(f"Wrote JSON report: {args.json_out}")
    print(f"Wrote Markdown report: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
