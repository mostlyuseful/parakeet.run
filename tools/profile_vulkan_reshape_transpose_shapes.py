#!/usr/bin/env python3
"""Capture concrete runtime shapes for audited Reshape -> Transpose frontier patterns."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto, helper

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from verify_vulkan_encoder_assignment import create_encoder_inputs, resolve_encoder_model  # noqa: E402

from parakeet_run.vulkan_projection_fusion import rewrite_projection_multi_output_mul_fusion_model  # noqa: E402
from parakeet_run.vulkan_reshape_transpose_frontier import audit_reshape_transpose_frontier  # noqa: E402


def _default_model_path() -> str | None:
    return os.environ.get("PARAKEET_TEST_MODEL_PATH")


def _link_external_data(source_model: Path, target_model: Path) -> None:
    source_data = source_model.with_name(source_model.name + ".data")
    if not source_data.exists():
        return
    target_data = target_model.with_name(target_model.name + ".data")
    if target_data.exists():
        return
    try:
        os.link(source_data.resolve(), target_data)
    except OSError:
        shutil.copy2(source_data.resolve(), target_data)


def _producer_and_consumers(model: Any) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    producers = {output: node for node in model.graph.node for output in node.output}
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in model.graph.node:
        for input_name in node.input:
            consumers[input_name].append(node)
    return producers, consumers


def _prepare_probe_model(source_model: Path, probe_model: Path, rewrite: str) -> tuple[Path, list[dict[str, Any]]]:
    rewritten_model = probe_model.with_name("encoder-model.rewritten.onnx")
    audited_model = source_model
    if rewrite == "projection-silu":
        _link_external_data(source_model, rewritten_model)
        rewrite_projection_multi_output_mul_fusion_model(source_model, rewritten_model)
        audited_model = rewritten_model

    patterns = audit_reshape_transpose_frontier(audited_model)
    model = onnx.load(str(audited_model), load_external_data=False)
    _, consumers = _producer_and_consumers(model)
    existing_outputs = {output.name for output in model.graph.output}
    probe_names: list[str] = []
    pattern_payloads: list[dict[str, Any]] = []

    def add_probe(name: str) -> None:
        if name in existing_outputs or name in probe_names:
            return
        probe_names.append(name)
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))

    for pattern in patterns:
        matmul_outputs = [
            output
            for node in consumers.get(pattern.transpose_output, [])
            if node.op_type == "MatMul"
            for output in node.output
        ]
        add_probe(pattern.reshape_input)
        add_probe(pattern.reshape_output)
        add_probe(pattern.transpose_output)
        for output in matmul_outputs:
            add_probe(output)
        pattern_payloads.append(
            {
                **pattern.__dict__,
                "following_matmul_outputs": matmul_outputs,
            }
        )

    _link_external_data(source_model, probe_model)
    onnx.save_model(model, str(probe_model))
    return probe_model, pattern_payloads


def _shape_of(value: Any) -> list[int]:
    return [int(dim) for dim in value.shape]


def build_shape_report(*, model_path: Path, rewrite: str, batch: int, frames: int) -> dict[str, Any]:
    import onnxruntime as ort

    source_model = resolve_encoder_model(model_path)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmpdir:
        probe_model = Path(tmpdir) / "encoder-model.onnx"
        probe_model, patterns = _prepare_probe_model(source_model, probe_model, rewrite)
        session = ort.InferenceSession(str(probe_model), providers=["CPUExecutionProvider"])
        output_names = [output.name for output in session.get_outputs()]
        outputs = session.run(output_names, create_encoder_inputs(batch=batch, frames=frames))
        shapes = {name: _shape_of(output) for name, output in zip(output_names, outputs, strict=True)}

    pattern_reports = []
    for pattern in patterns:
        following_shapes = {name: shapes[name] for name in pattern["following_matmul_outputs"]}
        pattern_reports.append(
            {
                **pattern,
                "runtime_shapes": {
                    "reshape_input": shapes[pattern["reshape_input"]],
                    "reshape_output": shapes[pattern["reshape_output"]],
                    "transpose_output": shapes[pattern["transpose_output"]],
                    "following_matmul_outputs": following_shapes,
                },
            }
        )

    reshape_output_counts = Counter(str(item["runtime_shapes"]["reshape_output"]) for item in pattern_reports)
    transpose_output_counts = Counter(str(item["runtime_shapes"]["transpose_output"]) for item in pattern_reports)
    following_output_counts = Counter(
        str(shape) for item in pattern_reports for shape in item["runtime_shapes"]["following_matmul_outputs"].values()
    )
    return {
        "model_path": str(model_path),
        "rewrite": rewrite,
        "batch": batch,
        "frames": frames,
        "patterns": len(pattern_reports),
        "reshape_output_runtime_shape_counts": dict(sorted(reshape_output_counts.items())),
        "transpose_output_runtime_shape_counts": dict(sorted(transpose_output_counts.items())),
        "following_matmul_output_runtime_shape_counts": dict(sorted(following_output_counts.items())),
        "examples": pattern_reports[:20],
    }


def report_to_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Vulkan Reshape -> Transpose runtime shape profile",
        "",
        f"model_path: `{report['model_path']}`",
        f"rewrite: `{report['rewrite']}`",
        f"batch: `{report['batch']}`",
        f"frames: `{report['frames']}`",
        "",
        f"patterns: `{report['patterns']}`",
        "",
        "| Runtime shape family | Counts |",
        "| --- | --- |",
        f"| reshape output | `{report['reshape_output_runtime_shape_counts']}` |",
        f"| transpose output | `{report['transpose_output_runtime_shape_counts']}` |",
        f"| following MatMul output | `{report['following_matmul_output_runtime_shape_counts']}` |",
        "",
        "These concrete shapes should gate any narrow runtime implementation for the audited layout path.",
        "",
    ]
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path", nargs="?", default=_default_model_path())
    parser.add_argument(
        "--rewrite",
        choices=["none", "projection-silu"],
        default="none",
        help=(
            "shape profiling defaults to the original graph because the audited "
            "Reshape->Transpose paths are unchanged by projection-SiLU fusion"
        ),
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--json-out", type=Path, default=Path("docs/vulkan-reshape-transpose-shapes.json"))
    parser.add_argument("--markdown-out", type=Path, default=Path("docs/vulkan-reshape-transpose-shapes.md"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model_path:
        raise SystemExit("model_path is required or set PARAKEET_TEST_MODEL_PATH")
    report = build_shape_report(
        model_path=Path(args.model_path),
        rewrite=args.rewrite,
        batch=args.batch,
        frames=args.frames,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.write_text(report_to_markdown(report))
    print(f"patterns: {report['patterns']}")
    print(f"Wrote JSON report: {args.json_out}")
    print(f"Wrote Markdown report: {args.markdown_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
