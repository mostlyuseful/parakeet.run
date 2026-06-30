#!/usr/bin/env python
"""Verify provider assignment for the real fp32 Parakeet encoder graph.

This is a diagnostic harness for the first useful Vulkan encoder partition. It
runs `encoder-model.onnx` with small deterministic synthetic features, captures
ONNX Runtime profiling output, and reports how many real encoder MatMul kernels
executed on each provider.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"
VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"
SUPPORTED_PROJECTION_RHS_SHAPES = {(1024, 1024), (1024, 4096), (4096, 1024)}


@dataclass(frozen=True)
class KernelEvent:
    name: str
    op_name: str
    provider: str
    node_index: str | None
    duration_us: int | None


@dataclass(frozen=True)
class EncoderAssignmentReport:
    provider: str
    model_path: Path
    batch: int
    frames: int
    session_providers: tuple[str, ...]
    output_shapes: tuple[tuple[int, ...], ...]
    total_kernel_events: int
    matmul_kernel_events: int
    matmul_provider_counts: dict[str, int]
    provider_matmul_events: int
    cpu_matmul_events: int
    provider_matmul_observed: bool
    projection_matmul_nodes: int
    projection_consumer_op_counts: dict[str, int]
    projection_consumer_provider_counts: dict[str, int]
    profile_path: Path | None
    runs: int = 1
    warmup_runs: int = 0


def resolve_encoder_model(path: Path) -> Path:
    model_path = path.expanduser()
    if model_path.is_dir():
        model_path = model_path / "encoder-model.onnx"
    if not model_path.exists():
        raise SystemExit(f"encoder model not found: {model_path}")
    return model_path


def create_encoder_inputs(*, batch: int, frames: int, features: int = 128) -> dict[str, np.ndarray]:
    if batch <= 0 or frames <= 0 or features <= 0:
        raise SystemExit("batch, frames, and features must be positive")
    rng = np.random.default_rng(20260603)
    return {
        "audio_signal": rng.normal(loc=0.0, scale=0.2, size=(batch, features, frames)).astype(np.float32),
        "length": np.full((batch,), frames, dtype=np.int64),
    }


def parse_kernel_events(profile_path: Path) -> tuple[KernelEvent, ...]:
    if not profile_path.exists():
        return ()
    events = json.loads(profile_path.read_text())
    kernel_events: list[KernelEvent] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        name = str(event.get("name", ""))
        if "kernel_time" not in name:
            continue
        args = event.get("args", {})
        if not isinstance(args, dict):
            continue
        op_name = args.get("op_name")
        provider = args.get("provider")
        if not isinstance(op_name, str) or not isinstance(provider, str):
            continue
        node_index = args.get("node_index")
        duration = event.get("dur")
        kernel_events.append(
            KernelEvent(
                name=name,
                op_name=op_name,
                provider=provider,
                node_index=node_index if isinstance(node_index, str) else None,
                duration_us=duration if isinstance(duration, int) else None,
            )
        )
    return tuple(kernel_events)


def analyze_projection_boundaries(
    model_path: Path,
    kernel_events: tuple[KernelEvent, ...],
) -> tuple[int, dict[str, int], dict[str, int]]:
    import onnx
    from onnx import TensorProto

    model = onnx.load(str(model_path), load_external_data=False)
    initializer_shapes = {init.name: tuple(int(dim) for dim in init.dims) for init in model.graph.initializer}
    initializer_dtypes = {init.name: init.data_type for init in model.graph.initializer}
    consumers: dict[str, list[tuple[int, str]]] = defaultdict(list)
    producer_by_output = {}
    for index, node in enumerate(model.graph.node):
        for input_name in node.input:
            consumers[input_name].append((index, node.op_type))
        for output_name in node.output:
            producer_by_output[output_name] = node

    provider_by_node_name = {event.name.removesuffix("_kernel_time"): event.provider for event in kernel_events}
    projection_nodes = 0
    consumer_op_counts: Counter[str] = Counter()
    consumer_provider_counts: Counter[str] = Counter()
    for node in model.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2:
            continue
        rhs_name = node.input[1]
        if initializer_shapes.get(rhs_name) not in SUPPORTED_PROJECTION_RHS_SHAPES:
            continue
        if initializer_dtypes.get(rhs_name) != TensorProto.FLOAT:
            continue
        projection_nodes += 1
        for output_name in node.output:
            for _consumer_index, consumer_op in consumers.get(output_name, []):
                consumer_op_counts[consumer_op] += 1

    for node in model.graph.node:
        provider = provider_by_node_name.get(node.name)
        if provider is None:
            continue
        for input_name in node.input:
            producer = producer_by_output.get(input_name)
            if producer is None or producer.op_type != "MatMul" or len(producer.input) < 2:
                continue
            rhs_name = producer.input[1]
            if (
                initializer_shapes.get(rhs_name) in SUPPORTED_PROJECTION_RHS_SHAPES
                and initializer_dtypes.get(rhs_name) == TensorProto.FLOAT
            ):
                consumer_provider_counts[f"{node.op_type}:{provider}"] += 1
                break

    return projection_nodes, dict(sorted(consumer_op_counts.items())), dict(sorted(consumer_provider_counts.items()))


def summarize_assignment(
    *,
    provider: str,
    model_path: Path,
    batch: int,
    frames: int,
    session_providers: tuple[str, ...],
    outputs: list[np.ndarray],
    kernel_events: tuple[KernelEvent, ...],
    profile_path: Path | None,
    runs: int = 1,
    warmup_runs: int = 0,
) -> EncoderAssignmentReport:
    matmul_events = tuple(event for event in kernel_events if event.op_name == "MatMul")
    provider_counts = Counter(event.provider for event in matmul_events)
    provider_matmul_events = provider_counts.get(provider, 0)
    cpu_matmul_events = provider_counts.get(CPU_EXECUTION_PROVIDER, 0)
    projection_nodes, projection_consumer_op_counts, projection_consumer_provider_counts = (
        analyze_projection_boundaries(model_path, kernel_events)
    )
    return EncoderAssignmentReport(
        provider=provider,
        model_path=model_path,
        batch=batch,
        frames=frames,
        session_providers=session_providers,
        output_shapes=tuple(tuple(int(dim) for dim in output.shape) for output in outputs),
        total_kernel_events=len(kernel_events),
        matmul_kernel_events=len(matmul_events),
        matmul_provider_counts=dict(sorted(provider_counts.items())),
        provider_matmul_events=provider_matmul_events,
        cpu_matmul_events=cpu_matmul_events,
        provider_matmul_observed=provider_matmul_events > 0,
        projection_matmul_nodes=projection_nodes,
        projection_consumer_op_counts=projection_consumer_op_counts,
        projection_consumer_provider_counts=projection_consumer_provider_counts,
        profile_path=profile_path,
        runs=runs,
        warmup_runs=warmup_runs,
    )


def run_encoder_assignment(
    *,
    model_path: Path,
    provider: str,
    batch: int,
    frames: int,
    keep_profile: bool,
    runs: int = 1,
    warmup_runs: int = 0,
) -> EncoderAssignmentReport:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if CPU_EXECUTION_PROVIDER not in available:
        raise SystemExit(f"{CPU_EXECUTION_PROVIDER} is required but not available; available={sorted(available)}")
    if provider not in available:
        raise SystemExit(f"{provider} is required but not available; available={sorted(available)}")

    session_options = ort.SessionOptions()
    session_options.enable_profiling = True
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=[provider, CPU_EXECUTION_PROVIDER]
        if provider != CPU_EXECUTION_PROVIDER
        else [CPU_EXECUTION_PROVIDER],
    )
    if runs <= 0:
        raise SystemExit("runs must be positive")
    if warmup_runs < 0:
        raise SystemExit("warmup_runs must be non-negative")
    encoder_inputs = create_encoder_inputs(batch=batch, frames=frames)
    for _ in range(warmup_runs):
        session.run(None, encoder_inputs)
    if phase_log_path := os.environ.get("PARAKEET_VULKAN_PHASE_TIMING"):
        Path(phase_log_path).write_text("")
    outputs = []
    for _ in range(runs):
        outputs = session.run(None, encoder_inputs)
    profile_path = Path(session.end_profiling())
    kernel_events = parse_kernel_events(profile_path)
    kept_profile_path: Path | None = profile_path if keep_profile else None
    if not keep_profile:
        profile_path.unlink(missing_ok=True)

    return summarize_assignment(
        provider=provider,
        model_path=model_path,
        batch=batch,
        frames=frames,
        session_providers=tuple(session.get_providers()),
        outputs=outputs,
        kernel_events=kernel_events,
        profile_path=kept_profile_path,
        runs=runs,
        warmup_runs=warmup_runs,
    )


def report_to_jsonable(report: EncoderAssignmentReport) -> dict[str, Any]:
    payload = asdict(report)
    payload["model_path"] = str(report.model_path)
    payload["profile_path"] = str(report.profile_path) if report.profile_path is not None else None
    return payload


def validate_assignment_requirements(
    report: EncoderAssignmentReport,
    *,
    min_provider_matmuls: int,
    require_all_projection_matmuls: bool,
    allow_no_provider_matmul: bool,
) -> None:
    if report.provider == CPU_EXECUTION_PROVIDER:
        return
    if min_provider_matmuls < 0:
        raise SystemExit("--min-provider-matmuls must be non-negative")
    if not allow_no_provider_matmul and report.provider_matmul_events < min_provider_matmuls:
        raise SystemExit(
            f"expected at least {min_provider_matmuls} MatMul kernels on {report.provider}, "
            f"observed {report.provider_matmul_events}; counts={report.matmul_provider_counts}"
        )
    if require_all_projection_matmuls and report.projection_matmul_nodes:
        if report.provider_matmul_events < report.projection_matmul_nodes:
            raise SystemExit(
                f"expected all {report.projection_matmul_nodes} audited projection MatMuls on {report.provider}, "
                f"observed {report.provider_matmul_events}; counts={report.matmul_provider_counts}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to encoder-model.onnx or the Parakeet ONNX model directory")
    parser.add_argument("--provider", default=VULKAN_EXECUTION_PROVIDER)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--runs", type=int, default=1, help="Number of encoder runs to execute in one ORT session")
    parser.add_argument("--warmup-runs", type=int, default=0, help="Untimed encoder runs before measured runs")
    parser.add_argument("--min-provider-matmuls", type=int, default=1)
    parser.add_argument(
        "--allow-partial-projection-assignment",
        action="store_true",
        help="Do not require every audited projection MatMul to execute on the requested non-CPU provider",
    )
    parser.add_argument("--allow-no-provider-matmul", action="store_true")
    parser.add_argument("--keep-profile", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    model_path = resolve_encoder_model(args.model)
    report = run_encoder_assignment(
        model_path=model_path,
        provider=args.provider,
        batch=args.batch,
        frames=args.frames,
        keep_profile=args.keep_profile,
        runs=args.runs,
        warmup_runs=args.warmup_runs,
    )

    payload = report_to_jsonable(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"provider: {report.provider}")
        print(f"model: {report.model_path}")
        print(f"input: batch={report.batch} frames={report.frames} warmup_runs={report.warmup_runs} runs={report.runs}")
        print(f"session providers: {', '.join(report.session_providers)}")
        print(f"output shapes: {report.output_shapes}")
        print(f"total kernel events: {report.total_kernel_events}")
        print(f"MatMul kernel events: {report.matmul_kernel_events}")
        print(f"MatMul provider counts: {report.matmul_provider_counts}")
        print(f"projection MatMul nodes: {report.projection_matmul_nodes}")
        print(f"projection consumer op counts: {report.projection_consumer_op_counts}")
        print(f"projection consumer provider counts: {report.projection_consumer_provider_counts}")
        if report.profile_path is not None:
            print(f"profile path: {report.profile_path}")

    validate_assignment_requirements(
        report,
        min_provider_matmuls=args.min_provider_matmuls,
        require_all_projection_matmuls=not args.allow_partial_projection_assignment,
        allow_no_provider_matmul=args.allow_no_provider_matmul,
    )


if __name__ == "__main__":
    main()
