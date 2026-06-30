#!/usr/bin/env python
"""Verify provider assignment for the Nemotron cache-aware encoder graphs.

This profiles the exported Nemotron encoder sessions directly, covering both the
special first-chunk encoder (`encoder-step0/`) and the regular steady-state
encoder graph. It is intentionally narrower than full live-session parity: the
goal is to prove whether requested encoder execution actually occurs on the
requested provider before wiring the hybrid live session.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.nemotron_model import validate_nemotron_runtime_dir
from parakeet_run.nemotron_onnx_backend import NemotronStreamingConfig
from parakeet_run.providers import CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER


@dataclass(frozen=True)
class KernelEvent:
    name: str
    op_name: str
    provider: str
    duration_us: int | None


@dataclass(frozen=True)
class EncoderStepAssignmentReport:
    step: str
    model_path: Path
    provider: str
    session_providers: tuple[str, ...]
    actual_frames: int
    cache_len_seed: int
    output_shapes: tuple[tuple[int, ...], ...]
    total_kernel_events: int
    provider_kernel_events: int
    provider_matmul_events: int
    kernel_provider_counts: dict[str, int]
    matmul_provider_counts: dict[str, int]
    cpu_vulkan_max_abs_diffs: tuple[float | int, ...] | None
    profile_path: Path | None


@dataclass(frozen=True)
class NemotronEncoderAssignmentReport:
    requested_provider: str
    runtime_dir: Path
    step0: EncoderStepAssignmentReport
    steady_state: EncoderStepAssignmentReport


def parse_kernel_events(profile_path: Path) -> tuple[KernelEvent, ...]:
    if not profile_path.exists():
        return ()
    payload = json.loads(profile_path.read_text(encoding="utf-8"))
    events: list[KernelEvent] = []
    for event in payload:
        if not isinstance(event, dict):
            continue
        name = str(event.get("name", ""))
        if "kernel_time" not in name:
            continue
        args = event.get("args", {})
        if not isinstance(args, dict):
            continue
        provider = args.get("provider")
        op_name = args.get("op_name")
        if not isinstance(provider, str) or not isinstance(op_name, str):
            continue
        duration = event.get("dur")
        events.append(
            KernelEvent(
                name=name,
                op_name=op_name,
                provider=provider,
                duration_us=duration if isinstance(duration, int) else None,
            )
        )
    return tuple(events)


def _session_providers(provider: str) -> list[str]:
    if provider == CPU_EXECUTION_PROVIDER:
        return [CPU_EXECUTION_PROVIDER]
    return [provider, CPU_EXECUTION_PROVIDER]


def _make_step_inputs(
    *,
    session: Any,
    streaming: NemotronStreamingConfig,
    actual_frames: int,
    cache_len_seed: int,
    seed: int,
) -> dict[str, np.ndarray]:
    if actual_frames <= 0:
        raise SystemExit("actual_frames must be positive")
    chunk_frames = streaming.chunk_size[-1]
    if chunk_frames <= 0:
        raise SystemExit(f"invalid Nemotron chunk size: {streaming.chunk_size}")
    if actual_frames > chunk_frames:
        raise SystemExit(f"actual_frames {actual_frames} exceeds chunk size {chunk_frames}")

    encoder_inputs = {value.name: value for value in session.get_inputs()}
    batch = 1
    features = int(session.get_inputs()[0].shape[1])
    hidden = int(encoder_inputs["cache_last_channel"].shape[3])
    last_time_hidden = int(encoder_inputs["cache_last_time"].shape[2])
    channels = int(encoder_inputs["cache_last_channel"].shape[1])
    chunk = np.zeros((batch, features, chunk_frames), dtype=np.float32)
    rng = np.random.default_rng(seed)
    chunk[:, :, :actual_frames] = rng.normal(loc=0.0, scale=0.2, size=(batch, features, actual_frames)).astype(
        np.float32
    )
    return {
        "audio_signal": chunk,
        "length": np.array([actual_frames], dtype=np.int64),
        "cache_last_channel": np.zeros(
            (batch, channels, streaming.last_channel_cache_size, hidden),
            dtype=np.float32,
        ),
        "cache_last_time": np.zeros(
            (batch, channels, last_time_hidden, max(streaming.pre_encode_cache_size[-1] - 1, 0)),
            dtype=np.float32,
        ),
        "cache_last_channel_len": np.array([cache_len_seed], dtype=np.int64),
    }


def summarize_step_assignment(
    *,
    step: str,
    model_path: Path,
    provider: str,
    session_providers: tuple[str, ...],
    outputs: list[np.ndarray],
    kernel_events: tuple[KernelEvent, ...],
    profile_path: Path | None,
    actual_frames: int,
    cache_len_seed: int,
    cpu_vulkan_max_abs_diffs: tuple[float | int, ...] | None,
) -> EncoderStepAssignmentReport:
    provider_counts = Counter(event.provider for event in kernel_events)
    matmul_counts = Counter(event.provider for event in kernel_events if event.op_name == "MatMul")
    return EncoderStepAssignmentReport(
        step=step,
        model_path=model_path,
        provider=provider,
        session_providers=session_providers,
        actual_frames=actual_frames,
        cache_len_seed=cache_len_seed,
        output_shapes=tuple(tuple(int(dim) for dim in output.shape) for output in outputs),
        total_kernel_events=len(kernel_events),
        provider_kernel_events=provider_counts.get(provider, 0),
        provider_matmul_events=matmul_counts.get(provider, 0),
        kernel_provider_counts=dict(sorted(provider_counts.items())),
        matmul_provider_counts=dict(sorted(matmul_counts.items())),
        cpu_vulkan_max_abs_diffs=cpu_vulkan_max_abs_diffs,
        profile_path=profile_path,
    )


def _max_abs_diffs(cpu_outputs: list[np.ndarray], provider_outputs: list[np.ndarray]) -> tuple[float | int, ...]:
    diffs: list[float | int] = []
    for cpu_output, provider_output in zip(cpu_outputs, provider_outputs):
        if cpu_output.dtype.kind in "f":
            diffs.append(float(np.max(np.abs(cpu_output - provider_output))))
        else:
            diffs.append(int(np.max(np.abs(cpu_output.astype(np.int64) - provider_output.astype(np.int64)))))
    return tuple(diffs)


def run_encoder_step_assignment(
    *,
    model_path: Path,
    provider: str,
    streaming: NemotronStreamingConfig,
    actual_frames: int,
    cache_len_seed: int,
    keep_profile: bool,
    seed: int,
) -> EncoderStepAssignmentReport:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if CPU_EXECUTION_PROVIDER not in available:
        raise SystemExit(f"{CPU_EXECUTION_PROVIDER} is required but not available; available={sorted(available)}")
    if provider not in available:
        raise SystemExit(f"{provider} is required but not available; available={sorted(available)}")

    inputs_for_session = None
    cpu_outputs = None
    if provider != CPU_EXECUTION_PROVIDER:
        cpu_session = ort.InferenceSession(str(model_path), providers=[CPU_EXECUTION_PROVIDER])
        inputs_for_session = _make_step_inputs(
            session=cpu_session,
            streaming=streaming,
            actual_frames=actual_frames,
            cache_len_seed=cache_len_seed,
            seed=seed,
        )
        cpu_outputs = cpu_session.run(None, inputs_for_session)

    session_options = ort.SessionOptions()
    session_options.enable_profiling = True
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=_session_providers(provider),
    )
    if inputs_for_session is None:
        inputs_for_session = _make_step_inputs(
            session=session,
            streaming=streaming,
            actual_frames=actual_frames,
            cache_len_seed=cache_len_seed,
            seed=seed,
        )
    outputs = session.run(None, inputs_for_session)
    profile_path = Path(session.end_profiling())
    kernel_events = parse_kernel_events(profile_path)
    kept_profile = profile_path if keep_profile else None
    if not keep_profile:
        profile_path.unlink(missing_ok=True)
    return summarize_step_assignment(
        step=model_path.parent.name
        if model_path.name == "encoder-model.onnx" and model_path.parent.name == "encoder-step0"
        else "steady-state",
        model_path=model_path,
        provider=provider,
        session_providers=tuple(session.get_providers()),
        outputs=outputs,
        kernel_events=kernel_events,
        profile_path=kept_profile,
        actual_frames=actual_frames,
        cache_len_seed=cache_len_seed,
        cpu_vulkan_max_abs_diffs=None if cpu_outputs is None else _max_abs_diffs(cpu_outputs, outputs),
    )


def run_nemotron_encoder_assignment(
    *,
    model_path: Path,
    provider: str,
    keep_profile: bool,
) -> NemotronEncoderAssignmentReport:
    runtime_dir = validate_nemotron_runtime_dir(model_path)
    streaming = NemotronStreamingConfig.from_manifest(runtime_dir)
    step0_model = runtime_dir.encoder_model_step0 or runtime_dir.encoder_model
    step0 = run_encoder_step_assignment(
        model_path=step0_model,
        provider=provider,
        streaming=streaming,
        actual_frames=streaming.chunk_size[-1],
        cache_len_seed=0,
        keep_profile=keep_profile,
        seed=20260613,
    )
    step0_payload = asdict(step0)
    step0_payload["step"] = "step0"
    step0_payload["model_path"] = step0_model
    step0_payload["profile_path"] = step0.profile_path
    step0 = EncoderStepAssignmentReport(**step0_payload)
    steady_state = run_encoder_step_assignment(
        model_path=runtime_dir.encoder_model,
        provider=provider,
        streaming=streaming,
        actual_frames=streaming.chunk_size[-1],
        cache_len_seed=max(streaming.shift_size[-1], 1),
        keep_profile=keep_profile,
        seed=20260614,
    )
    return NemotronEncoderAssignmentReport(
        requested_provider=provider,
        runtime_dir=runtime_dir.root,
        step0=step0,
        steady_state=steady_state,
    )


def report_to_jsonable(report: NemotronEncoderAssignmentReport) -> dict[str, Any]:
    payload = asdict(report)
    payload["runtime_dir"] = str(report.runtime_dir)
    for key in ("step0", "steady_state"):
        payload[key]["model_path"] = str(getattr(report, key).model_path)
        payload[key]["profile_path"] = (
            str(getattr(report, key).profile_path) if getattr(report, key).profile_path is not None else None
        )
    return payload


def validate_assignment_requirements(
    report: NemotronEncoderAssignmentReport,
    *,
    require_provider_kernel: bool = True,
    require_provider_matmul: bool = True,
) -> None:
    if report.requested_provider == CPU_EXECUTION_PROVIDER:
        return
    for step_report in (report.step0, report.steady_state):
        if require_provider_kernel and step_report.provider_kernel_events <= 0:
            raise SystemExit(
                f"expected provider kernel events on {report.requested_provider} for {step_report.step}; "
                f"counts={step_report.kernel_provider_counts}"
            )
        if require_provider_matmul and step_report.provider_matmul_events <= 0:
            raise SystemExit(
                f"expected MatMul kernel events on {report.requested_provider} for {step_report.step}; "
                f"counts={step_report.matmul_provider_counts}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to a Nemotron runtime directory")
    parser.add_argument("--provider", default=VULKAN_EXECUTION_PROVIDER)
    parser.add_argument("--keep-profile", action="store_true")
    parser.add_argument("--allow-no-provider-kernel", action="store_true")
    parser.add_argument("--allow-no-provider-matmul", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)

    report = run_nemotron_encoder_assignment(
        model_path=args.model,
        provider=args.provider,
        keep_profile=args.keep_profile,
    )
    validate_assignment_requirements(
        report,
        require_provider_kernel=not args.allow_no_provider_kernel,
        require_provider_matmul=not args.allow_no_provider_matmul,
    )
    payload = report_to_jsonable(report)
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
