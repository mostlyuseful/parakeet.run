#!/usr/bin/env python3
"""Evaluate the current mixed CPU/Vulkan Parakeet path for correctness and speed."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from validate_vs_nemo import DEFAULT_NEMO_MODEL, is_nemo_available, transcribe_with_nemo  # noqa: E402
from verify_vulkan_encoder_assignment import (  # noqa: E402
    VULKAN_EXECUTION_PROVIDER,
    report_to_jsonable,
    resolve_encoder_model,
    run_encoder_assignment,
    validate_assignment_requirements,
)

from parakeet_run.config import Precision, Provider  # noqa: E402
from parakeet_run.power import detect_power_status  # noqa: E402
from parakeet_run.tensor_parity import (  # noqa: E402
    DEFAULT_TENSOR_ATOL,
    DEFAULT_TENSOR_RTOL,
    capture_onnx_boundary_tensors,
    compare_tensors,
)
from parakeet_run.vulkan_eval import (  # noqa: E402
    AssignmentProof,
    build_nemo_comparison,
    build_vulkan_eval_report,
    format_vulkan_eval_report,
    require_cpu_and_vulkan_available,
    run_provider_recognize_eval,
    summarize_tensor_parity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIO_PATH = REPO_ROOT / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"
DEFAULT_JSON_OUT = REPO_ROOT / "docs/vulkan-eval-report.json"
DEFAULT_MARKDOWN_OUT = REPO_ROOT / "docs/vulkan-eval-report.md"


def _default_model_path() -> Path | None:
    for env_name in ("PARAKEET_TEST_MODEL_PATH", "PARAKEET_MODEL_PATH"):
        value = os.environ.get(env_name)
        if value:
            return Path(value)
    return None


def _generated_at_utc() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _run_assignment_proof(*, model_path: Path, frames: int, keep_profile: bool) -> AssignmentProof:
    try:
        encoder_path = resolve_encoder_model(model_path)
        report = run_encoder_assignment(
            model_path=encoder_path,
            provider=VULKAN_EXECUTION_PROVIDER,
            batch=1,
            frames=frames,
            keep_profile=keep_profile,
        )
        validate_assignment_requirements(
            report,
            min_provider_matmuls=1,
            require_all_projection_matmuls=True,
            allow_no_provider_matmul=False,
        )
        return AssignmentProof(status="passed", reason=None, report=report_to_jsonable(report))
    except SystemExit as exc:
        return AssignmentProof(status="failed", reason=str(exc), report=None)
    except Exception as exc:  # pragma: no cover - defensive diagnostics for local eval
        return AssignmentProof(status="failed", reason=f"{type(exc).__name__}: {exc}", report=None)


def _run_nemo_comparison(*, audio_path: Path, nemo_model: str, cpu_text: str, vulkan_text: str, skip: bool):
    if skip:
        return build_nemo_comparison(
            nemo_text=None,
            cpu_text=cpu_text,
            vulkan_text=vulkan_text,
            reason="skipped by --skip-nemo",
        )
    if not is_nemo_available():
        return build_nemo_comparison(
            nemo_text=None,
            cpu_text=cpu_text,
            vulkan_text=vulkan_text,
            reason="NVIDIA NeMo ASR is not installed; rerun with uv --with 'nemo_toolkit[asr]'",
        )
    try:
        nemo_text = transcribe_with_nemo(audio_path, nemo_model)
    except Exception as exc:  # pragma: no cover - depends on optional NeMo/model runtime
        return build_nemo_comparison(
            nemo_text=None,
            cpu_text=cpu_text,
            vulkan_text=vulkan_text,
            reason=f"NeMo comparison failed: {type(exc).__name__}: {exc}",
        )
    return build_nemo_comparison(nemo_text=nemo_text, cpu_text=cpu_text, vulkan_text=vulkan_text, reason=None)


def _run_tensor_parity(
    *,
    audio_path: Path,
    model_path: Path,
    vulkan_model_path: Path | None,
    precision: Precision,
    atol: float,
    rtol: float,
    skip: bool,
):
    unavailable = (
        "NeMo internal Conformer layer tensors",
        "subsampling internals",
        "per-step full decoder/joint logits",
        "CTC head outputs for TDT export",
    )
    if skip:
        return summarize_tensor_parity(
            comparisons=None,
            atol=atol,
            rtol=rtol,
            unavailable_boundaries=unavailable,
            reason="skipped by --skip-tensor-parity",
        )

    try:
        cpu_capture = capture_onnx_boundary_tensors(
            audio_path=audio_path,
            model_path=model_path,
            precision=precision,
            provider=Provider.cpu,
        )
        vulkan_capture = capture_onnx_boundary_tensors(
            audio_path=audio_path,
            model_path=vulkan_model_path or model_path,
            precision=precision,
            provider=Provider.vulkan,
        )
        comparisons = compare_tensors(expected=cpu_capture.tensors, actual=vulkan_capture.tensors, atol=atol, rtol=rtol)
        return summarize_tensor_parity(
            comparisons=comparisons,
            atol=atol,
            rtol=rtol,
            covered_boundaries=tuple(cpu_capture.metadata.get("covered_boundaries", ())),
            unavailable_boundaries=tuple(cpu_capture.metadata.get("unavailable_boundaries", unavailable)),
        )
    except Exception as exc:  # pragma: no cover - depends on optional model/custom ORT runtime
        return summarize_tensor_parity(
            comparisons=None,
            atol=atol,
            rtol=rtol,
            unavailable_boundaries=unavailable,
            reason=f"tensor parity unavailable: {type(exc).__name__}: {exc}",
        )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio_path",
        nargs="?",
        type=Path,
        default=Path(os.environ.get("PARAKEET_TEST_AUDIO_PATH", DEFAULT_AUDIO_PATH)),
        help="audio fixture to evaluate; defaults to PARAKEET_TEST_AUDIO_PATH or the committed LibriSpeech fixture",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=_default_model_path(),
        help=(
            "local ONNX Parakeet export for CPU/reference runs; defaults to PARAKEET_TEST_MODEL_PATH or "
            "PARAKEET_MODEL_PATH"
        ),
    )
    parser.add_argument(
        "--vulkan-model-path",
        type=Path,
        help="optional ONNX Parakeet export for Vulkan runs, e.g. a temporary graph-rewritten model directory",
    )
    parser.add_argument("--precision", choices=[Precision.fp32.value], default=Precision.fp32.value)
    parser.add_argument("--iterations", type=int, default=3, help="timed steady-state recognize iterations")
    parser.add_argument("--warmup-iterations", type=int, default=1, help="untimed warmup recognize iterations")
    parser.add_argument(
        "--repetitions",
        type=int,
        help="full CPU+Vulkan benchmark repetitions; defaults to 3 on AC power and 1 otherwise",
    )
    parser.add_argument(
        "--assignment-frames", type=int, default=256, help="synthetic encoder frames for assignment proof"
    )
    parser.add_argument("--keep-assignment-profile", action="store_true")
    parser.add_argument("--nemo-model", default=DEFAULT_NEMO_MODEL)
    parser.add_argument("--skip-nemo", action="store_true", help="do not attempt optional NeMo canonical comparison")
    parser.add_argument(
        "--skip-tensor-parity", action="store_true", help="do not capture accessible ONNX tensor/logit parity"
    )
    parser.add_argument("--tensor-atol", type=float, default=DEFAULT_TENSOR_ATOL)
    parser.add_argument("--tensor-rtol", type=float, default=DEFAULT_TENSOR_RTOL)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help="machine-readable report path; defaults to docs/vulkan-eval-report.json",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=DEFAULT_MARKDOWN_OUT,
        help="human-readable report path; defaults to docs/vulkan-eval-report.md",
    )
    parser.add_argument("--json", action="store_true", help="also print machine-readable JSON to stdout")
    return parser.parse_args(argv)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.model_path is None:
        print("set PARAKEET_TEST_MODEL_PATH/PARAKEET_MODEL_PATH or pass --model-path", file=sys.stderr)
        return 2
    if not args.audio_path.is_file():
        print(f"audio fixture does not exist: {args.audio_path}", file=sys.stderr)
        return 2

    try:
        available = require_cpu_and_vulkan_available()
        precision = Precision(args.precision)
        from parakeet_run.audio import load_wav_info

        audio_duration = load_wav_info(args.audio_path).duration_seconds
        power_status = detect_power_status()
        repetitions = (
            args.repetitions if args.repetitions is not None else (3 if power_status["power_source"] == "ac" else 1)
        )
        if repetitions < 1:
            raise ValueError("repetitions must be at least 1")
        if repetitions > 1 and power_status["power_source"] != "ac":
            raise ValueError(
                f"multiple benchmark repetitions require AC power; current power_source={power_status['power_source']}"
            )
        vulkan_model_path = args.vulkan_model_path or args.model_path
        assignment_proof = _run_assignment_proof(
            model_path=vulkan_model_path,
            frames=args.assignment_frames,
            keep_profile=args.keep_assignment_profile,
        )
        cpu_run_list = []
        vulkan_run_list = []
        for _ in range(repetitions):
            cpu_run_list.append(
                run_provider_recognize_eval(
                    input_path=args.audio_path,
                    model_path=args.model_path,
                    precision=precision,
                    provider=Provider.cpu,
                    iterations=args.iterations,
                    warmup_iterations=args.warmup_iterations,
                    audio_duration_seconds=audio_duration,
                )
            )
            vulkan_run_list.append(
                run_provider_recognize_eval(
                    input_path=args.audio_path,
                    model_path=vulkan_model_path,
                    precision=precision,
                    provider=Provider.vulkan,
                    iterations=args.iterations,
                    warmup_iterations=args.warmup_iterations,
                    audio_duration_seconds=audio_duration,
                )
            )
        cpu_runs = tuple(cpu_run_list)
        vulkan_runs = tuple(vulkan_run_list)
        cpu_run = cpu_runs[-1]
        vulkan_run = vulkan_runs[-1]
        nemo_comparison = _run_nemo_comparison(
            audio_path=args.audio_path,
            nemo_model=args.nemo_model,
            cpu_text=cpu_run.transcript,
            vulkan_text=vulkan_run.transcript,
            skip=args.skip_nemo,
        )
        tensor_parity = _run_tensor_parity(
            audio_path=args.audio_path,
            model_path=args.model_path,
            vulkan_model_path=args.vulkan_model_path,
            precision=precision,
            atol=args.tensor_atol,
            rtol=args.tensor_rtol,
            skip=args.skip_tensor_parity,
        )
        report_model_path = args.model_path
        if args.vulkan_model_path is not None:
            report_model_path = Path(f"{args.model_path} (vulkan: {args.vulkan_model_path})")
        report = build_vulkan_eval_report(
            input_path=args.audio_path,
            model_path=report_model_path,
            precision=precision,
            cpu_run=cpu_run,
            vulkan_run=vulkan_run,
            assignment_proof=assignment_proof,
            nemo_comparison=nemo_comparison,
            tensor_parity=tensor_parity,
            generated_at_utc=_generated_at_utc(),
            available_providers=available,
            cpu_runs=cpu_runs,
            vulkan_runs=vulkan_runs,
        )
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    payload = report.to_dict()
    _write_json(args.json_out, payload)
    summary = format_vulkan_eval_report(report)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.write_text(summary, encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(summary, end="")
        print(f"\nWrote JSON report: {args.json_out}")
        print(f"Wrote Markdown summary: {args.markdown_out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
