"""CPU/Vulkan ONNX boundary tensor and transcript parity reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.config import Precision, Provider
from parakeet_run.providers import CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER, available_onnxruntime_providers
from parakeet_run.tensor_parity import (
    DEFAULT_TENSOR_ATOL,
    DEFAULT_TENSOR_RTOL,
    BoundaryCapture,
    TensorComparison,
    capture_onnx_boundary_tensors,
    compare_tensors,
)
from parakeet_run.text_metrics import character_error_rate, word_error_rate

VULKAN_TENSOR_PARITY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class VulkanTensorTranscriptComparison:
    """Transcript comparison associated with tensor capture."""

    exact_match: bool
    normalized_wer: float
    normalized_cer: float
    cpu_text: str
    vulkan_text: str


@dataclass(frozen=True)
class CanonicalLogitsStatus:
    """Canonical NeMo logits/tensor availability status."""

    status: str
    reason: str


@dataclass(frozen=True)
class VulkanTensorParityReport:
    """Machine-readable CPU/Vulkan tensor parity report."""

    schema_version: int
    model_path: str
    audio_path: str
    precision: str
    provider_pair: tuple[str, str]
    atol: float
    rtol: float
    all_passed: bool
    transcript_comparison: VulkanTensorTranscriptComparison
    tensor_comparisons: tuple[dict[str, Any], ...]
    compared_tensors: int
    failed_tensors: int
    covered_boundaries: tuple[str, ...]
    unavailable_boundaries: tuple[str, ...]
    canonical_logits: CanonicalLogitsStatus
    diagnostics: dict[str, str] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _transcript_from_capture(capture: BoundaryCapture) -> str:
    return str(capture.metadata.get("raw_transcript", ""))


def _compare_transcripts(
    cpu_capture: BoundaryCapture, vulkan_capture: BoundaryCapture
) -> VulkanTensorTranscriptComparison:
    cpu_text = _transcript_from_capture(cpu_capture)
    vulkan_text = _transcript_from_capture(vulkan_capture)
    return VulkanTensorTranscriptComparison(
        exact_match=cpu_text == vulkan_text,
        normalized_wer=word_error_rate(cpu_text, vulkan_text),
        normalized_cer=character_error_rate(cpu_text, vulkan_text),
        cpu_text=cpu_text,
        vulkan_text=vulkan_text,
    )


def ensure_vulkan_tensor_parity_providers(available_providers: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """Return available providers or raise with explicit Vulkan guidance."""

    available = available_providers or available_onnxruntime_providers()
    available_set = set(available)
    if CPU_EXECUTION_PROVIDER not in available_set:
        raise RuntimeError(f"{CPU_EXECUTION_PROVIDER} is required but unavailable; available={available}")
    if VULKAN_EXECUTION_PROVIDER not in available_set:
        raise RuntimeError(
            f"{VULKAN_EXECUTION_PROVIDER} is unavailable; install the custom Vulkan-capable ONNX Runtime wheel "
            "and rerun with `uv run --no-sync`"
        )
    return tuple(available)


def build_vulkan_tensor_parity_report(
    *,
    audio_path: Path,
    model_path: Path,
    precision: Precision,
    cpu_capture: BoundaryCapture,
    vulkan_capture: BoundaryCapture,
    comparisons: list[TensorComparison],
    atol: float = DEFAULT_TENSOR_ATOL,
    rtol: float = DEFAULT_TENSOR_RTOL,
    diagnostics: dict[str, str] | None = None,
) -> VulkanTensorParityReport:
    """Build a CPU/Vulkan tensor parity report from captures and comparisons."""

    failed = [comparison for comparison in comparisons if not comparison.passed]
    return VulkanTensorParityReport(
        schema_version=VULKAN_TENSOR_PARITY_SCHEMA_VERSION,
        model_path=str(model_path),
        audio_path=str(audio_path),
        precision=precision.value,
        provider_pair=(Provider.cpu.value, Provider.vulkan.value),
        atol=atol,
        rtol=rtol,
        all_passed=not failed,
        transcript_comparison=_compare_transcripts(cpu_capture, vulkan_capture),
        tensor_comparisons=tuple(asdict(comparison) for comparison in comparisons),
        compared_tensors=len(comparisons),
        failed_tensors=len(failed),
        covered_boundaries=tuple(str(item) for item in cpu_capture.metadata.get("covered_boundaries", ())),
        unavailable_boundaries=tuple(str(item) for item in cpu_capture.metadata.get("unavailable_boundaries", ())),
        canonical_logits=CanonicalLogitsStatus(
            status="unavailable",
            reason=(
                "NeMo internal logits/tensors are not exposed through the current onnx-asr production path; "
                "covered comparisons are CPU vs Vulkan ONNX/onnx-asr debug boundaries."
            ),
        ),
        diagnostics=diagnostics,
    )


def run_vulkan_tensor_parity(
    *,
    audio_path: Path,
    model_path: Path,
    precision: Precision = Precision.fp32,
    atol: float = DEFAULT_TENSOR_ATOL,
    rtol: float = DEFAULT_TENSOR_RTOL,
) -> tuple[VulkanTensorParityReport, BoundaryCapture, BoundaryCapture]:
    """Capture CPU/Vulkan ONNX boundary tensors and compare them."""

    ensure_vulkan_tensor_parity_providers()
    cpu_capture = capture_onnx_boundary_tensors(
        audio_path=audio_path,
        model_path=model_path,
        precision=precision,
        provider=Provider.cpu,
    )
    vulkan_capture = capture_onnx_boundary_tensors(
        audio_path=audio_path,
        model_path=model_path,
        precision=precision,
        provider=Provider.vulkan,
    )
    comparisons = compare_tensors(expected=cpu_capture.tensors, actual=vulkan_capture.tensors, atol=atol, rtol=rtol)
    report = build_vulkan_tensor_parity_report(
        audio_path=audio_path,
        model_path=model_path,
        precision=precision,
        cpu_capture=cpu_capture,
        vulkan_capture=vulkan_capture,
        comparisons=comparisons,
        atol=atol,
        rtol=rtol,
    )
    return report, cpu_capture, vulkan_capture


def write_failure_diagnostics(
    *,
    diagnostics_dir: Path,
    report: VulkanTensorParityReport,
    cpu_capture: BoundaryCapture,
    vulkan_capture: BoundaryCapture,
) -> dict[str, str]:
    """Write JSON and NPZ diagnostics for tensor parity failures."""

    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    report_path = diagnostics_dir / "vulkan_tensor_parity_report.json"
    cpu_npz_path = diagnostics_dir / "cpu_boundary_tensors.npz"
    vulkan_npz_path = diagnostics_dir / "vulkan_boundary_tensors.npz"
    np.savez_compressed(cpu_npz_path, **cpu_capture.tensors)
    np.savez_compressed(vulkan_npz_path, **vulkan_capture.tensors)
    diagnostics = {
        "report_json": str(report_path),
        "cpu_npz": str(cpu_npz_path),
        "vulkan_npz": str(vulkan_npz_path),
    }
    payload = report.to_dict() | {"diagnostics": diagnostics}
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return diagnostics


def format_vulkan_tensor_parity_report(report: VulkanTensorParityReport) -> str:
    """Format a concise human-readable CPU/Vulkan tensor parity report."""

    lines = [
        "Vulkan tensor/logit parity report",
        f"model_path: {report.model_path}",
        f"audio_path: {report.audio_path}",
        f"precision: {report.precision}",
        f"provider_pair: {report.provider_pair}",
        f"tolerance: atol={report.atol} rtol={report.rtol}",
        f"transcript_exact_match: {report.transcript_comparison.exact_match}",
        f"transcript_normalized_wer: {report.transcript_comparison.normalized_wer:.6f}",
        f"transcript_normalized_cer: {report.transcript_comparison.normalized_cer:.6f}",
        f"all_tensors_passed: {report.all_passed}",
        f"compared_tensors: {report.compared_tensors}",
        f"failed_tensors: {report.failed_tensors}",
        f"covered_boundaries: {list(report.covered_boundaries)}",
        f"unavailable_boundaries: {list(report.unavailable_boundaries)}",
        f"canonical_logits_status: {report.canonical_logits.status}",
        f"canonical_logits_reason: {report.canonical_logits.reason}",
    ]
    failures = [comparison for comparison in report.tensor_comparisons if not comparison["passed"]]
    if failures:
        lines.append("failures:")
        for failure in failures:
            lines.append(
                "  "
                f"{failure['name']}: {failure['reason']} "
                f"expected_shape={failure['expected_shape']} actual_shape={failure['actual_shape']} "
                f"max_abs_diff={failure['max_abs_diff']} mean_abs_diff={failure['mean_abs_diff']} "
                f"worst_index={failure['worst_index']}"
            )
    if report.diagnostics:
        lines.append(f"diagnostics: {report.diagnostics}")
    return "\n".join(lines)
