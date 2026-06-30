from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from parakeet_run.config import Precision
from parakeet_run.tensor_parity import BoundaryCapture, compare_tensors
from parakeet_run.vulkan_tensor_parity import (
    build_vulkan_tensor_parity_report,
    ensure_vulkan_tensor_parity_providers,
    format_vulkan_tensor_parity_report,
    write_failure_diagnostics,
)


def _capture(*, provider: str, value: float, transcript: str = "hello world") -> BoundaryCapture:
    return BoundaryCapture(
        metadata={
            "provider": provider,
            "raw_transcript": transcript,
            "covered_boundaries": ["decoder/joint first-step logits"],
            "unavailable_boundaries": ["NeMo internal Conformer layer tensors"],
        },
        tensors={"decoder_first_logits": np.asarray([[value]], dtype=np.float32)},
    )


def test_vulkan_tensor_parity_report_records_failures_and_unavailable_canonical_logits() -> None:
    cpu = _capture(provider="cpu", value=1.0)
    vulkan = _capture(provider="vulkan", value=1.01)
    comparisons = compare_tensors(expected=cpu.tensors, actual=vulkan.tensors, atol=1e-4, rtol=1e-4)

    report = build_vulkan_tensor_parity_report(
        audio_path=Path("fixture.wav"),
        model_path=Path("model"),
        precision=Precision.fp32,
        cpu_capture=cpu,
        vulkan_capture=vulkan,
        comparisons=comparisons,
        atol=1e-4,
        rtol=1e-4,
    )
    text = format_vulkan_tensor_parity_report(report)

    assert report.all_passed is False
    assert report.failed_tensors == 1
    assert report.transcript_comparison.exact_match is True
    assert report.canonical_logits.status == "unavailable"
    assert "decoder_first_logits" in text
    assert "NeMo internal" in text
    assert json.dumps(report.to_dict())


def test_write_failure_diagnostics_saves_json_and_npz(tmp_path: Path) -> None:
    cpu = _capture(provider="cpu", value=1.0)
    vulkan = _capture(provider="vulkan", value=2.0)
    comparisons = compare_tensors(expected=cpu.tensors, actual=vulkan.tensors, atol=1e-4, rtol=1e-4)
    report = build_vulkan_tensor_parity_report(
        audio_path=Path("fixture.wav"),
        model_path=Path("model"),
        precision=Precision.fp32,
        cpu_capture=cpu,
        vulkan_capture=vulkan,
        comparisons=comparisons,
    )

    diagnostics = write_failure_diagnostics(
        diagnostics_dir=tmp_path,
        report=report,
        cpu_capture=cpu,
        vulkan_capture=vulkan,
    )

    assert Path(diagnostics["report_json"]).is_file()
    assert Path(diagnostics["cpu_npz"]).is_file()
    assert Path(diagnostics["vulkan_npz"]).is_file()


def test_ensure_vulkan_tensor_parity_providers_requires_vulkan() -> None:
    try:
        ensure_vulkan_tensor_parity_providers(("CPUExecutionProvider",))
    except RuntimeError as exc:
        assert "VulkanExecutionProvider is unavailable" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")
