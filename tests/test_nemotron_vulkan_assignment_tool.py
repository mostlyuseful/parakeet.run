from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "verify_nemotron_vulkan_assignment.py"
SPEC = importlib.util.spec_from_file_location("verify_nemotron_vulkan_assignment", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
verify_tool = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = verify_tool
SPEC.loader.exec_module(verify_tool)


def test_summarize_step_assignment_counts_provider_and_matmul_events(tmp_path: Path) -> None:
    report = verify_tool.summarize_step_assignment(
        step="step0",
        model_path=tmp_path / "encoder-model.onnx",
        provider=verify_tool.VULKAN_EXECUTION_PROVIDER,
        session_providers=(verify_tool.VULKAN_EXECUTION_PROVIDER, verify_tool.CPU_EXECUTION_PROVIDER),
        outputs=[],
        kernel_events=(
            verify_tool.KernelEvent(
                name="MatMul_kernel_time",
                op_name="MatMul",
                provider=verify_tool.VULKAN_EXECUTION_PROVIDER,
                duration_us=12,
            ),
            verify_tool.KernelEvent(
                name="Add_kernel_time",
                op_name="Add",
                provider=verify_tool.CPU_EXECUTION_PROVIDER,
                duration_us=7,
            ),
        ),
        profile_path=None,
        actual_frames=4,
        cache_len_seed=0,
        cpu_vulkan_max_abs_diffs=None,
    )

    assert report.provider_kernel_events == 1
    assert report.provider_matmul_events == 1
    assert report.kernel_provider_counts == {
        verify_tool.CPU_EXECUTION_PROVIDER: 1,
        verify_tool.VULKAN_EXECUTION_PROVIDER: 1,
    }
    assert report.matmul_provider_counts == {verify_tool.VULKAN_EXECUTION_PROVIDER: 1}
    assert report.cpu_vulkan_max_abs_diffs is None


def test_validate_assignment_requirements_checks_both_step0_and_steady_state(tmp_path: Path) -> None:
    step0 = verify_tool.EncoderStepAssignmentReport(
        step="step0",
        model_path=tmp_path / "step0.onnx",
        provider=verify_tool.VULKAN_EXECUTION_PROVIDER,
        session_providers=(verify_tool.VULKAN_EXECUTION_PROVIDER,),
        actual_frames=4,
        cache_len_seed=0,
        output_shapes=(),
        total_kernel_events=1,
        provider_kernel_events=1,
        provider_matmul_events=1,
        kernel_provider_counts={verify_tool.VULKAN_EXECUTION_PROVIDER: 1},
        matmul_provider_counts={verify_tool.VULKAN_EXECUTION_PROVIDER: 1},
        cpu_vulkan_max_abs_diffs=(0.0,),
        profile_path=None,
    )
    steady_state = verify_tool.EncoderStepAssignmentReport(
        step="steady-state",
        model_path=tmp_path / "regular.onnx",
        provider=verify_tool.VULKAN_EXECUTION_PROVIDER,
        session_providers=(verify_tool.VULKAN_EXECUTION_PROVIDER,),
        actual_frames=4,
        cache_len_seed=2,
        output_shapes=(),
        total_kernel_events=1,
        provider_kernel_events=0,
        provider_matmul_events=0,
        kernel_provider_counts={verify_tool.CPU_EXECUTION_PROVIDER: 1},
        matmul_provider_counts={},
        cpu_vulkan_max_abs_diffs=(0.0,),
        profile_path=None,
    )
    report = verify_tool.NemotronEncoderAssignmentReport(
        requested_provider=verify_tool.VULKAN_EXECUTION_PROVIDER,
        runtime_dir=tmp_path,
        step0=step0,
        steady_state=steady_state,
    )

    with pytest.raises(SystemExit, match="steady-state"):
        verify_tool.validate_assignment_requirements(report)


def test_report_to_jsonable_stringifies_paths(tmp_path: Path) -> None:
    step = verify_tool.EncoderStepAssignmentReport(
        step="step0",
        model_path=tmp_path / "step0.onnx",
        provider=verify_tool.CPU_EXECUTION_PROVIDER,
        session_providers=(verify_tool.CPU_EXECUTION_PROVIDER,),
        actual_frames=4,
        cache_len_seed=0,
        output_shapes=((1, 2, 3),),
        total_kernel_events=0,
        provider_kernel_events=0,
        provider_matmul_events=0,
        kernel_provider_counts={},
        matmul_provider_counts={},
        cpu_vulkan_max_abs_diffs=(0.0, 0, 0.0),
        profile_path=tmp_path / "profile.json",
    )
    report = verify_tool.NemotronEncoderAssignmentReport(
        requested_provider=verify_tool.CPU_EXECUTION_PROVIDER,
        runtime_dir=tmp_path,
        step0=step,
        steady_state=step,
    )

    payload = verify_tool.report_to_jsonable(report)

    assert payload["runtime_dir"] == str(tmp_path)
    assert payload["step0"]["model_path"] == str(tmp_path / "step0.onnx")
    assert payload["step0"]["profile_path"] == str(tmp_path / "profile.json")
