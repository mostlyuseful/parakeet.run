from __future__ import annotations

import importlib.util
import json
import sys
import wave
from pathlib import Path

from parakeet_run.config import Provider
from parakeet_run.providers import CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER
from parakeet_run.vulkan_eval import AssignmentProof, NemoComparison, TensorParitySummary, VulkanEvalRun

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
_TOOL_PATH = _TOOLS_DIR / "eval_vulkan_path.py"
_SPEC = importlib.util.spec_from_file_location("eval_vulkan_path", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_eval_vulkan_path = importlib.util.module_from_spec(_SPEC)
sys.path.insert(0, str(_TOOLS_DIR))
sys.modules[_SPEC.name] = _eval_vulkan_path
_SPEC.loader.exec_module(_eval_vulkan_path)


def _wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 16_000)


def _run(provider: Provider, index: int) -> VulkanEvalRun:
    backend_provider = CPU_EXECUTION_PROVIDER if provider is Provider.cpu else VULKAN_EXECUTION_PROVIDER
    seconds = 1.0 + index / 10.0 if provider is Provider.cpu else 0.5 + index / 10.0
    return VulkanEvalRun(
        input="fixture.wav",
        provider=backend_provider,
        requested_provider=provider.value,
        precision="fp32",
        model_load_wall_clock_seconds=0.1,
        warmup_iterations=1,
        steady_state_iterations=1,
        per_iteration_wall_clock_seconds=(seconds,),
        steady_state_avg_wall_clock_seconds=seconds,
        steady_state_median_wall_clock_seconds=seconds,
        steady_state_avg_real_time_factor=seconds,
        steady_state_median_real_time_factor=seconds,
        transcript="hello",
        transcript_chars=5,
        fallback_used=False,
        fallback_reason=None,
    )


def test_eval_vulkan_path_defaults_to_three_repetitions_on_ac(tmp_path: Path, monkeypatch) -> None:
    import parakeet_run.benchmark as benchmark

    audio = tmp_path / "fixture.wav"
    model = tmp_path / "model"
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    model.mkdir()
    _wav(audio)
    power_status = {"power_source": "ac", "power_supplies": []}
    calls: list[Provider] = []

    monkeypatch.setattr(
        _eval_vulkan_path,
        "require_cpu_and_vulkan_available",
        lambda: (VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER),
    )
    monkeypatch.setattr(_eval_vulkan_path, "detect_power_status", lambda: power_status)
    monkeypatch.setattr(benchmark, "detect_power_status", lambda: power_status)
    monkeypatch.setattr(
        _eval_vulkan_path,
        "_run_assignment_proof",
        lambda **_: AssignmentProof(status="passed", reason=None, report={}),
    )
    monkeypatch.setattr(
        _eval_vulkan_path,
        "_run_nemo_comparison",
        lambda **_: NemoComparison(
            status="unavailable",
            reason="test",
            nemo_text=None,
            cpu_exact_match=None,
            vulkan_exact_match=None,
            cpu_normalized_wer=None,
            cpu_normalized_cer=None,
            vulkan_normalized_wer=None,
            vulkan_normalized_cer=None,
        ),
    )
    monkeypatch.setattr(
        _eval_vulkan_path,
        "_run_tensor_parity",
        lambda **_: TensorParitySummary(
            status="unavailable",
            reason="test",
            atol=1e-4,
            rtol=1e-4,
            all_passed=None,
            compared_tensors=0,
            failed_tensors=0,
            comparisons=(),
            covered_boundaries=(),
            unavailable_boundaries=(),
        ),
    )

    def fake_eval(**kwargs) -> VulkanEvalRun:
        provider = kwargs["provider"]
        calls.append(provider)
        return _run(provider, len(calls))

    monkeypatch.setattr(_eval_vulkan_path, "run_provider_recognize_eval", fake_eval)

    rc = _eval_vulkan_path.main(
        [
            str(audio),
            "--model-path",
            str(model),
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
            "--skip-nemo",
            "--skip-tensor-parity",
        ]
    )

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert rc == 0
    assert calls == [Provider.cpu, Provider.vulkan, Provider.cpu, Provider.vulkan, Provider.cpu, Provider.vulkan]
    assert payload["benchmark_repetitions"] == 3
    assert payload["environment"]["power_source"] == "ac"
    assert "benchmark_repetitions: 3" in md_out.read_text(encoding="utf-8")


def test_eval_vulkan_path_rejects_multiple_repetitions_off_ac(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "fixture.wav"
    model = tmp_path / "model"
    model.mkdir()
    _wav(audio)
    monkeypatch.setattr(
        _eval_vulkan_path,
        "require_cpu_and_vulkan_available",
        lambda: (VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER),
    )
    monkeypatch.setattr(
        _eval_vulkan_path, "detect_power_status", lambda: {"power_source": "battery", "power_supplies": []}
    )

    rc = _eval_vulkan_path.main([str(audio), "--model-path", str(model), "--repetitions", "3"])

    assert rc == 2
