from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "validate_nemotron_live_cpu_vs_vulkan.py"
SPEC = importlib.util.spec_from_file_location("validate_nemotron_live_cpu_vs_vulkan", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
validate_tool = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = validate_tool
SPEC.loader.exec_module(validate_tool)


def test_run_provider_once_parses_last_json_line(monkeypatch, tmp_path: Path) -> None:
    def fake_run(cmd: list[str], check: bool, capture_output: bool, text: bool):
        assert cmd[0] == sys.executable
        assert cmd[-3:] == [str(tmp_path / "model"), str(tmp_path / "audio.wav"), "cpu"]
        assert check is True
        assert capture_output is True
        assert text is True
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout='warning line\n{"provider":"cpu","audio_path":"x.wav","text":"hello","elapsed_seconds":1.25}\n',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    report = validate_tool._run_provider_once(
        model_path=tmp_path / "model",
        audio_path=tmp_path / "audio.wav",
        provider="cpu",
    )

    assert report.provider == "cpu"
    assert report.text == "hello"
    assert report.elapsed_seconds == 1.25


def test_run_live_cpu_vs_vulkan_requires_exact_text_match(monkeypatch, tmp_path: Path) -> None:
    runs = {
        "cpu": validate_tool.ProviderRun(
            provider="cpu",
            audio_path="fixture.wav",
            text="same text",
            elapsed_seconds=1.0,
        ),
        "vulkan": validate_tool.ProviderRun(
            provider="vulkan",
            audio_path="fixture.wav",
            text="same text",
            elapsed_seconds=0.8,
        ),
    }

    monkeypatch.setattr(
        validate_tool,
        "_run_provider_once",
        lambda *, model_path, audio_path, provider: runs[provider],
    )

    report = validate_tool.run_live_cpu_vs_vulkan(
        model_path=tmp_path / "model",
        audio_path=tmp_path / "fixture.wav",
    )

    assert report.exact_match is True
    assert report.cpu.provider == "cpu"
    assert report.vulkan.provider == "vulkan"


def test_main_returns_nonzero_when_any_fixture_mismatches(monkeypatch, tmp_path: Path) -> None:
    audio = tmp_path / "fixture.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr(
        validate_tool,
        "run_live_cpu_vs_vulkan",
        lambda *, model_path, audio_path: validate_tool.CpuVulkanLiveParityReport(
            audio_path=str(audio_path),
            cpu=validate_tool.ProviderRun("cpu", str(audio_path), "cpu text", 1.0),
            vulkan=validate_tool.ProviderRun("vulkan", str(audio_path), "different text", 0.8),
            exact_match=False,
        ),
    )

    rc = validate_tool.main(["--model-path", str(tmp_path / "model"), str(audio), "--json"])

    assert rc == 1
