#!/usr/bin/env python
"""Compare the real Nemotron cache-aware live session between CPU and Vulkan.

This treats the existing standalone CPU live session as the semantic oracle for
hybrid work on this machine. It runs the real live session once with
CPUExecutionProvider semantics and once with Vulkan-backed encoder semantics,
one provider per subprocess, then compares final transcripts and timings.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_AUDIO_PATHS = (
    Path("tests/fixtures/librispeech_dummy_1272-128104-0000.wav"),
    Path("tests/fixtures/librispeech_dummy_1272-128104-0004.wav"),
)


@dataclass(frozen=True)
class ProviderRun:
    provider: str
    audio_path: str
    text: str
    elapsed_seconds: float


@dataclass(frozen=True)
class CpuVulkanLiveParityReport:
    audio_path: str
    cpu: ProviderRun
    vulkan: ProviderRun
    exact_match: bool


def _run_provider_once(*, model_path: Path, audio_path: Path, provider: str) -> ProviderRun:
    script = "\n".join(
        [
            "import json",
            "import sys",
            "import time",
            "from pathlib import Path",
            "from parakeet_run.config import Precision, Provider",
            "from parakeet_run.streaming import NemotronCacheAwareStreamingSession",
            "model_path = Path(sys.argv[1])",
            "audio_path = Path(sys.argv[2])",
            "provider = Provider(sys.argv[3])",
            "session = NemotronCacheAwareStreamingSession(",
            "    model_path=model_path,",
            "    precision=Precision.fp32,",
            "    provider=provider,",
            ")",
            "try:",
            "    data = audio_path.read_bytes()",
            "    started = time.perf_counter()",
            "    for offset in range(0, len(data), 32768):",
            "        session.feed(data[offset : offset + 32768])",
            "    completed = session.finalize()",
            "    elapsed = time.perf_counter() - started",
            "finally:",
            "    session.close()",
            "payload = {",
            "    'provider': provider.value,",
            "    'audio_path': str(audio_path),",
            "    'text': completed.text,",
            "    'elapsed_seconds': elapsed,",
            "}",
            "print(json.dumps(payload))",
        ]
    )
    cmd = [
        sys.executable,
        "-c",
        script,
        str(model_path),
        str(audio_path),
        provider,
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    stdout_lines = [line for line in result.stdout.splitlines() if line.strip()]
    if not stdout_lines:
        raise SystemExit(f"no JSON output from provider run: provider={provider} audio={audio_path}")
    payload = json.loads(stdout_lines[-1])
    return ProviderRun(
        provider=str(payload["provider"]),
        audio_path=str(payload["audio_path"]),
        text=str(payload["text"]),
        elapsed_seconds=float(payload["elapsed_seconds"]),
    )


def run_live_cpu_vs_vulkan(*, model_path: Path, audio_path: Path) -> CpuVulkanLiveParityReport:
    cpu = _run_provider_once(model_path=model_path, audio_path=audio_path, provider="cpu")
    vulkan = _run_provider_once(model_path=model_path, audio_path=audio_path, provider="vulkan")
    return CpuVulkanLiveParityReport(
        audio_path=str(audio_path),
        cpu=cpu,
        vulkan=vulkan,
        exact_match=cpu.text == vulkan.text,
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("audio_paths", nargs="*", type=Path, default=list(DEFAULT_AUDIO_PATHS))
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    reports = [
        run_live_cpu_vs_vulkan(model_path=args.model_path, audio_path=audio_path) for audio_path in args.audio_paths
    ]
    payload: list[dict[str, Any]] = [asdict(report) for report in reports]
    print(json.dumps(payload if args.json else payload, indent=2, sort_keys=True))
    return 0 if all(report.exact_match for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
