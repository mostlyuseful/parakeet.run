"""Compare live WebSocket benchmark results across preset-specific server instances."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parakeet_run.config import ModelFamily, Preset
from parakeet_run.live_server_client import (
    LiveServerBenchmarkResult,
    LiveServerBenchmarkSummary,
    LiveServerClient,
    benchmark_live_file,
    summarize_live_benchmark_results,
)


@dataclass(frozen=True)
class PresetComparisonResult:
    preset: str
    server_url: str
    startup_ms: float | None
    status: str
    status_detail: str | None
    log_path: str
    results: list[LiveServerBenchmarkResult]
    summaries: list[LiveServerBenchmarkSummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "server_url": self.server_url,
            "startup_ms": self.startup_ms,
            "status": self.status,
            "status_detail": self.status_detail,
            "log_path": self.log_path,
            "results": [item.to_dict() for item in self.results],
            "summaries": [item.to_dict() for item in self.summaries],
        }


class PresetServerStartupError(RuntimeError):
    """Raised when a managed preset-specific server fails to become ready."""


class ManagedPresetServer:
    def __init__(
        self,
        *,
        model_path: Path,
        model_family: ModelFamily,
        preset: Preset,
        host: str,
        port: int,
        warmup: bool,
        enable_overlapping_window_streaming: bool,
        log_dir: Path,
        log_level: str = "info",
    ) -> None:
        self.model_path = model_path
        self.model_family = model_family
        self.preset = preset
        self.host = host
        self.port = port
        self.warmup = warmup
        self.enable_overlapping_window_streaming = enable_overlapping_window_streaming
        self.log_dir = log_dir
        self.log_level = log_level
        self.process: subprocess.Popen[str] | None = None
        self.log_path = log_dir / f"{preset.value}-{port}.log"
        self._log_handle = None

    @property
    def server_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, *, startup_timeout_s: float = 180.0, poll_interval_s: float = 0.2) -> float:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            build_server_command(
                model_path=self.model_path,
                model_family=self.model_family,
                preset=self.preset,
                host=self.host,
                port=self.port,
                warmup=self.warmup,
                enable_overlapping_window_streaming=self.enable_overlapping_window_streaming,
                log_level=self.log_level,
            ),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        started = time.perf_counter()
        deadline = started + startup_timeout_s
        while time.perf_counter() < deadline:
            if self.process.poll() is not None:
                raise PresetServerStartupError(
                    f"server exited before readiness for preset {self.preset.value}: {tail_text(self.log_path)}"
                )
            if check_server_ready(self.server_url):
                return 1000.0 * (time.perf_counter() - started)
            time.sleep(poll_interval_s)
        raise PresetServerStartupError(
            f"server readiness timed out for preset {self.preset.value}: {tail_text(self.log_path)}"
        )

    def stop(self) -> None:
        try:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
        finally:
            if self._log_handle is not None:
                self._log_handle.close()
                self._log_handle = None

    def __enter__(self) -> ManagedPresetServer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def resolve_model_family_for_path(model_path: Path) -> ModelFamily:
    manifest_path = model_path.expanduser() / "nemotron-runtime-manifest.json"
    if manifest_path.is_file():
        return ModelFamily.nemotron_streaming
    return ModelFamily.parakeet


def build_server_command(
    *,
    model_path: Path,
    model_family: ModelFamily,
    preset: Preset,
    host: str,
    port: int,
    warmup: bool,
    enable_overlapping_window_streaming: bool,
    log_level: str,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "parakeet_run._server_entry",
        "--model-path",
        str(model_path),
        "--preset",
        preset.value,
        "--model-family",
        model_family.value,
        "--host",
        host,
        "--port",
        str(port),
        "--log-level",
        log_level,
    ]
    command.append("--warmup" if warmup else "--no-warmup")
    if enable_overlapping_window_streaming:
        command.append("--enable-overlapping-window-streaming")
    return command


def find_available_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def check_server_ready(server_url: str, *, timeout_s: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(f"{server_url}/", timeout=timeout_s) as response:
            return 200 <= response.status < 500
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def tail_text(path: Path, *, max_chars: int = 4000) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return "<log unavailable>"
    text = text[-max_chars:]
    return text.strip() or "<empty log>"


def compare_presets(
    *,
    model_path: Path,
    presets: list[Preset],
    fixtures: list[Path],
    runs: int,
    host: str = "127.0.0.1",
    warmup: bool = True,
    enable_overlapping_window_streaming: bool = True,
    chunk_ms: int = 100,
    paced: bool = True,
    startup_timeout_s: float = 180.0,
    log_dir: Path | None = None,
    log_level: str = "info",
    progress_callback: Callable[[str], None] | None = None,
) -> list[PresetComparisonResult]:
    results: list[PresetComparisonResult] = []
    resolved_log_dir = log_dir or Path(".tmp/live-preset-compare")
    model_family = resolve_model_family_for_path(model_path)
    total_runs = len(presets) * len(fixtures) * runs
    completed_runs = 0
    for preset_index, preset in enumerate(presets, start=1):
        port = find_available_port(host)
        server = ManagedPresetServer(
            model_path=model_path,
            model_family=model_family,
            preset=preset,
            host=host,
            port=port,
            warmup=warmup,
            enable_overlapping_window_streaming=enable_overlapping_window_streaming,
            log_dir=resolved_log_dir,
            log_level=log_level,
        )
        with server:
            try:
                if progress_callback is not None:
                    progress_callback(
                        f"[{preset_index}/{len(presets)}] starting preset={preset.value} host={host} port={port}"
                    )
                startup_ms = server.start(startup_timeout_s=startup_timeout_s)
                if progress_callback is not None:
                    progress_callback(
                        f"[{preset_index}/{len(presets)}] ready preset={preset.value} startup_ms={startup_ms:.1f}"
                    )
                client = LiveServerClient(server_url=server.server_url)
                preset_results: list[LiveServerBenchmarkResult] = []
                for fixture_index, fixture in enumerate(fixtures, start=1):
                    for run_index in range(1, runs + 1):
                        if progress_callback is not None:
                            progress_callback(
                                f"[{completed_runs + 1}/{total_runs}] preset={preset.value} fixture={fixture.name} "
                                f"run={run_index}/{runs} fixture_index={fixture_index}/{len(fixtures)}"
                            )
                        result = benchmark_live_file(
                            client=client,
                            audio_path=fixture,
                            chunk_ms=chunk_ms,
                            paced=paced,
                            run_index=run_index,
                        )
                        preset_results.append(result)
                        completed_runs += 1
                        if progress_callback is not None:
                            progress_callback(
                                f"[{completed_runs}/{total_runs}] done preset={preset.value} fixture={fixture.name} "
                                f"run={run_index}/{runs} status={result.status} ttft_ms={result.ttft_ms} "
                                f"final_ms={result.final_latency_ms}"
                            )
                summaries = summarize_live_benchmark_results(preset_results)
                results.append(
                    PresetComparisonResult(
                        preset=preset.value,
                        server_url=server.server_url,
                        startup_ms=startup_ms,
                        status="ok",
                        status_detail=None,
                        log_path=str(server.log_path),
                        results=preset_results,
                        summaries=summaries,
                    )
                )
                if progress_callback is not None:
                    progress_callback(
                        f"[{preset_index}/{len(presets)}] completed preset={preset.value} runs={len(preset_results)}"
                    )
            except Exception as exc:
                if progress_callback is not None:
                    progress_callback(f"[{preset_index}/{len(presets)}] error preset={preset.value}: {exc}")
                results.append(
                    PresetComparisonResult(
                        preset=preset.value,
                        server_url=server.server_url,
                        startup_ms=None,
                        status="error",
                        status_detail=str(exc),
                        log_path=str(server.log_path),
                        results=[],
                        summaries=[],
                    )
                )
    return results


def comparison_results_to_json_dict(results: list[PresetComparisonResult]) -> dict[str, Any]:
    return {
        "comparisons": [item.to_dict() for item in results],
    }
