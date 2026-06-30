"""Centralized server configuration defaults and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from parakeet_run.config import ModelFamily, Precision, Provider, ResolvedRuntimeConfig, Runtime
from parakeet_run.streaming import OverlappingWindowStreamConfig
from parakeet_run.vad import BackendVadConfig

DEFAULT_BATCH_QUEUE_WINDOW_MS = 0
DEFAULT_MAX_BATCH_SIZE = 1
DEFAULT_MAX_QUEUE_SIZE = 32
DEFAULT_OVERLAPPING_WINDOW_STREAMING_CONFIG = OverlappingWindowStreamConfig()
DEFAULT_BACKEND_VAD_CONFIG = BackendVadConfig()


@dataclass(frozen=True)
class LiveMicConfig:
    """Mic-live tuning shared by WebSocket transport and the local web UI."""

    left_context_secs: float = 6.0
    chunk_secs: float = 0.5
    right_context_secs: float = 0.5
    vad_preroll_ms: int = 250
    vad_silence_hangover_ms: int = 600
    vad_rms_threshold: float = 0.015

    def validate(self) -> None:
        if self.left_context_secs < 0:
            raise ValueError("live mic left_context_secs must be at least 0")
        if self.chunk_secs <= 0:
            raise ValueError("live mic chunk_secs must be greater than 0")
        if self.right_context_secs < 0:
            raise ValueError("live mic right_context_secs must be at least 0")
        if self.vad_preroll_ms < 0:
            raise ValueError("live mic vad_preroll_ms must be at least 0")
        if self.vad_silence_hangover_ms < 0:
            raise ValueError("live mic vad_silence_hangover_ms must be at least 0")
        if self.vad_rms_threshold < 0:
            raise ValueError("live mic vad_rms_threshold must be at least 0")

    def apply_to_streaming(self, config: OverlappingWindowStreamConfig) -> OverlappingWindowStreamConfig:
        return replace(
            config,
            left_context_secs=self.left_context_secs,
            chunk_secs=self.chunk_secs,
            right_context_secs=self.right_context_secs,
        )


@dataclass(frozen=True)
class ServerConfig:
    """Resolved server configuration."""

    model_path: Path
    model_family: ModelFamily = ModelFamily.parakeet
    precision: Precision = Precision.fp32
    runtime: Runtime = Runtime.auto
    provider: Provider = Provider.auto
    runtime_config: ResolvedRuntimeConfig | None = None
    batch_queue_window_ms: int = DEFAULT_BATCH_QUEUE_WINDOW_MS
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    max_queue_size: int = DEFAULT_MAX_QUEUE_SIZE
    warmup_runtime: bool = False
    overlapping_window_streaming: OverlappingWindowStreamConfig = field(
        default_factory=lambda: DEFAULT_OVERLAPPING_WINDOW_STREAMING_CONFIG
    )
    backend_vad: BackendVadConfig = field(default_factory=lambda: DEFAULT_BACKEND_VAD_CONFIG)
    live_mic: LiveMicConfig = field(default_factory=LiveMicConfig)

    def validate(self) -> None:
        self.overlapping_window_streaming.validate()
        self.backend_vad.validate()
        self.live_mic.validate()
