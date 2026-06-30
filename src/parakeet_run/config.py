"""Configuration types for CLI entry points."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Backend(str, Enum):
    """Supported transcription backend selectors."""

    mock = "mock"
    onnx = "onnx"


class Provider(str, Enum):
    """Supported execution provider selectors."""

    auto = "auto"
    cpu = "cpu"
    vulkan = "vulkan"


class Runtime(str, Enum):
    """Supported user-facing runtime selectors."""

    auto = "auto"
    cpu = "cpu"
    nemotron_no_ort = "nemotron-no-ort"
    ort_vulkan = "ort-vulkan"
    standalone_vulkan_fast = "standalone-vulkan-fast"
    standalone_vulkan_exact = "standalone-vulkan-exact"


class Precision(str, Enum):
    """Supported model precision selectors."""

    fp32 = "fp32"
    int8 = "int8"


class Preset(str, Enum):
    """High-level invocation presets."""

    auto = "auto"
    live_safe = "live-safe"
    live_best = "live-best"
    diagnostic = "diagnostic"
    parakeet_ort_cpu = "parakeet-ort-cpu"
    parakeet_ort_vulkan = "parakeet-ort-vulkan"
    nemotron_ort_cpu = "nemotron-ort-cpu"
    nemotron_ort_vulkan = "nemotron-ort-vulkan"
    nemotron_no_ort_cpu = "nemotron-no-ort-cpu"
    nemotron_no_ort_vulkan = "nemotron-no-ort-vulkan"


class ModelFamily(str, Enum):
    """Supported model-family selectors."""

    parakeet = "parakeet"
    nemotron_streaming = "nemotron-streaming"


class OutputFormat(str, Enum):
    """Supported batch CLI output formats."""

    text = "text"
    json = "json"


STDIN_MARKER = "-"
MODEL_PATH_HELP = (
    "A model path is required for the ONNX backend. Download the model with "
    "`uvx --with=huggingface_hub hf download istupakov/parakeet-tdt-0.6b-v3-onnx` "
    "and pass its local directory with --model-path or PARAKEET_MODEL_PATH."
)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VULKAN_Q4_LIB = REPO_ROOT / ".tmp/vulkan-q4-lib/libvulkan_q4_fused.so"
DEFAULT_NO_ORT_ARTIFACT_DIR = REPO_ROOT / ".tmp/nemotron-cpp-int4-graph-plan/artifact"
DEFAULT_NO_ORT_EXTENSION_BUILD_DIR = REPO_ROOT / ".tmp/nemotron-int4-mixed-release-extension-build"
DEFAULT_NO_ORT_DECODER_JOINT_ARTIFACT_DIR = REPO_ROOT / ".tmp/nemotron-decoder-joint/artifact"
NEMOTRON_TORCH_NUM_THREADS_ENV = "PARAKEET_NEMOTRON_TORCH_NUM_THREADS"
NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV = "PARAKEET_NEMOTRON_TORCH_NUM_INTEROP_THREADS"
NEMOTRON_ORT_INTRA_OP_THREADS_ENV = "PARAKEET_NEMOTRON_ORT_INTRA_OP_THREADS"
NEMOTRON_ORT_INTER_OP_THREADS_ENV = "PARAKEET_NEMOTRON_ORT_INTER_OP_THREADS"
NEMOTRON_ORT_EXECUTION_MODE_ENV = "PARAKEET_NEMOTRON_ORT_EXECUTION_MODE"
NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV = "PARAKEET_NEMOTRON_ORT_GRAPH_OPTIMIZATION"
NEMOTRON_VULKAN_ENV = "PARAKEET_NEMOTRON_VULKAN"
NEMOTRON_VULKAN_FFN_ENV = "PARAKEET_NEMOTRON_VULKAN_FFN"
VULKAN_Q4_LIB_ENV = "PARAKEET_VULKAN_Q4_LIB"


@dataclass(frozen=True)
class BatchConfig:
    """Resolved batch CLI configuration."""

    input_paths: tuple[str, ...]
    backend: Backend
    model_family: ModelFamily
    model_path: Path | None
    preset: Preset
    runtime: Runtime
    provider: Provider
    runtime_config: ResolvedRuntimeConfig
    precision: Precision
    batch_size: int
    output_format: OutputFormat
    out_dir: Path | None
    benchmark: bool
    stream: bool

    @property
    def uses_stdin(self) -> bool:
        return STDIN_MARKER in self.input_paths


@dataclass(frozen=True)
class PresetSelection:
    """Resolved preset-to-runtime/provider/model-family mapping."""

    preset: Preset
    model_family: ModelFamily
    runtime: Runtime
    provider: Provider


@dataclass(frozen=True)
class RuntimeProbe:
    """One runtime availability probe result."""

    key: str
    status: str
    detail: str | None = None


@dataclass(frozen=True)
class NemotronRuntimeProbeResult:
    """Probe results used for preset runtime selection."""

    runtime_dir_compatible: RuntimeProbe
    no_ort_artifact_dir: RuntimeProbe
    no_ort_extension_build_dir: RuntimeProbe
    no_ort_decoder_joint_artifact_dir: RuntimeProbe
    vulkan_q4_lib: RuntimeProbe
    vulkan_runtime: RuntimeProbe

    @property
    def items(self) -> tuple[RuntimeProbe, ...]:
        return (
            self.runtime_dir_compatible,
            self.no_ort_artifact_dir,
            self.no_ort_extension_build_dir,
            self.no_ort_decoder_joint_artifact_dir,
            self.vulkan_q4_lib,
            self.vulkan_runtime,
        )

    @property
    def no_ort_cpu_available(self) -> bool:
        required = (
            self.runtime_dir_compatible,
            self.no_ort_artifact_dir,
            self.no_ort_extension_build_dir,
            self.no_ort_decoder_joint_artifact_dir,
        )
        return all(item.status == "available" for item in required)

    @property
    def no_ort_vulkan_available(self) -> bool:
        return (
            self.no_ort_cpu_available
            and self.vulkan_q4_lib.status == "available"
            and self.vulkan_runtime.status == "available"
        )

    def first_failure_detail(self, *, include_vulkan: bool) -> str:
        probes = [
            self.runtime_dir_compatible,
            self.no_ort_artifact_dir,
            self.no_ort_extension_build_dir,
            self.no_ort_decoder_joint_artifact_dir,
        ]
        if include_vulkan:
            probes.extend((self.vulkan_q4_lib, self.vulkan_runtime))
        for probe in probes:
            if probe.status != "available":
                return f"{probe.key}: {probe.detail or probe.status}"
        return "all probes available"


@dataclass(frozen=True)
class ResolvedRuntimeConfig:
    """Typed preset/env-resolved runtime configuration for Nemotron execution."""

    preset: Preset
    model_family: ModelFamily
    runtime: Runtime
    provider: Provider
    selection_reason: str | None = None
    probe_results: tuple[RuntimeProbe, ...] = ()
    nemotron_torch_num_threads: int | None = None
    nemotron_torch_num_interop_threads: int | None = None
    nemotron_ort_intra_op_threads: int | None = None
    nemotron_ort_inter_op_threads: int | None = None
    nemotron_ort_execution_mode: str | None = None
    nemotron_ort_graph_optimization: str | None = None
    nemotron_no_ort_vulkan_enabled: bool | None = None
    nemotron_no_ort_vulkan_ffn_mode: str | None = None
    vulkan_q4_lib_path: Path | None = None
    setting_sources: tuple[tuple[str, str], ...] = ()

    def source_for(self, key: str) -> str:
        return dict(self.setting_sources).get(key, "default")

    def env_overrides(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.nemotron_torch_num_threads is not None:
            env[NEMOTRON_TORCH_NUM_THREADS_ENV] = str(self.nemotron_torch_num_threads)
        if self.nemotron_torch_num_interop_threads is not None:
            env[NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV] = str(self.nemotron_torch_num_interop_threads)
        if self.nemotron_ort_intra_op_threads is not None:
            env[NEMOTRON_ORT_INTRA_OP_THREADS_ENV] = str(self.nemotron_ort_intra_op_threads)
        if self.nemotron_ort_inter_op_threads is not None:
            env[NEMOTRON_ORT_INTER_OP_THREADS_ENV] = str(self.nemotron_ort_inter_op_threads)
        if self.nemotron_ort_execution_mode is not None:
            env[NEMOTRON_ORT_EXECUTION_MODE_ENV] = self.nemotron_ort_execution_mode
        if self.nemotron_ort_graph_optimization is not None:
            env[NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV] = self.nemotron_ort_graph_optimization
        if self.nemotron_no_ort_vulkan_enabled is not None:
            env[NEMOTRON_VULKAN_ENV] = "1" if self.nemotron_no_ort_vulkan_enabled else "0"
        if self.nemotron_no_ort_vulkan_ffn_mode is not None:
            env[NEMOTRON_VULKAN_FFN_ENV] = self.nemotron_no_ort_vulkan_ffn_mode
        if self.vulkan_q4_lib_path is not None:
            env[VULKAN_Q4_LIB_ENV] = str(self.vulkan_q4_lib_path)
        return env

    def summary_items(self) -> tuple[str, ...]:
        items: list[str] = []
        fields = (
            (NEMOTRON_TORCH_NUM_THREADS_ENV, self.nemotron_torch_num_threads),
            (NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV, self.nemotron_torch_num_interop_threads),
            (NEMOTRON_ORT_INTRA_OP_THREADS_ENV, self.nemotron_ort_intra_op_threads),
            (NEMOTRON_ORT_INTER_OP_THREADS_ENV, self.nemotron_ort_inter_op_threads),
            (NEMOTRON_ORT_EXECUTION_MODE_ENV, self.nemotron_ort_execution_mode),
            (NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV, self.nemotron_ort_graph_optimization),
            (NEMOTRON_VULKAN_ENV, self.nemotron_no_ort_vulkan_enabled),
            (NEMOTRON_VULKAN_FFN_ENV, self.nemotron_no_ort_vulkan_ffn_mode),
            (VULKAN_Q4_LIB_ENV, self.vulkan_q4_lib_path),
        )
        for key, value in fields:
            if value is None:
                continue
            rendered = str(value).lower() if isinstance(value, bool) else str(value)
            items.append(f"{key}={rendered}({self.source_for(key)})")
        return tuple(items)


@contextmanager
def applied_runtime_env(runtime_config: ResolvedRuntimeConfig | None) -> Iterator[None]:
    """Temporarily apply resolved runtime env overrides for legacy/native integrations."""

    if runtime_config is None:
        yield
        return
    overrides = runtime_config.env_overrides()
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        for key, value in overrides.items():
            os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _parse_positive_int_env(name: str) -> int | None:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return None
    value = int(raw_value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw_value!r}")
    return value


def _parse_bool_env(name: str) -> bool | None:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return None
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be one of 1/0/true/false/yes/no/on/off, got {raw_value!r}")


def _parse_choice_env(name: str, choices: set[str]) -> str | None:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return None
    normalized = raw_value.strip().lower()
    if normalized not in choices:
        allowed = ", ".join(sorted(choices))
        raise ValueError(f"{name} must be one of {allowed}, got {raw_value!r}")
    return normalized


def _parse_path_env(name: str) -> Path | None:
    raw_value = os.environ.get(name)
    return Path(raw_value).expanduser() if raw_value else None


def _resolve_setting(
    *,
    env_name: str,
    preset_value,
    env_reader,
) -> tuple[object | None, str]:
    env_value = env_reader(env_name)
    if env_value is not None:
        return env_value, "override"
    if preset_value is not None:
        return preset_value, "preset"
    return None, "default"


def _probe_exists(key: str, path: Path, *, require_glob: str | None = None) -> RuntimeProbe:
    if not path.exists():
        return RuntimeProbe(key=key, status="unavailable", detail=f"missing path: {path}")
    if require_glob is not None and not any(path.glob(require_glob)):
        return RuntimeProbe(key=key, status="unavailable", detail=f"missing {require_glob} under {path}")
    return RuntimeProbe(key=key, status="available", detail=str(path))


def probe_nemotron_runtime_support(
    *,
    model_path: Path | None,
    vulkan_q4_lib_path: Path | None,
) -> NemotronRuntimeProbeResult:
    if model_path is None:
        runtime_dir_probe = RuntimeProbe(
            key="runtime_dir_compatible",
            status="unsupported",
            detail="model path not supplied",
        )
    else:
        try:
            from parakeet_run.nemotron_model import validate_nemotron_runtime_dir

            validate_nemotron_runtime_dir(model_path)
            runtime_dir_probe = RuntimeProbe(key="runtime_dir_compatible", status="available", detail=str(model_path))
        except Exception as exc:
            runtime_dir_probe = RuntimeProbe(key="runtime_dir_compatible", status="unavailable", detail=str(exc))

    artifact_probe = _probe_exists(
        "no_ort_artifact_dir",
        _parse_path_env("PARAKEET_NEMOTRON_NO_ORT_ARTIFACT_DIR") or DEFAULT_NO_ORT_ARTIFACT_DIR,
    )
    extension_probe = _probe_exists(
        "no_ort_extension_build_dir",
        _parse_path_env("PARAKEET_NEMOTRON_NO_ORT_EXTENSION_BUILD_DIR") or DEFAULT_NO_ORT_EXTENSION_BUILD_DIR,
        require_glob="_nemotron_int4_encoder*.so",
    )
    decoder_probe = _probe_exists(
        "no_ort_decoder_joint_artifact_dir",
        _parse_path_env("PARAKEET_NEMOTRON_NO_ORT_DECODER_JOINT_ARTIFACT_DIR")
        or DEFAULT_NO_ORT_DECODER_JOINT_ARTIFACT_DIR,
    )

    if vulkan_q4_lib_path is None:
        vulkan_lib_probe = RuntimeProbe(
            key="vulkan_q4_lib",
            status="unavailable",
            detail="no Vulkan q4 shared library path configured",
        )
        vulkan_runtime_probe = RuntimeProbe(
            key="vulkan_runtime",
            status="unsupported",
            detail="skipped because Vulkan q4 library is unavailable",
        )
    elif not vulkan_q4_lib_path.exists():
        vulkan_lib_probe = RuntimeProbe(
            key="vulkan_q4_lib",
            status="unavailable",
            detail=f"missing shared library: {vulkan_q4_lib_path}",
        )
        vulkan_runtime_probe = RuntimeProbe(
            key="vulkan_runtime",
            status="unsupported",
            detail="skipped because Vulkan q4 library is unavailable",
        )
    else:
        try:
            import ctypes

            lib = ctypes.CDLL(str(vulkan_q4_lib_path))
            vulkan_lib_probe = RuntimeProbe(key="vulkan_q4_lib", status="available", detail=str(vulkan_q4_lib_path))
            lib.q4_fused_create.argtypes = [
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
            ]
            lib.q4_fused_create.restype = ctypes.c_void_p
            lib.q4_fused_destroy.argtypes = [ctypes.c_void_p]
            lib.q4_fused_destroy.restype = None
            q4 = (ctypes.c_uint32 * 256)()
            scales = (ctypes.c_float * 16)()
            handle = lib.q4_fused_create(q4, 256, scales, 16, 128, 16)
            if handle:
                lib.q4_fused_destroy(handle)
                vulkan_runtime_probe = RuntimeProbe(
                    key="vulkan_runtime",
                    status="available",
                    detail="q4_fused_create probe succeeded",
                )
            else:
                vulkan_runtime_probe = RuntimeProbe(
                    key="vulkan_runtime",
                    status="unavailable",
                    detail="q4_fused_create returned null handle",
                )
        except Exception as exc:
            vulkan_lib_probe = RuntimeProbe(
                key="vulkan_q4_lib",
                status="unavailable",
                detail=f"failed to load shared library: {exc}",
            )
            vulkan_runtime_probe = RuntimeProbe(
                key="vulkan_runtime",
                status="unavailable",
                detail=str(exc),
            )

    return NemotronRuntimeProbeResult(
        runtime_dir_compatible=runtime_dir_probe,
        no_ort_artifact_dir=artifact_probe,
        no_ort_extension_build_dir=extension_probe,
        no_ort_decoder_joint_artifact_dir=decoder_probe,
        vulkan_q4_lib=vulkan_lib_probe,
        vulkan_runtime=vulkan_runtime_probe,
    )


def probe_ort_vulkan_support() -> RuntimeProbe:
    try:
        from parakeet_run.providers import VULKAN_EXECUTION_PROVIDER, available_onnxruntime_providers

        available = available_onnxruntime_providers()
    except Exception as exc:
        return RuntimeProbe(key="ort_vulkan_provider", status="unavailable", detail=str(exc))
    if VULKAN_EXECUTION_PROVIDER in available:
        return RuntimeProbe(key="ort_vulkan_provider", status="available", detail=VULKAN_EXECUTION_PROVIDER)
    return RuntimeProbe(
        key="ort_vulkan_provider",
        status="unavailable",
        detail=f"{VULKAN_EXECUTION_PROVIDER} not available",
    )


def resolve_preset_selection(
    *,
    preset: Preset,
    model_family: ModelFamily,
    runtime: Runtime,
    provider: Provider,
) -> PresetSelection:
    """Resolve a high-level preset and validate explicit overrides."""

    if preset in (Preset.auto, Preset.diagnostic):
        return PresetSelection(preset=preset, model_family=model_family, runtime=runtime, provider=provider)

    if preset is Preset.live_safe:
        preset_model_family = model_family
        preset_runtime = Runtime.cpu
        preset_provider = Provider.cpu
    elif preset is Preset.live_best:
        preset_model_family = model_family
        preset_runtime = Runtime.nemotron_no_ort if model_family is ModelFamily.nemotron_streaming else Runtime.cpu
        preset_provider = Provider.cpu
    elif preset is Preset.parakeet_ort_cpu:
        preset_model_family = ModelFamily.parakeet
        preset_runtime = Runtime.cpu
        preset_provider = Provider.cpu
    elif preset is Preset.parakeet_ort_vulkan:
        preset_model_family = ModelFamily.parakeet
        preset_runtime = Runtime.ort_vulkan
        preset_provider = Provider.vulkan
    elif preset is Preset.nemotron_ort_cpu:
        preset_model_family = ModelFamily.nemotron_streaming
        preset_runtime = Runtime.cpu
        preset_provider = Provider.cpu
    elif preset is Preset.nemotron_ort_vulkan:
        preset_model_family = ModelFamily.nemotron_streaming
        preset_runtime = Runtime.ort_vulkan
        preset_provider = Provider.vulkan
    elif preset is Preset.nemotron_no_ort_cpu:
        preset_model_family = ModelFamily.nemotron_streaming
        preset_runtime = Runtime.nemotron_no_ort
        preset_provider = Provider.cpu
    elif preset is Preset.nemotron_no_ort_vulkan:
        preset_model_family = ModelFamily.nemotron_streaming
        preset_runtime = Runtime.nemotron_no_ort
        preset_provider = Provider.cpu
    else:
        raise ValueError(f"unsupported preset: {preset}")

    if runtime is not Runtime.auto and runtime is not preset_runtime:
        raise ValueError(
            f"--preset {preset.value} conflicts with --runtime {runtime.value}; "
            f"omit --runtime or use --runtime {preset_runtime.value}"
        )
    if provider is not Provider.auto and provider is not preset_provider:
        raise ValueError(
            f"--preset {preset.value} conflicts with --provider {provider.value}; "
            f"omit --provider or use --provider {preset_provider.value}"
        )

    return PresetSelection(
        preset=preset,
        model_family=preset_model_family,
        runtime=preset_runtime,
        provider=preset_provider,
    )


def resolve_runtime_provider(*, runtime: Runtime, provider: Provider) -> Provider:
    """Resolve a user-facing runtime selector into an ONNX provider request."""

    if runtime is Runtime.auto:
        return provider
    if runtime is Runtime.cpu:
        if provider not in (Provider.auto, Provider.cpu):
            raise ValueError("--runtime cpu is incompatible with --provider vulkan")
        return Provider.cpu
    if runtime is Runtime.nemotron_no_ort:
        if provider not in (Provider.auto, Provider.cpu):
            raise ValueError("--runtime nemotron-no-ort is incompatible with --provider vulkan")
        return Provider.cpu
    if runtime is Runtime.ort_vulkan:
        if provider not in (Provider.auto, Provider.vulkan):
            raise ValueError("--runtime ort-vulkan is incompatible with --provider cpu")
        return Provider.vulkan
    if runtime in (Runtime.standalone_vulkan_fast, Runtime.standalone_vulkan_exact):
        if provider is not Provider.auto:
            raise ValueError(f"--provider is not supported with --runtime {runtime.value}")
        return Provider.cpu
    raise ValueError(f"unsupported runtime: {runtime}")


def build_resolved_runtime_config(
    *,
    preset: Preset,
    model_family: ModelFamily,
    runtime: Runtime,
    provider: Provider,
    model_path: Path | None = None,
) -> ResolvedRuntimeConfig:
    """Resolve runtime/provider plus preset-managed runtime tuning."""

    preset_selection = resolve_preset_selection(
        preset=preset,
        model_family=model_family,
        runtime=runtime,
        provider=provider,
    )
    selected_model_family = preset_selection.model_family
    selected_runtime = preset_selection.runtime
    selected_provider = preset_selection.provider
    selection_reason: str | None = None
    probe_results: tuple[RuntimeProbe, ...] = ()

    auto_managed_nemotron = (
        preset is Preset.auto
        and selected_model_family is ModelFamily.nemotron_streaming
        and runtime is Runtime.auto
        and provider is Provider.auto
    )
    live_best_nemotron = preset is Preset.live_best and selected_model_family is ModelFamily.nemotron_streaming
    explicit_no_ort_cpu = preset is Preset.nemotron_no_ort_cpu
    explicit_no_ort_vulkan = preset is Preset.nemotron_no_ort_vulkan
    explicit_ort_vulkan = preset in (
        Preset.parakeet_ort_vulkan,
        Preset.nemotron_ort_vulkan,
    )
    probe_vulkan_q4_lib = _parse_path_env(VULKAN_Q4_LIB_ENV) or DEFAULT_VULKAN_Q4_LIB
    if model_path is not None and (
        auto_managed_nemotron or live_best_nemotron or explicit_no_ort_cpu or explicit_no_ort_vulkan
    ):
        probe = probe_nemotron_runtime_support(
            model_path=model_path,
            vulkan_q4_lib_path=probe_vulkan_q4_lib,
        )
        probe_results = probe.items
        if live_best_nemotron:
            if probe.no_ort_vulkan_available:
                selected_runtime = Runtime.nemotron_no_ort
                selected_provider = Provider.cpu
                selection_reason = "selected live-best no-ORT Vulkan+CPU path"
            elif probe.no_ort_cpu_available:
                selected_runtime = Runtime.nemotron_no_ort
                selected_provider = Provider.cpu
                selection_reason = (
                    "degraded fallback: native no-ORT Vulkan unavailable; using no-ORT CPU "
                    f"({probe.first_failure_detail(include_vulkan=True)})"
                )
            else:
                selected_runtime = Runtime.cpu
                selected_provider = Provider.cpu
                selection_reason = (
                    "degraded fallback: no-ORT runtime unavailable; using ORT CPU "
                    f"({probe.first_failure_detail(include_vulkan=False)})"
                )
        elif auto_managed_nemotron:
            if probe.no_ort_cpu_available:
                selected_runtime = Runtime.nemotron_no_ort
                selected_provider = Provider.cpu
                selection_reason = "auto selected no-ORT CPU live path"
            else:
                selected_runtime = Runtime.cpu
                selected_provider = Provider.cpu
                selection_reason = (
                    "auto fallback: no-ORT runtime unavailable; using ORT CPU "
                    f"({probe.first_failure_detail(include_vulkan=False)})"
                )
        elif explicit_no_ort_vulkan:
            selection_reason = (
                "explicit preset requested no-ORT Vulkan+CPU"
                if probe.no_ort_vulkan_available
                else "explicit preset requested no-ORT Vulkan+CPU but local probe reported unavailable "
                f"({probe.first_failure_detail(include_vulkan=True)})"
            )
        elif explicit_no_ort_cpu:
            selection_reason = (
                "explicit preset requested no-ORT CPU"
                if probe.no_ort_cpu_available
                else "explicit preset requested no-ORT CPU but local probe reported unavailable "
                f"({probe.first_failure_detail(include_vulkan=False)})"
            )
    elif live_best_nemotron:
        selection_reason = "probe skipped; model path unavailable, using live-best preset runtime hint"
    elif explicit_no_ort_vulkan:
        selection_reason = (
            "explicit preset requested no-ORT Vulkan+CPU; probe skipped because model path is unavailable"
        )
    elif explicit_no_ort_cpu:
        selection_reason = "explicit preset requested no-ORT CPU; probe skipped because model path is unavailable"

    if explicit_ort_vulkan:
        ort_vulkan_probe = probe_ort_vulkan_support()
        probe_results = probe_results + (ort_vulkan_probe,)
        selection_reason = (
            f"explicit preset requested ORT Vulkan ({ort_vulkan_probe.detail})"
            if ort_vulkan_probe.status == "available"
            else (
                "explicit preset requested ORT Vulkan but provider probe reported unavailable "
                f"({ort_vulkan_probe.detail})"
            )
        )

    resolved_provider = resolve_runtime_provider(runtime=selected_runtime, provider=selected_provider)

    explicit_nemotron_preset = preset in (
        Preset.nemotron_ort_cpu,
        Preset.nemotron_ort_vulkan,
        Preset.nemotron_no_ort_cpu,
        Preset.nemotron_no_ort_vulkan,
    )
    nemotron_preset_defaults = selected_model_family is ModelFamily.nemotron_streaming and (
        preset in (Preset.live_safe, Preset.live_best) or auto_managed_nemotron or explicit_nemotron_preset
    )
    torch_threads_preset = 1 if nemotron_preset_defaults else None
    torch_interop_preset = 1 if nemotron_preset_defaults else None
    ort_intra_preset = 4 if nemotron_preset_defaults else None
    ort_inter_preset = 1 if nemotron_preset_defaults else None
    ort_execution_preset = "sequential" if nemotron_preset_defaults else None
    ort_graph_preset = "all" if nemotron_preset_defaults else None
    explicit_no_ort_vulkan_preset = preset is Preset.nemotron_no_ort_vulkan
    if explicit_no_ort_vulkan_preset:
        no_ort_vulkan_preset: bool | None = True
    elif (
        selected_runtime is Runtime.nemotron_no_ort and selection_reason == "selected live-best no-ORT Vulkan+CPU path"
    ):
        no_ort_vulkan_preset = True
    elif live_best_nemotron or auto_managed_nemotron or preset is Preset.nemotron_no_ort_cpu:
        no_ort_vulkan_preset = False
    else:
        no_ort_vulkan_preset = None
    no_ort_vulkan_ffn_preset = "both" if no_ort_vulkan_preset else None
    vulkan_q4_lib_preset = probe_vulkan_q4_lib if no_ort_vulkan_preset else None

    torch_threads, torch_threads_source = _resolve_setting(
        env_name=NEMOTRON_TORCH_NUM_THREADS_ENV,
        preset_value=torch_threads_preset,
        env_reader=_parse_positive_int_env,
    )
    torch_interop, torch_interop_source = _resolve_setting(
        env_name=NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV,
        preset_value=torch_interop_preset,
        env_reader=_parse_positive_int_env,
    )
    ort_intra, ort_intra_source = _resolve_setting(
        env_name=NEMOTRON_ORT_INTRA_OP_THREADS_ENV,
        preset_value=ort_intra_preset,
        env_reader=_parse_positive_int_env,
    )
    ort_inter, ort_inter_source = _resolve_setting(
        env_name=NEMOTRON_ORT_INTER_OP_THREADS_ENV,
        preset_value=ort_inter_preset,
        env_reader=_parse_positive_int_env,
    )
    ort_execution, ort_execution_source = _resolve_setting(
        env_name=NEMOTRON_ORT_EXECUTION_MODE_ENV,
        preset_value=ort_execution_preset,
        env_reader=lambda name: _parse_choice_env(name, {"sequential", "parallel"}),
    )
    ort_graph, ort_graph_source = _resolve_setting(
        env_name=NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV,
        preset_value=ort_graph_preset,
        env_reader=lambda name: _parse_choice_env(name, {"disable", "basic", "extended", "all"}),
    )
    no_ort_vulkan, no_ort_vulkan_source = _resolve_setting(
        env_name=NEMOTRON_VULKAN_ENV,
        preset_value=no_ort_vulkan_preset,
        env_reader=_parse_bool_env,
    )
    no_ort_vulkan_ffn, no_ort_vulkan_ffn_source = _resolve_setting(
        env_name=NEMOTRON_VULKAN_FFN_ENV,
        preset_value=no_ort_vulkan_ffn_preset,
        env_reader=lambda name: _parse_choice_env(name, {"both", "ffn1", "ffn2", "none"}),
    )
    vulkan_q4_lib, vulkan_q4_lib_source = _resolve_setting(
        env_name=VULKAN_Q4_LIB_ENV,
        preset_value=vulkan_q4_lib_preset,
        env_reader=_parse_path_env,
    )

    return ResolvedRuntimeConfig(
        preset=preset_selection.preset,
        model_family=selected_model_family,
        runtime=selected_runtime,
        provider=resolved_provider,
        selection_reason=selection_reason,
        probe_results=probe_results,
        nemotron_torch_num_threads=torch_threads,
        nemotron_torch_num_interop_threads=torch_interop,
        nemotron_ort_intra_op_threads=ort_intra,
        nemotron_ort_inter_op_threads=ort_inter,
        nemotron_ort_execution_mode=ort_execution,
        nemotron_ort_graph_optimization=ort_graph,
        nemotron_no_ort_vulkan_enabled=no_ort_vulkan,
        nemotron_no_ort_vulkan_ffn_mode=no_ort_vulkan_ffn,
        vulkan_q4_lib_path=vulkan_q4_lib,
        setting_sources=(
            (NEMOTRON_TORCH_NUM_THREADS_ENV, torch_threads_source),
            (NEMOTRON_TORCH_NUM_INTEROP_THREADS_ENV, torch_interop_source),
            (NEMOTRON_ORT_INTRA_OP_THREADS_ENV, ort_intra_source),
            (NEMOTRON_ORT_INTER_OP_THREADS_ENV, ort_inter_source),
            (NEMOTRON_ORT_EXECUTION_MODE_ENV, ort_execution_source),
            (NEMOTRON_ORT_GRAPH_OPTIMIZATION_ENV, ort_graph_source),
            (NEMOTRON_VULKAN_ENV, no_ort_vulkan_source),
            (NEMOTRON_VULKAN_FFN_ENV, no_ort_vulkan_ffn_source),
            (VULKAN_Q4_LIB_ENV, vulkan_q4_lib_source),
        ),
    )


def build_batch_config(
    *,
    input_paths: list[str],
    backend: Backend,
    model_family: ModelFamily,
    model_path: Path | None,
    preset: Preset = Preset.auto,
    runtime: Runtime = Runtime.auto,
    provider: Provider = Provider.auto,
    precision: Precision = Precision.fp32,
    batch_size: int = 1,
    output_format: OutputFormat = OutputFormat.text,
    out_dir: Path | None = None,
    benchmark: bool = False,
    stream: bool = False,
) -> BatchConfig:
    """Validate CLI values and return a resolved batch configuration."""

    if batch_size < 1:
        raise ValueError("batch size must be at least 1")
    if stream and len(input_paths) != 1:
        raise ValueError("--stream accepts exactly one input path; use '-' for stdin or one WAV file")
    if benchmark and STDIN_MARKER in input_paths:
        raise ValueError("--benchmark requires file paths so audio duration can be measured; stdin is not supported")
    if backend is not Backend.mock and model_path is None:
        raise ValueError(MODEL_PATH_HELP)

    runtime_config = build_resolved_runtime_config(
        preset=preset,
        model_family=model_family,
        runtime=runtime,
        provider=provider,
        model_path=model_path,
    )

    return BatchConfig(
        input_paths=tuple(input_paths),
        backend=backend,
        model_family=runtime_config.model_family,
        model_path=model_path,
        preset=runtime_config.preset,
        runtime=runtime_config.runtime,
        provider=runtime_config.provider,
        runtime_config=runtime_config,
        precision=precision,
        batch_size=batch_size,
        output_format=output_format,
        out_dir=out_dir,
        benchmark=benchmark,
        stream=stream,
    )
