"""ONNX Runtime provider selection helpers."""

from __future__ import annotations

from dataclasses import dataclass

from parakeet_run.config import ModelFamily, Provider
from parakeet_run.errors import ProviderInputError

CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"
VULKAN_EXECUTION_PROVIDER = "VulkanExecutionProvider"


@dataclass(frozen=True)
class ProviderSelection:
    """Resolved ONNX Runtime provider request."""

    requested: Provider
    providers: tuple[str, ...]
    available: tuple[str, ...]
    fallback_used: bool = False
    fallback_reason: str | None = None

    @property
    def primary(self) -> str:
        return self.providers[0]


def available_onnxruntime_providers() -> tuple[str, ...]:
    """Return providers compiled into the installed ONNX Runtime build."""

    import onnxruntime as ort

    return tuple(ort.get_available_providers())


def resolve_onnxruntime_providers(
    provider: Provider,
    *,
    available: tuple[str, ...] | None = None,
) -> ProviderSelection:
    """Resolve project provider selection to ONNX Runtime provider names.

    `auto` currently prefers Vulkan if a custom ORT build exposes it, then falls
    back to CPU. Explicit `vulkan` fails fast when the provider is unavailable.
    """

    available = available if available is not None else available_onnxruntime_providers()
    available_set = set(available)

    if provider is Provider.cpu:
        if CPU_EXECUTION_PROVIDER not in available_set:
            raise ProviderInputError(f"{CPU_EXECUTION_PROVIDER} is not available in this ONNX Runtime build")
        return ProviderSelection(requested=provider, providers=(CPU_EXECUTION_PROVIDER,), available=available)

    if provider is Provider.vulkan:
        if VULKAN_EXECUTION_PROVIDER not in available_set:
            raise ProviderInputError(
                f"{VULKAN_EXECUTION_PROVIDER} is not available in this ONNX Runtime build; "
                "install a custom Vulkan-capable ONNX Runtime wheel or use --provider cpu/auto"
            )
        return ProviderSelection(requested=provider, providers=(VULKAN_EXECUTION_PROVIDER,), available=available)

    if provider is Provider.auto:
        if VULKAN_EXECUTION_PROVIDER in available_set:
            return ProviderSelection(requested=provider, providers=(VULKAN_EXECUTION_PROVIDER,), available=available)
        if CPU_EXECUTION_PROVIDER in available_set:
            return ProviderSelection(
                requested=provider,
                providers=(CPU_EXECUTION_PROVIDER,),
                available=available,
                fallback_used=True,
                fallback_reason=f"{VULKAN_EXECUTION_PROVIDER} unavailable; using {CPU_EXECUTION_PROVIDER}",
            )
        raise ProviderInputError("no supported ONNX Runtime execution provider is available")

    raise ValueError(f"unsupported provider: {provider}")


def resolve_onnxruntime_providers_for_model_family(
    provider: Provider,
    *,
    model_family: ModelFamily,
    available: tuple[str, ...] | None = None,
) -> ProviderSelection:
    """Resolve providers with family-aware readiness/fallback semantics.

    Nemotron's hybrid path is encoder-first: explicit Vulkan may drive encoder
    sessions when available, while `auto` stays conservative and keeps the CPU
    path by default until default-policy/performance decisions are made.
    """

    selection = resolve_onnxruntime_providers(provider, available=available)
    if model_family is not ModelFamily.nemotron_streaming:
        return selection

    if provider is Provider.vulkan:
        return selection

    if selection.primary == VULKAN_EXECUTION_PROVIDER:
        return ProviderSelection(
            requested=provider,
            providers=(CPU_EXECUTION_PROVIDER,),
            available=selection.available,
            fallback_used=True,
            fallback_reason=(
                "Nemotron auto keeps the CPU path by default until the hybrid Vulkan path is promoted; "
                f"using {CPU_EXECUTION_PROVIDER}"
            ),
        )

    return selection
