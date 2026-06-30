from __future__ import annotations

import pytest

from parakeet_run.config import ModelFamily, Provider
from parakeet_run.errors import ProviderInputError
from parakeet_run.providers import (
    CPU_EXECUTION_PROVIDER,
    VULKAN_EXECUTION_PROVIDER,
    resolve_onnxruntime_providers,
    resolve_onnxruntime_providers_for_model_family,
)


def test_auto_provider_falls_back_to_cpu_when_vulkan_is_unavailable() -> None:
    selection = resolve_onnxruntime_providers(
        Provider.auto,
        available=("AzureExecutionProvider", CPU_EXECUTION_PROVIDER),
    )

    assert selection.providers == (CPU_EXECUTION_PROVIDER,)
    assert selection.fallback_used is True
    assert selection.fallback_reason == "VulkanExecutionProvider unavailable; using CPUExecutionProvider"


def test_auto_provider_prefers_vulkan_when_available() -> None:
    selection = resolve_onnxruntime_providers(
        Provider.auto,
        available=(CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER),
    )

    assert selection.providers == (VULKAN_EXECUTION_PROVIDER,)
    assert selection.fallback_used is False


def test_explicit_vulkan_resolves_when_available() -> None:
    selection = resolve_onnxruntime_providers(
        Provider.vulkan,
        available=(CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER),
    )

    assert selection.providers == (VULKAN_EXECUTION_PROVIDER,)


def test_cpu_provider_resolves_to_cpu_execution_provider() -> None:
    selection = resolve_onnxruntime_providers(Provider.cpu)

    assert selection.providers == (CPU_EXECUTION_PROVIDER,)
    assert selection.primary == CPU_EXECUTION_PROVIDER
    assert selection.fallback_used is False


def test_auto_provider_resolves_to_supported_provider() -> None:
    selection = resolve_onnxruntime_providers(Provider.auto)

    assert selection.primary in selection.available
    assert selection.primary in {CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER}


def test_nemotron_auto_falls_back_to_cpu_even_when_vulkan_is_available() -> None:
    selection = resolve_onnxruntime_providers_for_model_family(
        Provider.auto,
        model_family=ModelFamily.nemotron_streaming,
        available=(CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER),
    )

    assert selection.providers == (CPU_EXECUTION_PROVIDER,)
    assert selection.fallback_used is True
    assert selection.fallback_reason == (
        "Nemotron auto keeps the CPU path by default until the hybrid Vulkan path is promoted; "
        "using CPUExecutionProvider"
    )


def test_nemotron_explicit_vulkan_resolves_when_vulkan_is_available() -> None:
    selection = resolve_onnxruntime_providers_for_model_family(
        Provider.vulkan,
        model_family=ModelFamily.nemotron_streaming,
        available=(CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER),
    )

    assert selection.providers == (VULKAN_EXECUTION_PROVIDER,)
    assert selection.fallback_used is False


def test_explicit_vulkan_fails_fast_when_custom_provider_is_unavailable() -> None:
    if VULKAN_EXECUTION_PROVIDER in resolve_onnxruntime_providers(Provider.auto).available:
        pytest.skip("custom ONNX Runtime build exposes VulkanExecutionProvider")

    with pytest.raises(ProviderInputError, match=VULKAN_EXECUTION_PROVIDER):
        resolve_onnxruntime_providers(Provider.vulkan)
