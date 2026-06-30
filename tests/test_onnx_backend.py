from __future__ import annotations

import sys
import types
from pathlib import Path

from parakeet_run.config import ModelFamily, Precision, Provider, Runtime
from parakeet_run.onnx_backend import load_onnx_model_runtime, load_parakeet_onnx_asr_model
from parakeet_run.providers import CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER


def test_load_onnx_runtime_uses_family_aware_provider_resolution_for_nemotron(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_resolve(provider: Provider, *, model_family: ModelFamily):
        captured["provider"] = provider
        captured["model_family"] = model_family
        return types.SimpleNamespace(
            providers=(CPU_EXECUTION_PROVIDER,),
            available=(CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER),
            fallback_used=True,
            fallback_reason=(
                "Nemotron auto keeps the CPU path by default until the hybrid Vulkan path is promoted; "
                "using CPUExecutionProvider"
            ),
        )

    def fake_load_nemotron(
        *,
        model_path: Path,
        encoder_providers: list[str],
        decoder_providers: list[str] | None = None,
        runtime_config=None,
    ):
        captured["model_path"] = model_path
        captured["encoder_providers"] = tuple(encoder_providers)
        captured["decoder_providers"] = tuple(decoder_providers or ())
        captured["runtime_config"] = runtime_config
        return object()

    monkeypatch.setattr("parakeet_run.onnx_backend.resolve_onnxruntime_providers_for_model_family", fake_resolve)
    monkeypatch.setattr("parakeet_run.nemotron_onnx_backend.load_nemotron_onnx_asr_model", fake_load_nemotron)

    load_result = load_onnx_model_runtime(
        model_path=Path("nemotron-model"),
        precision=Precision.fp32,
        provider=Provider.auto,
        model_family=ModelFamily.nemotron_streaming,
    )

    assert captured == {
        "provider": Provider.auto,
        "model_family": ModelFamily.nemotron_streaming,
        "model_path": Path("nemotron-model"),
        "encoder_providers": (CPU_EXECUTION_PROVIDER,),
        "decoder_providers": (CPU_EXECUTION_PROVIDER,),
        "runtime_config": None,
    }
    assert load_result.runtime.provider == CPU_EXECUTION_PROVIDER
    assert load_result.runtime.fallback_used is True
    assert load_result.runtime.fallback_reason == (
        "Nemotron auto keeps the CPU path by default until the hybrid Vulkan path is promoted; "
        "using CPUExecutionProvider"
    )


def test_load_onnx_runtime_uses_vulkan_encoder_and_cpu_decoder_for_nemotron(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_resolve(provider: Provider, *, model_family: ModelFamily):
        captured["provider"] = provider
        captured["model_family"] = model_family
        return types.SimpleNamespace(
            providers=(VULKAN_EXECUTION_PROVIDER,),
            available=(CPU_EXECUTION_PROVIDER, VULKAN_EXECUTION_PROVIDER),
            fallback_used=False,
            fallback_reason=None,
        )

    def fake_load_nemotron(
        *,
        model_path: Path,
        encoder_providers: list[str],
        decoder_providers: list[str] | None = None,
        runtime_config=None,
    ):
        captured["model_path"] = model_path
        captured["encoder_providers"] = tuple(encoder_providers)
        captured["decoder_providers"] = tuple(decoder_providers or ())
        captured["runtime_config"] = runtime_config
        return object()

    monkeypatch.setattr("parakeet_run.onnx_backend.resolve_onnxruntime_providers_for_model_family", fake_resolve)
    monkeypatch.setattr("parakeet_run.nemotron_onnx_backend.load_nemotron_onnx_asr_model", fake_load_nemotron)

    load_result = load_onnx_model_runtime(
        model_path=Path("nemotron-model"),
        precision=Precision.fp32,
        provider=Provider.vulkan,
        model_family=ModelFamily.nemotron_streaming,
    )

    assert captured == {
        "provider": Provider.vulkan,
        "model_family": ModelFamily.nemotron_streaming,
        "model_path": Path("nemotron-model"),
        "encoder_providers": (VULKAN_EXECUTION_PROVIDER,),
        "decoder_providers": (CPU_EXECUTION_PROVIDER,),
        "runtime_config": None,
    }
    assert load_result.runtime.provider == VULKAN_EXECUTION_PROVIDER
    assert load_result.runtime.fallback_used is False
    assert load_result.runtime.fallback_reason is None


def test_load_onnx_runtime_uses_no_ort_loader_for_nemotron_runtime(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_resolve(provider: Provider, *, model_family: ModelFamily):
        captured["provider"] = provider
        captured["model_family"] = model_family
        return types.SimpleNamespace(
            providers=("CPUExecutionProvider",),
            available=("CPUExecutionProvider",),
            fallback_used=False,
            fallback_reason=None,
        )

    def fake_load_nemotron_no_ort(*, model_path: Path, runtime_config=None):
        captured["model_path"] = model_path
        captured["runtime_config"] = runtime_config
        return object()

    monkeypatch.setattr("parakeet_run.onnx_backend.resolve_onnxruntime_providers_for_model_family", fake_resolve)
    monkeypatch.setattr(
        "parakeet_run.nemotron_no_ort_backend.load_nemotron_no_ort_asr_model", fake_load_nemotron_no_ort
    )

    load_result = load_onnx_model_runtime(
        model_path=Path("nemotron-model"),
        precision=Precision.fp32,
        provider=Provider.cpu,
        runtime=Runtime.nemotron_no_ort,
        model_family=ModelFamily.nemotron_streaming,
    )

    assert captured == {
        "provider": Provider.cpu,
        "model_family": ModelFamily.nemotron_streaming,
        "model_path": Path("nemotron-model"),
        "runtime_config": None,
    }
    assert load_result.runtime.provider == "nemotron-no-ort"
    assert load_result.runtime.available_providers == ("nemotron-no-ort",)
    assert load_result.runtime.fallback_used is False
    assert load_result.runtime.fallback_reason is None


def test_load_parakeet_model_forces_cpu_preprocessing(monkeypatch) -> None:
    captured = {}

    def fake_load_model(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setitem(sys.modules, "onnx_asr", types.SimpleNamespace(load_model=fake_load_model))

    load_parakeet_onnx_asr_model(
        model_path=Path("model"),
        precision=Precision.fp32,
        providers=[VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER],
    )

    assert captured["kwargs"]["providers"] == [VULKAN_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER]
    assert captured["kwargs"]["preprocessor_config"] == {
        "providers": [CPU_EXECUTION_PROVIDER],
        "provider_options": None,
        "sess_options": None,
        "max_concurrent_workers": 1,
        "use_numpy_preprocessors": True,
    }
    assert captured["kwargs"]["resampler_config"] == {
        "providers": [CPU_EXECUTION_PROVIDER],
        "provider_options": None,
        "sess_options": None,
    }
