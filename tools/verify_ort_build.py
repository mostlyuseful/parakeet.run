#!/usr/bin/env python
"""Verify the installed ONNX Runtime wheel is usable by parakeet-run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def ort_sample_model() -> Path:
    import onnxruntime.datasets as datasets

    return Path(datasets.__file__).parent / "sigmoid.onnx"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expect-provider",
        action="append",
        default=[],
        help="Provider that must be present in ort.get_available_providers(); may be repeated.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable verification details.",
    )
    args = parser.parse_args()

    import onnxruntime as ort

    providers = ort.get_available_providers()
    missing = [provider for provider in args.expect_provider if provider not in providers]
    if missing:
        raise SystemExit(f"missing expected ONNX Runtime provider(s): {', '.join(missing)}; available={providers}")

    sample = ort_sample_model()
    if not sample.exists():
        raise SystemExit(f"ONNX Runtime sample model not found: {sample}")

    session = ort.InferenceSession(str(sample), providers=["CPUExecutionProvider"])
    provider_probe_sessions: dict[str, list[str]] = {}
    for provider in args.expect_provider:
        if provider == "CPUExecutionProvider":
            continue
        # Creating a session with the provider forces EP initialization. For the
        # Vulkan skeleton this probes Vulkan instance/device/queue availability
        # while claiming no graph nodes, so CPU remains the execution fallback.
        probe_session = ort.InferenceSession(str(sample), providers=[provider, "CPUExecutionProvider"])
        probe_providers = probe_session.get_providers()
        if provider not in probe_providers:
            raise SystemExit(
                f"expected provider {provider} was available but not active in probe session; "
                f"probe providers={probe_providers}"
            )
        provider_probe_sessions[provider] = probe_providers

    details: dict[str, Any] = {
        "onnxruntime_version": ort.__version__,
        "onnxruntime_file": ort.__file__,
        "available_providers": providers,
        "cpu_session_providers": session.get_providers(),
        "provider_probe_sessions": provider_probe_sessions,
        "sample_model": str(sample),
        "inputs": [item.name for item in session.get_inputs()],
        "outputs": [item.name for item in session.get_outputs()],
    }

    if args.json:
        print(json.dumps(details, indent=2))
        return

    print(f"onnxruntime version: {details['onnxruntime_version']}")
    print(f"onnxruntime file: {details['onnxruntime_file']}")
    print(f"available providers: {', '.join(providers)}")
    print(f"CPU smoke session providers: {', '.join(session.get_providers())}")
    for provider, probe_providers in provider_probe_sessions.items():
        print(f"{provider} probe session providers: {', '.join(probe_providers)}")
    print(f"sample model: {sample}")


if __name__ == "__main__":
    main()
