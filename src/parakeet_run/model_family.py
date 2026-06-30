from __future__ import annotations

import json
from pathlib import Path

from parakeet_run.config import ModelFamily
from parakeet_run.errors import ModelInputError
from parakeet_run.nemotron_model import inspect_nemotron_runtime_dir, validate_nemotron_runtime_dir


def validate_model_family_selection(*, model_family: ModelFamily, model_path: Path) -> None:
    if model_family is ModelFamily.nemotron_streaming:
        try:
            validate_nemotron_runtime_dir(model_path)
        except ModelInputError as exc:
            raise ModelInputError(f"model path does not match selected family {model_family.value}: {exc}") from exc
        return

    manifest_path = model_path.expanduser() / "nemotron-runtime-manifest.json"
    if manifest_path.is_file():
        raise ModelInputError(
            "model path does not match selected family parakeet: found a Nemotron runtime manifest. "
            "Use --model-family nemotron-streaming for this model directory."
        )


def describe_model_family_path(*, model_family: ModelFamily, model_path: Path) -> str:
    if model_family is ModelFamily.nemotron_streaming:
        details = inspect_nemotron_runtime_dir(model_path)
        lines = [f"model_family: {model_family.value}"]
        for key in (
            "root",
            "encoder_model",
            "decoder_joint_model",
            "tokenizer_model",
            "vocab",
            "adapter_config",
            "model_config",
            "prompt_dictionary",
            "manifest",
            "cache_support",
            "prompt_dictionary_size",
            "source_checkpoint",
        ):
            lines.append(f"{key}: {json.dumps(details[key])}")
        return "\n".join(lines)

    return f"model_family: {model_family.value}"
