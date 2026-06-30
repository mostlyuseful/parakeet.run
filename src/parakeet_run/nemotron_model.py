from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parakeet_run.errors import ModelInputError

NEMOTRON_RUNTIME_MANIFEST = "nemotron-runtime-manifest.json"
NEMOTRON_PROMPT_DICTIONARY = "prompt_dictionary.json"
NEMOTRON_PROMPT_KERNEL = "prompt_kernel.npz"
NEMOTRON_TOKENIZER_MODEL = "tokenizer.model"
NEMOTRON_VOCAB = "vocab.txt"
NEMOTRON_ADAPTER_CONFIG = "config.json"
NEMOTRON_CONFIG = "model_config.yaml"
NEMOTRON_ENCODER_ONNX = "encoder-model.onnx"
NEMOTRON_ENCODER_STEP0_ONNX = "encoder-model-step0.onnx"
NEMOTRON_ENCODER_STEP0_DIR = "encoder-step0"
NEMOTRON_DECODER_JOINT_ONNX = "decoder_joint-model.onnx"


@dataclass(frozen=True)
class NemotronRuntimeDir:
    root: Path
    encoder_model: Path
    encoder_model_step0: Path | None
    decoder_joint_model: Path
    tokenizer_model: Path
    vocab: Path
    adapter_config: Path
    model_config: Path
    prompt_dictionary: Path
    prompt_kernel: Path | None
    manifest: Path
    cache_support: bool
    source_checkpoint: str | None
    prompt_dictionary_size: int | None


@dataclass(frozen=True)
class NemotronRuntimeManifest:
    source_checkpoint: str | None
    cache_support: bool
    exported_files: tuple[str, ...]
    prompt_dictionary_size: int | None

    @classmethod
    def from_json_path(cls, path: Path) -> "NemotronRuntimeManifest":
        payload = json.loads(path.read_text(encoding="utf-8"))
        exported_files = payload.get("exported_files")
        if not isinstance(exported_files, list) or not all(isinstance(item, str) for item in exported_files):
            raise ModelInputError(f"invalid Nemotron runtime manifest exported_files in {path}")
        return cls(
            source_checkpoint=payload.get("checkpoint") if isinstance(payload.get("checkpoint"), str) else None,
            cache_support=bool(payload.get("cache_support")),
            exported_files=tuple(exported_files),
            prompt_dictionary_size=(
                payload.get("prompt_dictionary_size")
                if isinstance(payload.get("prompt_dictionary_size"), int)
                else None
            ),
        )


def _required_runtime_paths(root: Path) -> dict[str, Path]:
    return {
        "encoder_model": root / NEMOTRON_ENCODER_ONNX,
        "decoder_joint_model": root / NEMOTRON_DECODER_JOINT_ONNX,
        "tokenizer_model": root / NEMOTRON_TOKENIZER_MODEL,
        "vocab": root / NEMOTRON_VOCAB,
        "adapter_config": root / NEMOTRON_ADAPTER_CONFIG,
        "model_config": root / NEMOTRON_CONFIG,
        "prompt_dictionary": root / NEMOTRON_PROMPT_DICTIONARY,
        "manifest": root / NEMOTRON_RUNTIME_MANIFEST,
    }


def validate_nemotron_runtime_dir(model_path: Path) -> NemotronRuntimeDir:
    root = model_path.expanduser()
    if not root.exists():
        raise ModelInputError(f"Nemotron runtime path does not exist: {root}")
    if not root.is_dir():
        raise ModelInputError(f"Nemotron runtime path must be a directory: {root}")

    paths = _required_runtime_paths(root)
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        missing_text = ", ".join(missing)
        raise ModelInputError(
            f"invalid Nemotron runtime directory: missing required files: {missing_text}. "
            f"Expected {NEMOTRON_ENCODER_ONNX}, {NEMOTRON_DECODER_JOINT_ONNX}, {NEMOTRON_TOKENIZER_MODEL}, "
            f"{NEMOTRON_VOCAB}, {NEMOTRON_ADAPTER_CONFIG}, {NEMOTRON_CONFIG}, {NEMOTRON_PROMPT_DICTIONARY}, "
            f"and {NEMOTRON_RUNTIME_MANIFEST}."
        )

    manifest = NemotronRuntimeManifest.from_json_path(paths["manifest"])
    prompt_payload = json.loads(paths["prompt_dictionary"].read_text(encoding="utf-8"))
    if not isinstance(prompt_payload, dict) or not all(
        isinstance(k, str) and isinstance(v, int) for k, v in prompt_payload.items()
    ):
        raise ModelInputError(f"invalid prompt dictionary JSON in {paths['prompt_dictionary']}")
    if "auto" not in prompt_payload:
        raise ModelInputError(f"Nemotron prompt dictionary must include 'auto': {paths['prompt_dictionary']}")

    if (
        NEMOTRON_ENCODER_ONNX not in manifest.exported_files
        or NEMOTRON_DECODER_JOINT_ONNX not in manifest.exported_files
    ):
        raise ModelInputError(f"Nemotron runtime manifest does not record both ONNX graphs: {paths['manifest']}")

    encoder_model_step0 = root / NEMOTRON_ENCODER_STEP0_DIR / NEMOTRON_ENCODER_ONNX
    if not encoder_model_step0.is_file():
        legacy_encoder_model_step0 = root / NEMOTRON_ENCODER_STEP0_ONNX
        encoder_model_step0 = (
            legacy_encoder_model_step0 if legacy_encoder_model_step0.is_file() else encoder_model_step0
        )
    return NemotronRuntimeDir(
        root=root,
        encoder_model=paths["encoder_model"],
        encoder_model_step0=encoder_model_step0 if encoder_model_step0.is_file() else None,
        decoder_joint_model=paths["decoder_joint_model"],
        tokenizer_model=paths["tokenizer_model"],
        vocab=paths["vocab"],
        adapter_config=paths["adapter_config"],
        model_config=paths["model_config"],
        prompt_dictionary=paths["prompt_dictionary"],
        prompt_kernel=(root / NEMOTRON_PROMPT_KERNEL if (root / NEMOTRON_PROMPT_KERNEL).is_file() else None),
        manifest=paths["manifest"],
        cache_support=manifest.cache_support,
        source_checkpoint=manifest.source_checkpoint,
        prompt_dictionary_size=len(prompt_payload),
    )


def inspect_nemotron_runtime_dir(model_path: Path) -> dict[str, Any]:
    runtime_dir = validate_nemotron_runtime_dir(model_path)
    return {
        "root": str(runtime_dir.root),
        "encoder_model": str(runtime_dir.encoder_model),
        "encoder_model_step0": str(runtime_dir.encoder_model_step0) if runtime_dir.encoder_model_step0 else None,
        "decoder_joint_model": str(runtime_dir.decoder_joint_model),
        "tokenizer_model": str(runtime_dir.tokenizer_model),
        "vocab": str(runtime_dir.vocab),
        "adapter_config": str(runtime_dir.adapter_config),
        "model_config": str(runtime_dir.model_config),
        "prompt_dictionary": str(runtime_dir.prompt_dictionary),
        "prompt_kernel": str(runtime_dir.prompt_kernel) if runtime_dir.prompt_kernel else None,
        "manifest": str(runtime_dir.manifest),
        "cache_support": runtime_dir.cache_support,
        "source_checkpoint": runtime_dir.source_checkpoint,
        "prompt_dictionary_size": runtime_dir.prompt_dictionary_size,
    }
