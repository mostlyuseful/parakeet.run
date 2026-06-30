from __future__ import annotations

import json
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class NemoCheckpointSummary:
    checkpoint_path: str
    size_bytes: int
    member_names: tuple[str, ...]
    target: str | None
    nemo_version: str | None
    tokenizer_dir: str | None
    tokenizer_model_path: str | None
    tokenizer_vocab_path: str | None
    sample_rate: int | None
    preprocessor_features: int | None
    encoder_target: str | None
    encoder_layers: int | None
    encoder_d_model: int | None
    encoder_heads: int | None
    encoder_subsampling_factor: int | None
    encoder_att_context_style: str | None
    encoder_att_context_size: tuple[tuple[int, int], ...]
    decoder_target: str | None
    decoder_vocab_size: int | None
    joint_target: str | None
    joint_num_classes: int | None
    num_prompts: int | None
    prompt_dictionary_size: int | None
    prompt_has_auto: bool
    decoding_strategy: str | None
    greedy_max_symbols: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tuple_pairs(value: Any) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, list):
        return ()
    out: list[tuple[int, int]] = []
    for item in value:
        if isinstance(item, list) and len(item) == 2 and isinstance(item[0], int) and isinstance(item[1], int):
            out.append((item[0], item[1]))
    return tuple(out)


def load_nemo_checkpoint_config(checkpoint_path: Path) -> tuple[tuple[str, ...], dict[str, Any]]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"NeMo checkpoint not found: {checkpoint_path}")

    with tarfile.open(checkpoint_path, "r:*") as archive:
        member_names = tuple(member.name for member in archive.getmembers())
        try:
            config_bytes = archive.extractfile("model_config.yaml")
        except KeyError as exc:
            raise ValueError(f"missing model_config.yaml in NeMo checkpoint: {checkpoint_path}") from exc
        if config_bytes is None:
            raise ValueError(f"unable to read model_config.yaml from NeMo checkpoint: {checkpoint_path}")
        from parakeet_run.optional_deps import require_yaml

        yaml = require_yaml(purpose="NeMo checkpoint inspection")
        config = yaml.safe_load(config_bytes.read())

    if not isinstance(config, dict):
        raise ValueError(f"unexpected YAML shape in NeMo checkpoint: {checkpoint_path}")
    return member_names, config


def inspect_nemo_checkpoint(checkpoint_path: Path) -> NemoCheckpointSummary:
    member_names, config = load_nemo_checkpoint_config(checkpoint_path)

    tokenizer = config.get("tokenizer") if isinstance(config.get("tokenizer"), dict) else {}
    preprocessor = config.get("preprocessor") if isinstance(config.get("preprocessor"), dict) else {}
    encoder = config.get("encoder") if isinstance(config.get("encoder"), dict) else {}
    decoder = config.get("decoder") if isinstance(config.get("decoder"), dict) else {}
    joint = config.get("joint") if isinstance(config.get("joint"), dict) else {}
    decoding = config.get("decoding") if isinstance(config.get("decoding"), dict) else {}
    greedy = decoding.get("greedy") if isinstance(decoding.get("greedy"), dict) else {}
    model_defaults = config.get("model_defaults") if isinstance(config.get("model_defaults"), dict) else {}
    train_ds = config.get("train_ds") if isinstance(config.get("train_ds"), dict) else {}
    validation_ds = config.get("validation_ds") if isinstance(config.get("validation_ds"), dict) else {}
    prompt_dictionary = {}
    for candidate in (
        config.get("prompt_dictionary"),
        model_defaults.get("prompt_dictionary"),
        train_ds.get("prompt_dictionary"),
        validation_ds.get("prompt_dictionary"),
    ):
        if isinstance(candidate, dict) and candidate:
            prompt_dictionary = candidate
            break

    return NemoCheckpointSummary(
        checkpoint_path=str(checkpoint_path),
        size_bytes=checkpoint_path.stat().st_size,
        member_names=member_names,
        target=config.get("target"),
        nemo_version=config.get("nemo_version"),
        tokenizer_dir=tokenizer.get("dir"),
        tokenizer_model_path=tokenizer.get("model_path"),
        tokenizer_vocab_path=tokenizer.get("vocab_path"),
        sample_rate=config.get("sample_rate") if isinstance(config.get("sample_rate"), int) else None,
        preprocessor_features=preprocessor.get("features") if isinstance(preprocessor.get("features"), int) else None,
        encoder_target=encoder.get("_target_"),
        encoder_layers=encoder.get("n_layers") if isinstance(encoder.get("n_layers"), int) else None,
        encoder_d_model=encoder.get("d_model") if isinstance(encoder.get("d_model"), int) else None,
        encoder_heads=encoder.get("n_heads") if isinstance(encoder.get("n_heads"), int) else None,
        encoder_subsampling_factor=(
            encoder.get("subsampling_factor") if isinstance(encoder.get("subsampling_factor"), int) else None
        ),
        encoder_att_context_style=encoder.get("att_context_style"),
        encoder_att_context_size=_tuple_pairs(encoder.get("att_context_size")),
        decoder_target=decoder.get("_target_"),
        decoder_vocab_size=decoder.get("vocab_size") if isinstance(decoder.get("vocab_size"), int) else None,
        joint_target=joint.get("_target_"),
        joint_num_classes=joint.get("num_classes") if isinstance(joint.get("num_classes"), int) else None,
        num_prompts=config.get("num_prompts") if isinstance(config.get("num_prompts"), int) else None,
        prompt_dictionary_size=len(prompt_dictionary),
        prompt_has_auto="auto" in prompt_dictionary,
        decoding_strategy=decoding.get("strategy"),
        greedy_max_symbols=greedy.get("max_symbols") if isinstance(greedy.get("max_symbols"), int) else None,
    )


def extract_nemo_runtime_assets(*, checkpoint_path: Path, output_dir: Path) -> dict[str, Any]:
    summary = inspect_nemo_checkpoint(checkpoint_path)
    _, config = load_nemo_checkpoint_config(checkpoint_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_member = summary.tokenizer_model_path.removeprefix("nemo:") if summary.tokenizer_model_path else None
    vocab_member = summary.tokenizer_vocab_path.removeprefix("nemo:") if summary.tokenizer_vocab_path else None
    if tokenizer_member is None or vocab_member is None:
        raise ValueError(f"checkpoint missing tokenizer artifact paths: {checkpoint_path}")

    model_defaults = config.get("model_defaults") if isinstance(config.get("model_defaults"), dict) else {}
    train_ds = config.get("train_ds") if isinstance(config.get("train_ds"), dict) else {}
    validation_ds = config.get("validation_ds") if isinstance(config.get("validation_ds"), dict) else {}
    prompt_dictionary = {}
    for candidate in (
        config.get("prompt_dictionary"),
        model_defaults.get("prompt_dictionary"),
        train_ds.get("prompt_dictionary"),
        validation_ds.get("prompt_dictionary"),
    ):
        if isinstance(candidate, dict) and candidate:
            prompt_dictionary = candidate
            break
    if not prompt_dictionary:
        raise ValueError(f"checkpoint missing prompt dictionary: {checkpoint_path}")

    with tarfile.open(checkpoint_path, "r:*") as archive:
        for member_name, target_name in (
            (tokenizer_member, "tokenizer.model"),
            (vocab_member, "vocab.raw.txt"),
            ("model_config.yaml", "model_config.yaml"),
        ):
            extracted = archive.extractfile(member_name)
            if extracted is None:
                raise ValueError(f"unable to extract {member_name} from {checkpoint_path}")
            payload = extracted.read()
            (output_dir / target_name).write_bytes(payload)

    vocabulary = None
    joint = config.get("joint") if isinstance(config.get("joint"), dict) else {}
    labels = config.get("labels")
    if isinstance(joint.get("vocabulary"), list):
        vocabulary = joint.get("vocabulary")
    elif isinstance(labels, list):
        vocabulary = labels
    if not isinstance(vocabulary, list) or not all(isinstance(token, str) for token in vocabulary):
        raise ValueError(f"checkpoint missing exportable vocabulary list: {checkpoint_path}")

    blank_id = len(vocabulary)
    vocab_lines = [f"{token} {idx}" for idx, token in enumerate(vocabulary)]
    vocab_lines.append(f"<blk> {blank_id}")
    vocab_path = output_dir / "vocab.txt"
    vocab_path.write_text("\n".join(vocab_lines) + "\n", encoding="utf-8")

    adapter_config = {
        "model_type": "nemo-conformer-rnnt",
        "features_size": config.get("preprocessor", {}).get("features", 128),
        "subsampling_factor": config.get("encoder", {}).get("subsampling_factor", 8),
        "max_tokens_per_step": config.get("decoding", {}).get("greedy", {}).get("max_symbols", 10),
    }
    adapter_config_path = output_dir / "config.json"
    adapter_config_path.write_text(json.dumps(adapter_config, indent=2, sort_keys=True), encoding="utf-8")

    prompt_path = output_dir / "prompt_dictionary.json"
    prompt_path.write_text(json.dumps(prompt_dictionary, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "tokenizer_model": str(output_dir / "tokenizer.model"),
        "vocab": str(vocab_path),
        "raw_vocab": str(output_dir / "vocab.raw.txt"),
        "adapter_config": str(adapter_config_path),
        "model_config": str(output_dir / "model_config.yaml"),
        "prompt_dictionary": str(prompt_path),
        "prompt_dictionary_size": len(prompt_dictionary),
        "blank_id": blank_id,
    }
