from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from parakeet_run.errors import ModelInputError
from parakeet_run.nemo_checkpoint import extract_nemo_runtime_assets
from parakeet_run.nemotron_model import inspect_nemotron_runtime_dir, validate_nemotron_runtime_dir


def _write_sample_nemo(path: Path) -> None:
    config = """
sample_rate: 16000
num_prompts: 128
target: nemo.collections.asr.models.rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt
nemo_version: 2.8.0rc0
model_defaults:
  prompt_dictionary:
    en-US: 0
    auto: 101
tokenizer:
  dir: universal_merged_tokenizer_latest_40
  type: bpe
  model_path: nemo:tokenizer.model
  vocab_path: nemo:vocab.txt
preprocessor:
  features: 128
encoder:
  _target_: nemo.collections.asr.modules.ConformerEncoder
  n_layers: 24
  d_model: 1024
  n_heads: 8
  subsampling_factor: 8
  att_context_style: chunked_limited
  att_context_size:
    - [56, 3]
decoder:
  _target_: nemo.collections.asr.modules.RNNTDecoder
  vocab_size: 13087
joint:
  _target_: nemo.collections.asr.modules.RNNTJoint
  num_classes: 13087
  vocabulary:
    - <unk>
    - a
decoding:
  strategy: greedy_batch
  greedy:
    max_symbols: 10
""".lstrip()
    with tarfile.open(path, "w:gz") as archive:
        for name, data in {
            "model_config.yaml": config.encode("utf-8"),
            "model_weights.ckpt": b"weights",
            "tokenizer.model": b"tok",
            "vocab.txt": b"vocab",
        }.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _write_runtime_dir(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "encoder-model.onnx").write_bytes(b"encoder")
    (root / "decoder_joint-model.onnx").write_bytes(b"decoder")
    (root / "tokenizer.model").write_bytes(b"tok")
    (root / "vocab.txt").write_text("vocab", encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps({"model_type": "nemo-conformer-rnnt", "features_size": 128, "subsampling_factor": 8}),
        encoding="utf-8",
    )
    (root / "model_config.yaml").write_text("sample_rate: 16000\n", encoding="utf-8")
    (root / "prompt_dictionary.json").write_text(json.dumps({"auto": 101, "en-US": 0}), encoding="utf-8")
    (root / "nemotron-runtime-manifest.json").write_text(
        json.dumps(
            {
                "checkpoint": "/tmp/sample.nemo",
                "cache_support": True,
                "exported_files": [
                    "encoder-model.onnx",
                    "decoder_joint-model.onnx",
                    "tokenizer.model",
                    "vocab.txt",
                    "config.json",
                    "model_config.yaml",
                    "prompt_dictionary.json",
                ],
                "prompt_dictionary_size": 2,
            }
        ),
        encoding="utf-8",
    )


def test_extract_nemo_runtime_assets_copies_required_files(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sample.nemo"
    _write_sample_nemo(checkpoint)
    out_dir = tmp_path / "runtime"

    copied = extract_nemo_runtime_assets(checkpoint_path=checkpoint, output_dir=out_dir)

    assert (out_dir / "tokenizer.model").is_file()
    assert (out_dir / "vocab.txt").is_file()
    assert (out_dir / "vocab.raw.txt").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model_config.yaml").is_file()
    assert (out_dir / "prompt_dictionary.json").is_file()
    assert copied["prompt_dictionary_size"] == 2


def test_validate_nemotron_runtime_dir_accepts_complete_directory(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "runtime"
    _write_runtime_dir(runtime_dir)

    validated = validate_nemotron_runtime_dir(runtime_dir)
    inspected = inspect_nemotron_runtime_dir(runtime_dir)

    assert validated.cache_support is True
    assert validated.prompt_dictionary_size == 2
    assert inspected["cache_support"] is True
    assert inspected["prompt_dictionary_size"] == 2
    assert inspected["encoder_model_step0"] is None
    assert validated.prompt_kernel is None
    assert inspected["prompt_kernel"] is None


def test_validate_nemotron_runtime_dir_records_optional_prompt_kernel(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "runtime"
    _write_runtime_dir(runtime_dir)
    np.savez(
        runtime_dir / "prompt_kernel.npz",
        weight1=np.zeros((4, 6), dtype=np.float32),
        bias1=np.zeros((4,), dtype=np.float32),
        weight2=np.zeros((2, 4), dtype=np.float32),
        bias2=np.zeros((2,), dtype=np.float32),
    )

    validated = validate_nemotron_runtime_dir(runtime_dir)
    inspected = inspect_nemotron_runtime_dir(runtime_dir)

    assert validated.prompt_kernel == runtime_dir / "prompt_kernel.npz"
    assert inspected["prompt_kernel"] == str(runtime_dir / "prompt_kernel.npz")


def test_validate_nemotron_runtime_dir_accepts_step0_encoder_directory(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "runtime"
    _write_runtime_dir(runtime_dir)
    step0_dir = runtime_dir / "encoder-step0"
    step0_dir.mkdir()
    (step0_dir / "encoder-model.onnx").write_bytes(b"encoder-step0")

    validated = validate_nemotron_runtime_dir(runtime_dir)
    inspected = inspect_nemotron_runtime_dir(runtime_dir)

    assert validated.encoder_model_step0 == step0_dir / "encoder-model.onnx"
    assert inspected["encoder_model_step0"] == str(step0_dir / "encoder-model.onnx")


def test_validate_nemotron_runtime_dir_fails_on_missing_required_file(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "runtime"
    _write_runtime_dir(runtime_dir)
    (runtime_dir / "prompt_dictionary.json").unlink()

    with pytest.raises(ModelInputError, match="missing required files"):
        validate_nemotron_runtime_dir(runtime_dir)


def test_validate_nemotron_runtime_dir_requires_auto_prompt(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "runtime"
    _write_runtime_dir(runtime_dir)
    (runtime_dir / "prompt_dictionary.json").write_text(json.dumps({"en-US": 0}), encoding="utf-8")

    with pytest.raises(ModelInputError, match="must include 'auto'"):
        validate_nemotron_runtime_dir(runtime_dir)


def test_validate_nemotron_runtime_dir_requires_manifest_to_record_both_onnx_graphs(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "runtime"
    _write_runtime_dir(runtime_dir)
    (runtime_dir / "nemotron-runtime-manifest.json").write_text(
        json.dumps(
            {
                "checkpoint": "/tmp/sample.nemo",
                "cache_support": True,
                "exported_files": ["encoder-model.onnx"],
                "prompt_dictionary_size": 2,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ModelInputError, match="does not record both ONNX graphs"):
        validate_nemotron_runtime_dir(runtime_dir)
