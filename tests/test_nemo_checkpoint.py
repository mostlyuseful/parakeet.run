from __future__ import annotations

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

from parakeet_run.nemo_checkpoint import inspect_nemo_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
INSPECT_NEMO_CHECKPOINT_PATH = REPO_ROOT / "tools" / "inspect_nemo_checkpoint.py"


def _write_sample_nemo(path: Path) -> None:
    config = """
sample_rate: 16000
num_prompts: 128
target: nemo.collections.asr.models.rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt
nemo_version: 2.8.0rc0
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
    - [56, 0]
decoder:
  _target_: nemo.collections.asr.modules.RNNTDecoder
  vocab_size: 13087
joint:
  _target_: nemo.collections.asr.modules.RNNTJoint
  num_classes: 13087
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


def test_inspect_nemo_checkpoint_summarizes_runtime_relevant_fields(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sample.nemo"
    _write_sample_nemo(checkpoint)

    summary = inspect_nemo_checkpoint(checkpoint)

    assert summary.target == "nemo.collections.asr.models.rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt"
    assert summary.nemo_version == "2.8.0rc0"
    assert summary.member_names == ("model_config.yaml", "model_weights.ckpt", "tokenizer.model", "vocab.txt")
    assert summary.sample_rate == 16000
    assert summary.preprocessor_features == 128
    assert summary.encoder_layers == 24
    assert summary.encoder_d_model == 1024
    assert summary.encoder_heads == 8
    assert summary.encoder_subsampling_factor == 8
    assert summary.encoder_att_context_style == "chunked_limited"
    assert summary.encoder_att_context_size == ((56, 3), (56, 0))
    assert summary.decoder_target == "nemo.collections.asr.modules.RNNTDecoder"
    assert summary.decoder_vocab_size == 13087
    assert summary.joint_target == "nemo.collections.asr.modules.RNNTJoint"
    assert summary.joint_num_classes == 13087
    assert summary.num_prompts == 128
    assert summary.prompt_dictionary_size == 2
    assert summary.prompt_has_auto is True
    assert summary.decoding_strategy == "greedy_batch"
    assert summary.greedy_max_symbols == 10


def test_inspect_nemo_checkpoint_cli_prints_json(tmp_path: Path, capsys: object) -> None:
    checkpoint = tmp_path / "sample.nemo"
    _write_sample_nemo(checkpoint)

    spec = importlib.util.spec_from_file_location("inspect_nemo_checkpoint", INSPECT_NEMO_CHECKPOINT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    exit_code = module.main([str(checkpoint), "--pretty"])
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["sample_rate"] == 16000
    assert payload["prompt_has_auto"] is True
