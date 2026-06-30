# Test fixtures

## `librispeech_dummy_1272-128104-0000.wav`

Small public ASR fixture used for local smoke tests.

- Source dataset: `hf-internal-testing/librispeech_asr_dummy`
- Dataset URL: <https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy>
- Original corpus: LibriSpeech ASR corpus
- Original corpus URL: <https://www.openslr.org/12>
- Original corpus license: CC BY 4.0
- LibriSpeech source material: LibriVox public-domain audiobooks, segmented/aligned for ASR benchmarking

Transcript:

```text
MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL
```

The fixture can be regenerated with:

```bash
./tools/fetch_librispeech_dummy_fixture.py --id 1272-128104-0000
```

## `librispeech_dummy_1272-128104-0004.wav`

Longer public ASR fixture used for end-to-end benchmark comparisons.

- Source dataset: `hf-internal-testing/librispeech_asr_dummy`
- Dataset URL: <https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy>
- Original corpus: LibriSpeech ASR corpus
- Approximate duration: `29.4s`

Transcript:

```text
LINNELL'S PICTURES ARE A SORT OF UP GUARDS AND AT EM PAINTINGS AND MASON'S EXQUISITE IDYLLS ARE AS NATIONAL AS A JINGO POEM MISTER BIRKET FOSTER'S LANDSCAPES SMILE AT ONE MUCH IN THE SAME WAY THAT MISTER CARKER USED TO FLASH HIS TEETH AND MISTER JOHN COLLIER GIVES HIS SITTER A CHEERFUL SLAP ON THE BACK BEFORE HE SAYS LIKE A SHAMPOOER IN A TURKISH BATH NEXT MAN
```

The longer fixture can be regenerated with:

```bash
./tools/fetch_librispeech_dummy_fixture.py --id 1272-128104-0004
```

## Golden regression usage

`librispeech_dummy_1272-128104-0000.txt` is the canonical fixture transcript for the current golden ASR regression. The test normalizes case and punctuation before computing WER/CER.

Run with a local Parakeet ONNX model path:

```bash
PARAKEET_TEST_MODEL_PATH=/path/to/parakeet-tdt-0.6b-v3-onnx \
  uv run pytest tests/test_golden_regression.py::test_librispeech_dummy_golden_regression
```

Current thresholds:

- WER <= 0.10
- CER <= 0.05

## NeMo baseline artifacts

`nemo_baselines/*.json` stores lightweight transcript baselines for committed fixtures. Each artifact includes schema version, NeMo model id, NeMo version when available, decoder/head metadata, audio id/path/SHA256, raw transcript, normalized transcript, and source metadata.

Refresh the LibriSpeech baseline with NeMo installed through `uv`:

```bash
uv run --with 'nemo_toolkit[asr]' tools/gen_nemo_baseline.py \
  tests/fixtures/librispeech_dummy_1272-128104-0000.wav
```

Compare the local fp32 CPU ONNX backend against the committed baseline with:

```bash
PARAKEET_TEST_MODEL_PATH=/path/to/parakeet-tdt-0.6b-v3-onnx \
  uv run pytest tests/test_nemo_baselines.py::test_librispeech_dummy_matches_committed_nemo_baseline_exactly
```
