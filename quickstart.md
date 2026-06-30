# Advanced quickstarts

This file is for advanced and experimental local setup flows.
If you want the normal public-first entrypoint, start with `README.md`.

## Vulkan streaming server quickstart

This section covers the current fastest validated Vulkan path for Parakeet.
For Nemotron standalone CPU export and usage, see the Nemotron section below.

This is the fastest validated inference path in the repo today:

- custom ONNX Runtime wheel with `VulkanExecutionProvider`
- stacked rewritten model with `--rewrite-preset safe`
- `parakeet-server --provider vulkan`
- leave legacy diagnostic env flags unset:
  - `PARAKEET_VULKAN_MATMUL_SHADER`
  - `PARAKEET_VULKAN_ADJACENT_GLUE`

## 1) Download the Parakeet ONNX model

```bash
uvx --with=huggingface_hub hf download istupakov/parakeet-tdt-0.6b-v3-onnx \
  --local-dir ./models/parakeet-tdt-0.6b-v3-onnx
```

## 2) Build and install the custom Vulkan ONNX Runtime wheel

From the repo root:

```bash
ORT_REF=v1.26.0 ./tools/build_ort_vulkan_wheel.sh
uv pip install --force-reinstall external/onnxruntime/build/Linux/Release/dist/onnxruntime-*.whl
uv run --no-sync tools/verify_ort_build.py --expect-provider VulkanExecutionProvider
```

Use `uv run --no-sync` for Vulkan verification and server runs so `uv` does not replace the custom wheel with the locked stock wheel.

## 3) Prepare the rewritten Vulkan model directory

```bash
uv run --no-sync python tools/prepare_vulkan_stacked_model_dir.py \
  ./models/parakeet-tdt-0.6b-v3-onnx \
  ./models/parakeet-vk-safe \
  --rewrite-preset safe
```

Use the rewritten output dir for Vulkan inference. Do not point the server at the raw model dir if you want the best current Vulkan path.

## 4) Start the server

```bash
uv run --no-sync parakeet-server \
  --model-path ./models/parakeet-vk-safe \
  --provider vulkan \
  --host 127.0.0.1 \
  --port 8765
```

Why `--provider vulkan` instead of `auto`:

- `vulkan` fails fast if the custom wheel is missing or broken
- `auto` may silently fall back to CPU

## 5) Call the streaming endpoint

```bash
curl -N --data-binary @tests/fixtures/librispeech_dummy_1272-128104-0000.wav \
  -H 'Content-Type: audio/wav' \
  -H 'Accept: text/event-stream' \
  http://127.0.0.1:8765/v1/audio/transcriptions/stream
```

## 6) Batch endpoint example

```bash
curl -F file=@tests/fixtures/librispeech_dummy_1272-128104-0000.wav \
  http://127.0.0.1:8765/v1/audio/transcriptions
```

## Current streaming behavior

The current server endpoint uses overlapping-window incremental decoding rather than a fully stateful decoder session.

Today it:

- buffers the uploaded WAV to a temp file
- emits progressive SSE updates while enough audio has accumulated for the next window
- finishes with `transcript.completed`

Default overlapping-window server contract:

- `left_context_secs=0.0`
- `chunk_secs=4.5`
- `right_context_secs=0.25`

So this quickstart gives you the current Vulkan-backed streaming path under the shipped SSE contract.

## Troubleshooting

### `VulkanExecutionProvider` is unavailable

Reinstall the custom wheel and verify it:

```bash
uv pip install --force-reinstall external/onnxruntime/build/Linux/Release/dist/onnxruntime-*.whl
uv run --no-sync tools/verify_ort_build.py --expect-provider VulkanExecutionProvider
```

### Server seems slower than expected

Check that:

- you used the rewritten `safe` model dir
- you started the server with `--provider vulkan`
- you ran with `uv run --no-sync`
- these diagnostic env vars are unset:
  - `PARAKEET_VULKAN_MATMUL_SHADER`
  - `PARAKEET_VULKAN_ADJACENT_GLUE`

## Nemotron standalone CPU quickstart

This path exports Nemotron with NeMo once, then runs batch and server transcription without NeMo at request time.

`parakeet-server` is the unified local ASR server for both Parakeet and Nemotron. The name is historical; use `--model-family nemotron-streaming` to start it with Nemotron. A separate `nemotron-server` binary is not needed for the current server architecture.

## 1) Export the Nemotron runtime dir

```bash
uv run --with 'git+https://github.com/NVIDIA/NeMo.git@main#egg=nemo_toolkit[asr]' \
  python tools/export_nemo_to_onnx.py \
  /path/to/nemotron-3.5-asr-streaming-0.6b.nemo \
  ./models/nemotron-runtime \
  --cache-support
```

Important: the exported runtime needs the dedicated first-chunk encoder under `encoder-step0/` for exact standalone live parity. It should also include `prompt_kernel.npz`, which lets request-time runtime loading avoid reopening the multi-GB `.nemo` checkpoint for prompt-conditioning weights.

## 2) Batch transcribe without NeMo

```bash
uv run parakeet-batch tests/fixtures/librispeech_dummy_1272-128104-0000.wav \
  --model-path ./models/nemotron-runtime \
  --model-family nemotron-streaming \
  --runtime cpu
```

## 3) Start the recommended exact CPU server without NeMo

```bash
PARAKEET_NEMOTRON_TORCH_NUM_THREADS=1 \
PARAKEET_NEMOTRON_TORCH_NUM_INTEROP_THREADS=1 \
uv run parakeet-server \
  --model-path ./models/nemotron-runtime \
  --model-family nemotron-streaming \
  --runtime cpu \
  --host 127.0.0.1 \
  --port 8765 \
  --warmup
```

Use your exported runtime directory in place of `./models/nemotron-runtime`. The env vars are optional but recommended locally for exact Nemotron CPU dictation because they limit PyTorch preprocessing/prompt-conditioning threads while leaving ONNX Runtime CPU threading at its default. `--warmup` loads the model during server startup instead of making the first transcription request pay the cold-load cost.

Current local dictation UX recommendation for Nemotron on this machine: **usable with the opt-in env**. The exact torch-cap path preserved final text and reduced late real-time chunks in direct in-process WAV simulation. The encoder-only QInt8 candidate is a lower-lag non-exact option, but it is not the default recommendation.

To reproduce the direct file-backed dictation UX calibration:

```bash
PARAKEET_NEMOTRON_TORCH_NUM_THREADS=1 \
PARAKEET_NEMOTRON_TORCH_NUM_INTEROP_THREADS=1 \
uv run --no-sync python tools/calibrate_nemotron_dictation_ux.py \
  --model-path ./models/nemotron-runtime \
  --mode exact-cpu-torchcap \
  tests/fixtures/librispeech_dummy_1272-128104-0000.wav \
  tests/fixtures/librispeech_dummy_1272-128104-0004.wav
```

## 4) Transcribe with curl

```bash
curl -X POST \
  -F 'file=@tests/fixtures/librispeech_dummy_1272-128104-0000.wav;type=audio/wav' \
  http://127.0.0.1:8765/v1/audio/transcriptions
```

## 5) Compare curl vs batch output

```bash
uv run parakeet-batch tests/fixtures/librispeech_dummy_1272-128104-0000.wav \
  --model-path ./models/nemotron-runtime \
  --model-family nemotron-streaming \
  --runtime cpu
```

The non-streaming batch server path and `parakeet-batch` now match on the canonical fixtures.
