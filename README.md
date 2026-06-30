# parakeet-run

Local-first speech transcription tools for Parakeet and Nemotron models.

`parakeet-run` provides:

- a batch CLI: `parakeet-batch`
- a local HTTP server: `parakeet-server`
- live WebSocket benchmark tools:
  - `parakeet-live-benchmark`
  - `parakeet-live-compare-presets`
- preset-based runtime selection for CPU, ORT Vulkan, and Nemotron no-ORT paths

## Status

Current repo-verified status:

| Path | Status | Notes |
| --- | --- | --- |
| Parakeet ORT CPU | Supported default | Normal public starting point |
| Nemotron ORT CPU | Supported | Requires an exported Nemotron runtime directory |
| Nemotron no-ORT CPU | Advanced | Local artifact-dependent path |
| Nemotron no-ORT Vulkan+CPU | Advanced | Local artifact-dependent path |
| ORT Vulkan | Experimental | Requires a custom Vulkan-capable ONNX Runtime wheel |
| Standalone Vulkan runtimes | Experimental | Batch-only diagnostics |

If you want the operator/runtime map, see the repository file `docs/runtime-invocation-matrix.md`.
If you want advanced Vulkan/Nemotron setup flows, see the repository file `quickstart.md`.

## Install

This repository uses `uv`.

Base install:

```bash
uv sync
```

Optional extras:

```bash
uv sync --extra server
uv sync --extra nemotron
uv sync --extra vulkan
uv sync --extra all
```

Extras currently mean:

- `server`: FastAPI, Uvicorn, WebSocket benchmarking deps
- `nemotron`: Torch, PyYAML, OmegaConf
- `vulkan`: Python Vulkan bindings
- `all`: everything above

If you prefer pip-style editable installs:

```bash
uv pip install -e '.[server]'
uv pip install -e '.[nemotron]'
uv pip install -e '.[all]'
```

## Get a model

### Parakeet ONNX

Download the public ONNX model with the Hugging Face CLI:

```bash
uvx --with=huggingface_hub hf download istupakov/parakeet-tdt-0.6b-v3-onnx \
  --local-dir ./models/parakeet-tdt-0.6b-v3-onnx
```

### Nemotron runtime directory

Nemotron is not downloaded in the same shape as Parakeet. The supported local flow is:

1. obtain the `.nemo` checkpoint separately
2. export a runtime directory once
3. point `parakeet-run` at that exported directory

That export flow is advanced and currently documented in the repository file `quickstart.md`.

## Quick start: batch transcription

Parakeet CPU batch transcription:

```bash
uv run parakeet-batch sample.wav \
  --model-path ./models/parakeet-tdt-0.6b-v3-onnx \
  --preset parakeet-ort-cpu
```

JSON output:

```bash
uv run parakeet-batch sample.wav \
  --model-path ./models/parakeet-tdt-0.6b-v3-onnx \
  --preset parakeet-ort-cpu \
  --output-format json
```

You can inspect the full CLI surface with:

```bash
uv run parakeet-batch --help
```

## Quick start: local server

Start a local Parakeet CPU server:

```bash
uv run --extra server parakeet-server \
  --model-path ./models/parakeet-tdt-0.6b-v3-onnx \
  --preset parakeet-ort-cpu \
  --host 127.0.0.1 \
  --port 8765
```

Transcribe one file over HTTP:

```bash
curl -X POST \
  -F 'file=@sample.wav' \
  http://127.0.0.1:8765/v1/audio/transcriptions
```

The server CLI surface is available via:

```bash
uv run parakeet-server --help
```

## Server API

### `POST /v1/audio/transcriptions`

Single-file upload transcription.

Example:

```bash
curl -X POST \
  -F 'file=@sample.wav' \
  http://127.0.0.1:8765/v1/audio/transcriptions
```

Response shape:

```json
{"text": "..."}
```

Notes:

- accepts multipart upload via the `file` form field
- returns `400` for invalid audio or runtime/input errors
- returns `429` if the server batch queue is full
- for Nemotron model-family uploads, the server may normalize audio to 16 kHz mono WAV before transcription

### `POST /v1/audio/transcriptions/stream`

Server-sent events (SSE) streaming transcription over a streamed WAV request body.

Example:

```bash
curl \
  -H 'accept: text/event-stream' \
  -H 'content-type: audio/wav' \
  --data-binary @sample.wav \
  http://127.0.0.1:8765/v1/audio/transcriptions/stream
```

Event types:

- `transcript.delta`
- `transcript.completed`
- `transcript.error`

Payload shape:

```json
{"text": "...", "final": false, "partial": true}
```

Notes:

- when overlapping-window streaming is disabled, the server falls back to a coarse EOF-style streaming response
- overlapping-window mode may emit provisional `transcript.delta` events before the final completion event
- `transcript.completed` is the authoritative final result

### `GET ws://.../ws/live-transcriptions`

Live WebSocket transcription for paced file streaming or microphone-style clients.

Protocol summary:

- open a WebSocket connection to `/ws/live-transcriptions`
- send binary WAV chunks as WebSocket binary frames
- send a final text frame containing `end` to finalize the stream
- read JSON events back from the server

Event types:

- `transcript.delta`
- `transcript.completed`
- `transcript.error`

Common query parameters:

- `mode=mic` — use microphone-oriented live settings
- `vad=backend` — with `mode=mic`, enables backend-VAD microphone handling when the server was started with backend VAD enabled

Notes:

- live WebSocket streaming is available when overlapping-window streaming is enabled, or for Nemotron live mode
- unsupported control messages return `transcript.error`
- sending `end` without any audio returns `transcript.error`

## Presets first

Recommended selector order:

1. `--preset`
2. `--runtime`
3. `--provider`

Common presets:

- `auto`: safest normal starting point
- `live-safe`: conservative live-oriented choice
- `live-best`: prefers the best supported local live path
- `parakeet-ort-cpu`: explicit Parakeet CPU
- `parakeet-ort-vulkan`: explicit Parakeet ORT Vulkan
- `nemotron-ort-cpu`: explicit Nemotron ORT CPU
- `nemotron-no-ort-cpu`: explicit Nemotron no-ORT CPU
- `nemotron-no-ort-vulkan`: explicit Nemotron no-ORT Vulkan+CPU

For the full preset/runtime matrix, use the repository file `docs/runtime-invocation-matrix.md`.

## Live benchmark tools

Benchmark a running local server:

```bash
uv run --extra server parakeet-live-benchmark \
  --server http://127.0.0.1:8765 \
  --fixture tests/fixtures/librispeech_dummy_1272-128104-0000.wav
```

Compare multiple presets by starting one server instance per preset:

```bash
uv run --extra server parakeet-live-compare-presets \
  --model-path ./models/parakeet-tdt-0.6b-v3-onnx \
  --preset parakeet-ort-cpu \
  --preset live-safe \
  --fixture tests/fixtures/librispeech_dummy_1272-128104-0000.wav
```

Notes:

- `parakeet-live-benchmark` targets a server that is already running
- `parakeet-live-compare-presets` starts one temporary server per preset
- these tools are local benchmarking helpers, not hosted-service load tests
- benchmark JSON output includes raw per-run results; repeated runs also include summary tables/summary JSON

Metric definitions:

- `TTFT`: session start → first transcript event
- `final latency`: session start → final completed event
- `last chunk→final`: last audio chunk send complete → final completed event
- `end signal→final`: final `end` control message send complete → final completed event

Preset-compare behavior:

- warmup is enabled by default before the first benchmark run for each preset server
- progress messages are printed to `stderr`
- optional JSON output includes per-preset comparison data and per-fixture summaries

## Experimental and advanced paths

The following are intentionally advanced:

- custom Vulkan ONNX Runtime wheel builds
- ORT Vulkan inference
- Nemotron runtime export
- Nemotron no-ORT paths
- standalone Vulkan runtimes

Those flows depend on additional local artifacts or custom wheels and are documented in repo-local advanced docs rather than this front page.

### Advanced: build the patched ORT Vulkan wheel

If you want the experimental ORT Vulkan path, build the local patched ONNX Runtime wheel with:

```bash
./tools/build_ort_vulkan_wheel.sh
```

That script creates or reuses a local checkout under `external/onnxruntime/`, checks out the pinned ORT ref, applies `patches/onnxruntime/*.patch`, and builds a wheel.

Install the resulting wheel with:

```bash
uv pip install --force-reinstall external/onnxruntime/build/*/Release/dist/onnxruntime-*.whl
```

This is an advanced local workflow. The default supported install path still uses stock `onnxruntime`.

## Known limitations

- Nemotron requires additional dependencies and a prepared runtime directory
- ORT Vulkan is not a stock `onnxruntime` feature; it requires a custom Vulkan-capable wheel
- no-ORT Vulkan+CPU is an advanced local optimization path, not the default install experience
- some CLI help still renders as `COMMAND [ARGS]...` for callback-style apps
- this project is local-first and assumes you control the machine and model files

## Repository docs

Useful repository files:

- `quickstart.md` — advanced and experimental setup flows
- `docs/runtime-invocation-matrix.md` — runtime/preset selection reference
- `tests/fixtures/README.md` — fixture provenance/licensing notes

## License

Main project: GPL-3.0-only.

The ONNX Runtime patch queue under `patches/onnxruntime/` is licensed separately under MIT.
