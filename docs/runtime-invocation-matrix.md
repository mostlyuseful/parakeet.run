# Runtime invocation matrix

This is the short operator-facing guide for choosing a `parakeet-run` runtime.

Prefer selectors in this order:

1. `--preset`
2. `--runtime`
3. `--provider`

Use `--preset` unless you are debugging or forcing a specific backend.

## Model families

`parakeet-run` currently supports two top-level model families:

- `parakeet` — local Parakeet ONNX model directories
- `nemotron-streaming` — exported Nemotron runtime directories

Typical model paths:

- Parakeet: `./models/parakeet-tdt-0.6b-v3-onnx`
- Nemotron: an exported runtime dir such as `./models/nemotron-runtime`

## Quick chooser

### I just want the safest default

Use:

```bash
--preset auto
```

### I want a conservative live-oriented choice

Use:

```bash
--preset live-safe
```

### I want the best supported local live path

Use:

```bash
--preset live-best
```

### I want an explicit pinned backend

Use one of:

- `parakeet-ort-cpu`
- `parakeet-ort-vulkan`
- `nemotron-ort-cpu`
- `nemotron-ort-vulkan`
- `nemotron-no-ort-cpu`
- `nemotron-no-ort-vulkan`

These presets pin the backend family instead of silently switching to something else.

## Presets

### Intent presets

| Preset | Meaning |
|---|---|
| `auto` | Best supported safe choice on the current machine. |
| `live-safe` | Conservative live-oriented CPU path. |
| `live-best` | Best supported local live path, preferring higher-performance Nemotron options when available. |
| `diagnostic` | Keep advanced runtime/provider workflows visible. |

### Explicit backend presets

| Preset | Pins |
|---|---|
| `parakeet-ort-cpu` | Parakeet + ORT CPU |
| `parakeet-ort-vulkan` | Parakeet + ORT Vulkan |
| `nemotron-ort-cpu` | Nemotron + ORT CPU |
| `nemotron-ort-vulkan` | Nemotron + ORT Vulkan |
| `nemotron-no-ort-cpu` | Nemotron + no-ORT CPU |
| `nemotron-no-ort-vulkan` | Nemotron + no-ORT Vulkan+CPU |

## Runtime status summary

| Path | Status | Notes |
|---|---|---|
| Parakeet ORT CPU | supported | Default reliable Parakeet path. |
| Parakeet ORT Vulkan | experimental | Requires a custom Vulkan-capable ONNX Runtime wheel. |
| Nemotron ORT CPU | supported | Requires an exported Nemotron runtime directory. |
| Nemotron ORT Vulkan | experimental | Requires a custom Vulkan-capable ONNX Runtime wheel. |
| Nemotron no-ORT CPU | advanced | Direct C++ no-ORT path. |
| Nemotron no-ORT Vulkan+CPU | advanced | Explicit local optimization path. |
| Standalone Vulkan fast/exact | experimental | Batch-only diagnostics, not normal user flow. |

## Runtime and provider rules

| `--runtime` | Allowed `--provider` | Meaning |
|---|---|---|
| `auto` | `auto`, `cpu`, `vulkan` | Generic runtime selection. |
| `cpu` | `auto`, `cpu` | ORT CPU path. |
| `ort-vulkan` | `auto`, `vulkan` | ORT Vulkan path. |
| `nemotron-no-ort` | `auto`, `cpu` | Direct Nemotron no-ORT path. |
| `standalone-vulkan-fast` | `auto` only | Experimental standalone Vulkan batch path. |
| `standalone-vulkan-exact` | `auto` only | Experimental standalone Vulkan batch path. |

Important:

- `--provider vulkan` is for **ORT Vulkan** only.
- `--runtime nemotron-no-ort --provider vulkan` is intentionally rejected.
- Native no-ORT Vulkan is selected through the explicit no-ORT Vulkan preset or advanced local configuration, not through `--provider vulkan`.

## Recommended commands

### Parakeet batch on CPU

```bash
uv run parakeet-batch sample.wav \
  --model-path ./models/parakeet-tdt-0.6b-v3-onnx \
  --preset parakeet-ort-cpu
```

### Parakeet local server on CPU

```bash
uv run parakeet-server \
  --model-path ./models/parakeet-tdt-0.6b-v3-onnx \
  --preset parakeet-ort-cpu \
  --host 127.0.0.1 \
  --port 8765
```

### Nemotron safest default

```bash
uv run parakeet-server \
  --model-path ./models/nemotron-runtime \
  --model-family nemotron-streaming \
  --preset auto
```

### Nemotron conservative live path

```bash
uv run parakeet-server \
  --model-path ./models/nemotron-runtime \
  --model-family nemotron-streaming \
  --preset live-safe
```

### Nemotron best supported local live path

```bash
uv run parakeet-server \
  --model-path ./models/nemotron-runtime \
  --model-family nemotron-streaming \
  --preset live-best
```

### Nemotron explicit no-ORT Vulkan+CPU

```bash
uv run parakeet-server \
  --model-path ./models/nemotron-runtime \
  --preset nemotron-no-ort-vulkan
```

## When to use `--runtime` directly

Use `--runtime` directly when you need one of these:

- reproducing a benchmark on one exact backend
- debugging provider selection
- testing ORT Vulkan explicitly
- testing the no-ORT path explicitly

Examples:

### Explicit Parakeet ORT Vulkan

```bash
uv run --no-sync parakeet-batch sample.wav \
  --model-path ./models/parakeet-tdt-0.6b-v3-onnx \
  --runtime ort-vulkan
```

### Explicit Nemotron ORT CPU

```bash
uv run parakeet-batch sample.wav \
  --model-path ./models/nemotron-runtime \
  --model-family nemotron-streaming \
  --runtime cpu
```

### Explicit Nemotron no-ORT CPU

```bash
uv run parakeet-batch sample.wav \
  --model-path ./models/nemotron-runtime \
  --model-family nemotron-streaming \
  --runtime nemotron-no-ort
```

## Extras and local requirements

Some runtime families need extra dependencies or local artifacts:

- ORT Vulkan:
  - custom Vulkan-capable ONNX Runtime wheel
  - typically use `uv run --no-sync ...` after installing that wheel
- Nemotron:
  - `nemotron` extra dependencies
  - exported runtime directory
- Server and benchmark tools:
  - `server` extra
- Standalone Vulkan:
  - `vulkan` extra and local experimental artifacts

## Advanced notes

- Nemotron presets may apply internal tuning and probing.
- Explicit presets are more predictable than raw `--runtime`/`--provider` combinations.
- If you are unsure, start with `--preset auto`.
