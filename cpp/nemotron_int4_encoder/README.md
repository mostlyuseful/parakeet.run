# Nemotron int4 encoder primitive extension

Optional C++20/pybind11 prototype for the no-ORT Nemotron int4 encoder roadmap.

This directory is intentionally not wired into the normal Python package build yet. Build it explicitly when working on the C++ encoder path:

```bash
cmake -S cpp/nemotron_int4_encoder -B .tmp/nemotron-int4-extension-build \
  -DPython_EXECUTABLE="$(uv run --with pybind11 --no-sync python -c 'import sys; print(sys.executable)')"
cmake --build .tmp/nemotron-int4-extension-build
```

The extension reads the custom artifact produced by `tools/export_nemotron_int4_cpp_artifact.py`. It does not parse ONNX and does not link to ONNX Runtime.

## Dependencies

- pybind11 (Python)
- OpenBLAS (via `pkg-config openblas`, with generic CBLAS fallback) — used for dequantized float32 matrix multiplication in the int4 linear hot path

## Current scope

- **`Int4Linear`**: weight-only int4 linear primitive with on-the-fly dequantization + CBLAS `sgemm`
- **`FeedForwardResidualSlice`**: LayerNorm -> int4 linear1 -> SiLU -> int4 linear2 -> scaled residual add
- **`Int4EncoderPlan`**: preloads all 217 MatMulNBits weights (packed int4, ~392MB RSS) and 2353 Constant tensors; `encode_chunk()` runs the full 6090-node graph-plan interpreter with zero disk I/O
- **`DirectLayer0Experiment`**: model-specific steady layer implementation that bypasses the graph interpreter for FFN1 + relative self-attention + conv module + FFN2 + final norm; supports `all_packed`, `all_predequant`, `ffn_predequant`, `ffn_qout_predequant`, `ffn_qkvout_predequant`, and experimental `ffn1_s4_ffn2_fp32` linear weight modes
- **`DirectPreencoderExperiment`**: fixed-schedule steady preencoder for `audio_signal=(1,128,41)` -> `(1,4,1024)`, using direct conv kernels/OpenBLAS and real artifact weights
- **`DirectEncoderWeights`**: shared immutable direct-model weight owner; construct once per model/weight mode and reuse across per-stream stack/session objects
- **`DirectSteadyStackExperiment`**: fixed-schedule multi-layer steady stack benchmark with configurable layer count and linear weight mode; can either own its weights or reference a shared `DirectEncoderWeights`
- **`DirectSteadyChunkExperiment`**: full fixed-schedule steady encoder chunk proof combining direct preencoder, selected direct stack mode, output transposition, encoded length, and cache updates
- **`DirectStep0ChunkExperiment`**: fixed-schedule first-chunk bootstrap path for `audio_signal=(1,128,33)` with explicit zero-cache/depthwise-conv left-padding semantics
- **Graph-plan interpreter**: 37 op classes covering the full steady/step0 encoder graphs (6090/6090 supported, 0 unsupported)
- **Full steady `encode_chunk`** completes in ~79s producing all 5 outputs (T=41, cache=56); rank-4 Softmax is now last-axis-aware

## Current experiment results

- Direct layer-0 parity vs corrected interpreter: max_abs <= 2.5e-4 across output/cache taps
- Direct layer-0 latency with OpenBLAS and C++-internal timing (steady T=4): ~104-111 ms with packed int4, ~22.7 ms with pre-dequantized weights at 4-8 threads
- Direct preencoder parity vs corrected interpreter `/Slice_output_0`: max_abs ~6.1e-4; OpenBLAS 4-thread Release timing ~8.2 ms mean with ~4.4 MiB scratch
- Direct steady chunk parity on deterministic zero input/caches with `ffn_predequant`: outputs max_abs ~8.9e-8, channel cache max_abs ~8.3e-7, time cache max_abs ~6.5e-5; OpenBLAS 4-thread Release steady chunk smoke timing ~1.04s with RSS ~2.35GB
- Direct step0 chunk parity on deterministic zero first-chunk input/caches with `ffn_predequant`: outputs max_abs ~3.0e-7, channel cache max_abs ~4.5e-7, time cache max_abs ~5.7e-5; OpenBLAS 4-thread Release fresh-process timing ~1.40s with RSS ~2.34GB
- Direct stack weight-mode measurements at OpenBLAS 4 threads project the best hybrid/all-predequant modes to roughly 0.8-1.0s for 24 steady layers before preencoder/step0/decoder overhead, with full-24 RSS still requiring shared-weight/full-stack validation
- Experimental mixed native mode `ffn1_s4_ffn2_fp32` uses AVX2 block-scaled s4/u8 for feed-forward `linear1` and fp32/OpenBLAS for feed-forward `linear2`; Release 24-layer steady stack smoke: RSS after weights ~1764MB, after bench ~1808MB, one-iteration wall ~686.5ms, with layer-0 final-output drift vs exact `ffn_predequant` max_abs ~2.53 / mean_abs ~0.0247
- ISPC projection spike (AVX2 + OpenMP) did not beat OpenBLAS for representative projection shapes; do not pursue the current ISPC projection kernel

## Known limitations

- The graph interpreter remains much too slow for product RTF; use the direct fixed-schedule path for future performance work
- **step0**: dynamic Pad computation for depthwise conv doesn't add left-padding when cache=0
- **No ORT link**: the extension intentionally does not link to ONNX Runtime
