#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${1:-$REPO_ROOT/.tmp/build-nemotron-ggml-encoder-bench}"
VULKAN_FLAG="${NEMOTRON_GGML_BENCH_VULKAN:-0}"

cmake -S "$REPO_ROOT/cpp/nemotron_ggml_encoder_bench" \
  -B "$BUILD_DIR" \
  -DNEMOTRON_GGML_BENCH_VULKAN=$([ "$VULKAN_FLAG" = "1" ] && echo ON || echo OFF)
cmake --build "$BUILD_DIR" -j

echo "$BUILD_DIR/nemotron-ggml-encoder-bench"
