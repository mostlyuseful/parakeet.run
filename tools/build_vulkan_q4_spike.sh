#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD_DIR="${1:-/tmp/vulkan-q4-spike-build}"
cmake -B "$BUILD_DIR" -S cpp/nemotron_vulkan_q4_spike -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j"$(nproc)"
"$BUILD_DIR/nemotron_vulkan_q4_spike"
