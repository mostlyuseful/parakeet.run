#!/usr/bin/env bash
set -euo pipefail

# Build a local ONNX Runtime Python wheel suitable for Vulkan EP experiments.
# This script intentionally does not implement Vulkan kernels; it creates a
# reproducible local fork/build workspace where patch queues can be applied.

ORT_REPO_URL="${ORT_REPO_URL:-https://github.com/microsoft/onnxruntime.git}"
ORT_REF="${ORT_REF:-v1.26.0}"
ORT_SRC_DIR="${ORT_SRC_DIR:-external/onnxruntime}"
ORT_BUILD_CONFIG="${ORT_BUILD_CONFIG:-Release}"
ORT_BUILD_DIR="${ORT_BUILD_DIR:-$ORT_SRC_DIR/build/Linux}"
ORT_PARALLEL="${ORT_PARALLEL:-$(nproc)}"
ORT_PATCH_DIR="${ORT_PATCH_DIR:-patches/onnxruntime}"
ORT_BUILD_EXTRA_ARGS="${ORT_BUILD_EXTRA_ARGS:-}"
ORT_BUILD_TARGETS="${ORT_BUILD_TARGETS:-onnxruntime_pybind11_state}"
ORT_ENABLE_VULKAN="${ORT_ENABLE_VULKAN:-1}"
ORT_COMPILE_NO_WARNING_AS_ERROR="${ORT_COMPILE_NO_WARNING_AS_ERROR:-1}"
ORT_USE_CCACHE="${ORT_USE_CCACHE:-1}"
ORT_CCACHE="${ORT_CCACHE:-ccache}"
ORT_PYTHON="${ORT_PYTHON:-python}"
ORT_CMAKE_DEPS_MIRROR_DIR="${ORT_CMAKE_DEPS_MIRROR_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/onnxruntime-cmake-deps-mirror}"
ORT_SEED_CMAKE_DEPS_MIRROR="${ORT_SEED_CMAKE_DEPS_MIRROR:-1}"
ORT_PIN_CMAKE_PYTHON="${ORT_PIN_CMAKE_PYTHON:-1}"

if [[ ! -d "$ORT_SRC_DIR/.git" ]]; then
  mkdir -p "$(dirname "$ORT_SRC_DIR")"
  git clone --recursive "$ORT_REPO_URL" "$ORT_SRC_DIR"
fi

git -C "$ORT_SRC_DIR" fetch --tags origin
git -C "$ORT_SRC_DIR" checkout "$ORT_REF"
git -C "$ORT_SRC_DIR" reset --hard
# Remove untracked files created by a previous patch application while keeping
# expensive ignored build outputs intact.
git -C "$ORT_SRC_DIR" clean -fd

git -C "$ORT_SRC_DIR" submodule update --init --recursive

if [[ "$ORT_SEED_CMAKE_DEPS_MIRROR" == "1" ]]; then
  mkdir -p "$ORT_CMAKE_DEPS_MIRROR_DIR"
  "$ORT_PYTHON" tools/seed_ort_cmake_deps_mirror.py \
    --deps-file "$ORT_SRC_DIR/cmake/deps.txt" \
    --mirror-dir "$ORT_CMAKE_DEPS_MIRROR_DIR"
fi

if [[ -d "$ORT_PATCH_DIR" ]]; then
  while IFS= read -r patch_file; do
    echo "Applying $patch_file"
    git -C "$ORT_SRC_DIR" apply --check "$(realpath "$patch_file")"
    git -C "$ORT_SRC_DIR" apply "$(realpath "$patch_file")"
  done < <(find "$ORT_PATCH_DIR" -maxdepth 1 -type f -name '*.patch' | sort)
fi

build_args=(
  --build_dir "$ORT_BUILD_DIR"
  --config "$ORT_BUILD_CONFIG"
  --build_wheel
  --parallel "$ORT_PARALLEL"
  --skip_tests
  --skip_onnx_tests
  --cmake_deps_mirror_dir "$ORT_CMAKE_DEPS_MIRROR_DIR"
)

cmake_extra_defines=(FETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER)

if [[ "$ORT_PIN_CMAKE_PYTHON" == "1" ]]; then
  ort_python_path="$($ORT_PYTHON -c 'import os,sys; print(os.path.abspath(sys.executable))')"
  ort_python_root="$($ORT_PYTHON -c 'import pathlib,sys; print(pathlib.Path(sys.prefix).resolve())')"
  cmake_extra_defines+=(
    Python_EXECUTABLE="$ort_python_path"
    Python3_EXECUTABLE="$ort_python_path"
    Python_ROOT_DIR="$ort_python_root"
    Python3_ROOT_DIR="$ort_python_root"
    Python_FIND_STRATEGY=LOCATION
    Python3_FIND_STRATEGY=LOCATION
    Python_FIND_VIRTUALENV=FIRST
    Python3_FIND_VIRTUALENV=FIRST
  )
fi

if [[ "$ORT_ENABLE_VULKAN" == "1" ]]; then
  cmake_extra_defines+=(onnxruntime_USE_VULKAN=ON)
fi

if [[ "$ORT_USE_CCACHE" == "1" ]]; then
  if ! command -v "$ORT_CCACHE" >/dev/null 2>&1; then
    echo "ORT_USE_CCACHE=1 but '$ORT_CCACHE' was not found on PATH" >&2
    exit 1
  fi
  cmake_extra_defines+=(
    CMAKE_C_COMPILER_LAUNCHER="$ORT_CCACHE"
    CMAKE_CXX_COMPILER_LAUNCHER="$ORT_CCACHE"
  )
fi

if [[ "$ORT_COMPILE_NO_WARNING_AS_ERROR" == "1" ]]; then
  build_args+=(--compile_no_warning_as_error)
fi

build_args+=(--cmake_extra_defines "${cmake_extra_defines[@]}")

if [[ -n "$ORT_BUILD_TARGETS" ]]; then
  # shellcheck disable=SC2206
  build_targets=($ORT_BUILD_TARGETS)
  build_args+=(--targets "${build_targets[@]}")
fi

# shellcheck disable=SC2206
extra_args=($ORT_BUILD_EXTRA_ARGS)

"$ORT_PYTHON" "$ORT_SRC_DIR/tools/ci_build/build.py" "${build_args[@]}" "${extra_args[@]}"

find "$ORT_SRC_DIR/build" -path '*dist/*.whl' -type f -print
