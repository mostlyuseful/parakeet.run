"""Thin ctypes wrapper and artifact utilities for the Vulkan Q4Fused shared library.

The shared library must be built first:
    cmake -B /tmp/vulkan-q4-lib-build -S cpp/vulkan_q4_lib -DCMAKE_BUILD_TYPE=Release
    cmake --build /tmp/vulkan-q4-lib-build -j4

Usage:
    lib = load_vulkan_q4_lib()
    spec = load_q4_fused_projection_spec(...)
    handle = VulkanQ4FusedHandle.from_spec(lib, spec)
    handle.run_into(input_data, output_array, rows)
    handle.close()
"""

from __future__ import annotations

import ctypes
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[2]

_LIB_CANDIDATES = [
    _REPO / ".tmp/vulkan-q4-lib/libvulkan_q4_fused.so",
    Path(".tmp/vulkan-q4-lib/libvulkan_q4_fused.so"),
]

DEFAULT_FFN_PROJECTION_FAMILIES = (
    "feed_forward1/linear1",
    "feed_forward1/linear2",
    "feed_forward2/linear1",
    "feed_forward2/linear2",
)


@dataclass(frozen=True)
class Q4FusedProjectionSpec:
    """Packed Q4 projection plus enough metadata to create a Vulkan handle."""

    graph_label: str
    layer: int | None
    family: str
    node_name: str
    K: int
    N: int
    block_size: int
    packed_q4_u32: bytes
    scale_tiles: bytes
    q4_raw: bytes | None = None
    scales_raw: bytes | None = None

    @property
    def upload_bytes(self) -> int:
        return len(self.packed_q4_u32) + len(self.scale_tiles)


def _find_lib() -> Path | None:
    for p in _LIB_CANDIDATES:
        if p.exists():
            return p
    return None


def load_vulkan_q4_lib():
    """Return a ctypes CDLL, or None if not built / Vulkan unavailable."""
    lib_path = os.environ.get("PARAKEET_VULKAN_Q4_LIB")
    if not lib_path:
        found = _find_lib()
        if found:
            lib_path = str(found)
    if not lib_path or not Path(lib_path).exists():
        return None
    lib = ctypes.CDLL(str(lib_path))
    lib.q4_fused_create.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),  # q4_u32
        ctypes.c_uint32,  # q4_len (number of u32)
        ctypes.POINTER(ctypes.c_float),  # scales
        ctypes.c_uint32,  # scales_len
        ctypes.c_uint32,  # K
        ctypes.c_uint32,  # N
    ]
    lib.q4_fused_create.restype = ctypes.c_void_p
    lib.q4_fused_destroy.argtypes = [ctypes.c_void_p]
    lib.q4_fused_destroy.restype = None
    lib.q4_fused_run.argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.POINTER(ctypes.c_float),  # input
        ctypes.c_uint32,  # rows
        ctypes.POINTER(ctypes.c_float),  # output
    ]
    lib.q4_fused_run.restype = ctypes.c_int
    lib.q4_fused_run_many.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),  # handles
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),  # inputs
        ctypes.POINTER(ctypes.c_uint32),  # rows
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),  # outputs
        ctypes.c_uint32,  # count
    ]
    lib.q4_fused_run_many.restype = ctypes.c_int
    lib.q4_fused_run_chains_silu.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),  # first handles
        ctypes.POINTER(ctypes.c_void_p),  # second handles
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),  # inputs
        ctypes.c_uint32,  # rows
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),  # outputs
        ctypes.c_uint32,  # count
    ]
    lib.q4_fused_run_chains_silu.restype = ctypes.c_int
    return lib


def repack_q4_u32(q4_raw: Any, scales_raw: Any, K: int, N: int, block_size: int) -> tuple[bytes, bytes]:
    """Repack ONNX MatMulNBits Q4 tensors into the Vulkan tile-major layout.

    Input artifact layout is `[N, K/block_size, block_size/2]` uint8 Q4 bytes plus
    `[N, K/block_size]` fp32 scales. Output Q4 layout is
    `[blocks, n_blocks, k_pairs, tile_cols/4]` uint32 with four tile columns packed
    into each little-endian uint32. Scale layout is `[blocks, n_blocks, tile_cols]`.
    """
    import numpy as np

    blocks = K // block_size
    n_blocks = (N + 15) // 16
    k_pairs = block_size // 2
    tile_cols = 16
    if N % tile_cols != 0:
        raise ValueError(f"N={N} is not divisible by tile_cols={tile_cols}")
    if K % block_size != 0:
        raise ValueError(f"K={K} is not divisible by block_size={block_size}")

    q4_2d = np.asarray(q4_raw, dtype=np.uint8).reshape(N, blocks, k_pairs)
    sc_2d = np.asarray(scales_raw, dtype=np.float32).reshape(N, blocks)

    # Artifact layout is output-major. Vulkan layout is block-major, with 16-column tiles.
    packed_q4 = q4_2d.reshape(n_blocks, tile_cols, blocks, k_pairs).transpose(2, 0, 3, 1)
    scale_tiles = sc_2d.reshape(n_blocks, tile_cols, blocks).transpose(2, 0, 1).copy()

    # Pack every four tile columns into one little-endian uint32.
    q4_groups = packed_q4.reshape(blocks, n_blocks, k_pairs, tile_cols // 4, 4).astype(np.uint32)
    packed_u32 = q4_groups[..., 0] | (q4_groups[..., 1] << 8) | (q4_groups[..., 2] << 16) | (q4_groups[..., 3] << 24)
    return packed_u32.tobytes(), scale_tiles.tobytes()


def _graph_by_label(manifest: dict[str, Any], graph_label: str) -> dict[str, Any]:
    return next(graph for graph in manifest["graphs"] if graph["label"] == graph_label)


def _tensor_path(artifact_dir: Path, graph: dict[str, Any], tensor_name: str) -> Path:
    tensor_file = next(t["file"] for t in graph["tensors"] if t["name"] == tensor_name)
    return artifact_dir / tensor_file


def _family_from_node_name(node_name: str) -> str:
    for family in DEFAULT_FFN_PROJECTION_FAMILIES:
        if family in node_name:
            return family
    return "unknown"


def _layer_from_node_name(node_name: str) -> int | None:
    marker = "/layers."
    if marker not in node_name:
        return None
    suffix = node_name.split(marker, 1)[1]
    try:
        return int(suffix.split("/", 1)[0])
    except (IndexError, ValueError):
        return None


def load_q4_fused_projection_spec(
    artifact_dir: str | Path,
    graph_label: str,
    node_name_substring: str,
    *,
    include_raw: bool = False,
) -> Q4FusedProjectionSpec:
    """Load and repack one MatMul_Q4 projection selected by node-name substring."""
    import numpy as np

    artifact_dir = Path(artifact_dir)
    manifest = json.loads((artifact_dir / "manifest.json").read_text())
    graph = _graph_by_label(manifest, graph_label)
    node = next(n for n in graph.get("matmul_nbits", []) if node_name_substring in n.get("node_name", ""))
    if node.get("bits") != 4:
        raise ValueError(f"{node['node_name']} uses bits={node.get('bits')}, expected 4")
    K = int(node["k"])
    N = int(node["n"])
    block_size = int(node["block_size"])
    q4_raw = np.fromfile(_tensor_path(artifact_dir, graph, node["weight"]), dtype=np.uint8)
    scales_raw = np.fromfile(_tensor_path(artifact_dir, graph, node["scales"]), dtype=np.float32)
    packed_q4_u32, scale_tiles = repack_q4_u32(q4_raw, scales_raw, K, N, block_size)
    return Q4FusedProjectionSpec(
        graph_label=graph_label,
        layer=_layer_from_node_name(node["node_name"]),
        family=_family_from_node_name(node["node_name"]),
        node_name=node["node_name"],
        K=K,
        N=N,
        block_size=block_size,
        packed_q4_u32=packed_q4_u32,
        scale_tiles=scale_tiles,
        q4_raw=q4_raw.tobytes() if include_raw else None,
        scales_raw=scales_raw.tobytes() if include_raw else None,
    )


def load_nemotron_ffn_projection_specs(
    artifact_dir: str | Path,
    *,
    graph_label: str = "steady",
    families: tuple[str, ...] = DEFAULT_FFN_PROJECTION_FAMILIES,
    layers: range | None = range(24),
) -> list[Q4FusedProjectionSpec]:
    """Load all requested Nemotron feed-forward Q4 projections from the artifact."""
    specs: list[Q4FusedProjectionSpec] = []
    for layer in layers if layers is not None else range(24):
        for family in families:
            specs.append(load_q4_fused_projection_spec(artifact_dir, graph_label, f"/layers.{layer}/{family}/"))
    return specs


def run_many_ptrs(
    lib,
    handles: list["VulkanQ4FusedHandle"],
    input_ptrs: list[Any],
    rows: list[int],
    output_ptrs: list[Any],
):
    """Run many Vulkan Q4 projections with one C API call and one batched queue wait."""
    count = len(handles)
    if not (len(input_ptrs) == len(rows) == len(output_ptrs) == count):
        raise ValueError("handles, input_ptrs, rows, and output_ptrs must have the same length")
    handle_arr = (ctypes.c_void_p * count)(*[handle._handle for handle in handles])
    input_arr = (ctypes.POINTER(ctypes.c_float) * count)(*input_ptrs)
    rows_arr = (ctypes.c_uint32 * count)(*rows)
    output_arr = (ctypes.POINTER(ctypes.c_float) * count)(*output_ptrs)
    ret = lib.q4_fused_run_many(handle_arr, input_arr, rows_arr, output_arr, count)
    if ret != 0:
        raise RuntimeError(f"q4_fused_run_many returned {ret}")


def run_chains_silu_ptrs(
    lib,
    first_handles: list["VulkanQ4FusedHandle"],
    second_handles: list["VulkanQ4FusedHandle"],
    input_ptrs: list[Any],
    rows: int,
    output_ptrs: list[Any],
):
    """Run linear1→SiLU→linear2 device-resident chains without host intermediate materialization."""
    count = len(first_handles)
    if not (len(second_handles) == len(input_ptrs) == len(output_ptrs) == count):
        raise ValueError("all chain argument lists must have the same length")
    first_arr = (ctypes.c_void_p * count)(*[handle._handle for handle in first_handles])
    second_arr = (ctypes.c_void_p * count)(*[handle._handle for handle in second_handles])
    input_arr = (ctypes.POINTER(ctypes.c_float) * count)(*input_ptrs)
    output_arr = (ctypes.POINTER(ctypes.c_float) * count)(*output_ptrs)
    ret = lib.q4_fused_run_chains_silu(first_arr, second_arr, input_arr, rows, output_arr, count)
    if ret != 0:
        raise RuntimeError(f"q4_fused_run_chains_silu returned {ret}")


class VulkanQ4FusedHandle:
    """Python-side handle wrapping a single Vulkan Q4Fused linear layer.

    Created once per layer, reuses device-resident weights across calls.
    """

    def __init__(self, lib, packed_q4_u32: bytes, scales: bytes, K: int, N: int):
        self._lib = lib
        self._K = K
        self._N = N
        q4_len = len(packed_q4_u32) // 4
        sc_len = len(scales) // 4
        q4_arr = (ctypes.c_uint32 * q4_len).from_buffer_copy(packed_q4_u32)
        sc_arr = (ctypes.c_float * sc_len).from_buffer_copy(scales)
        self._handle = lib.q4_fused_create(q4_arr, q4_len, sc_arr, sc_len, K, N)
        if not self._handle:
            raise RuntimeError("VulkanQ4FusedHandle: q4_fused_create returned NULL")

    @classmethod
    def from_spec(cls, lib, spec: Q4FusedProjectionSpec) -> "VulkanQ4FusedHandle":
        return cls(lib, spec.packed_q4_u32, spec.scale_tiles, spec.K, spec.N)

    def close(self):
        if self._lib and hasattr(self, "_handle") and self._handle:
            self._lib.q4_fused_destroy(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def run_into(self, input_data: bytes, output: Any, rows: int):
        import numpy as np

        inp = np.ascontiguousarray(np.frombuffer(input_data, dtype=np.float32))
        self.run_array_into(inp, output, rows)

    def run_array_into(self, input_array: Any, output: Any, rows: int):
        import numpy as np

        inp = np.ascontiguousarray(input_array, dtype=np.float32)
        out = np.ascontiguousarray(output, dtype=np.float32)
        if inp.size != rows * self._K:
            raise ValueError(f"input has {inp.size} floats, expected {rows * self._K}")
        if out.size != rows * self._N:
            raise ValueError(f"output has {out.size} floats, expected {rows * self._N}")
        self.run_ptrs(
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rows,
        )
        if out is not output:
            output[...] = out.reshape(output.shape)

    def run_ptrs(self, input_ptr: Any, output_ptr: Any, rows: int):
        ret = self._lib.q4_fused_run(self._handle, input_ptr, rows, output_ptr)
        if ret != 0:
            raise RuntimeError(f"VulkanQ4FusedHandle: q4_fused_run returned {ret}")

    @property
    def K(self) -> int:
        return self._K

    @property
    def N(self) -> int:
        return self._N
