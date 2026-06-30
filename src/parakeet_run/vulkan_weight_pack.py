"""Weight pack: loads all 612 encoder weights into one aligned SSBO with offset table.

Provides per-layer weight lookup for Vulkan descriptor writes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALIGNMENT = 16  # bytes


@dataclass
class WeightEntry:
    offset_bytes: int  # byte offset into the SSBO
    size_bytes: int  # actual data size (not aligned)
    shape: tuple[int, ...]


class WeightPack:
    """Packs all 24 layers of encoder weights into a single float32 array."""

    def __init__(self, weight_dir: str, mapping_path: str, bake_scales: bool = True):
        weight_dir = Path(weight_dir)
        with open(mapping_path) as f:
            self._mapping = json.load(f)

        # Keys that need 0.5 scale baked
        SCALE_KEYS = {"ff1_out_weight", "ff2_out_weight"}
        # Keys that need transposing for MatMul (store as [IC, OC] instead of [OC, IC])
        TRANSPOSE_KEYS = {"conv_pw1_weight", "conv_pw2_weight"}

        # Phase 1: compute layout
        entries: dict[tuple[int, str], WeightEntry] = {}
        offset = 0
        for layer_idx in sorted(self._mapping.keys(), key=int):
            m = self._mapping[layer_idx]
            for key in sorted(m.keys()):
                name = m[key]
                if not isinstance(name, str):
                    continue
                fn = weight_dir / "encoder-initializers" / (name + ".npy")
                if not fn.exists():
                    continue
                arr = np.squeeze(np.load(fn))
                nbytes = arr.nbytes
                # 16-byte alignment
                aligned = (offset + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
                entries[(int(layer_idx), key)] = WeightEntry(offset_bytes=aligned, size_bytes=nbytes, shape=arr.shape)
                offset = aligned + nbytes

        total = (offset + ALIGNMENT - 1) & ~(ALIGNMENT - 1)
        self._entries = entries
        self._total_bytes = total

        # Phase 2: fill the array (with optional 0.5 scale baking and transpose)
        buf = np.zeros(total // 4, dtype=np.float32)  # float32 = 4 bytes
        for (layer_idx, key), entry in entries.items():
            m = self._mapping[str(layer_idx)]
            name = m[key]
            fn = weight_dir / "encoder-initializers" / (name + ".npy")
            arr = np.squeeze(np.load(fn)).astype(np.float32)
            if bake_scales and key in SCALE_KEYS:
                arr = arr * 0.5
            if bake_scales and key in TRANSPOSE_KEYS:
                arr = arr.T.copy()  # [OC,IC] → [IC,OC]
            start = entry.offset_bytes // 4
            end = start + arr.size
            buf[start:end] = arr.ravel()

        self._buf = buf

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def data(self) -> np.ndarray:
        return self._buf

    def offset(self, layer_idx: int, key: str) -> int:
        """Return byte offset of a weight in the SSBO."""
        return self._entries[(layer_idx, key)].offset_bytes

    def size(self, layer_idx: int, key: str) -> int:
        """Return byte size of a weight in the SSBO."""
        return self._entries[(layer_idx, key)].size_bytes

    def shape(self, layer_idx: int, key: str) -> tuple[int, ...]:
        return self._entries[(layer_idx, key)].shape


def build_weight_pack(
    weight_dir: str = ".tmp/encoder-floor-weights-0048",
    mapping_path: str = ".tmp/encoder-layer-weight-mapping.json",
) -> WeightPack:
    """Convenience factory for the default weight paths."""
    return WeightPack(weight_dir, mapping_path)
