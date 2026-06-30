#!/usr/bin/env python3
"""Offline range analysis for Nemotron AVX2 int8/int4 kernel spikes.

This is an analysis helper only. It does not run in the native timed path and does not
wire any Python integration into the product/runtime.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def load_tensor(root: Path, tensor: dict[str, Any]) -> np.ndarray:
    dtype = np.dtype(tensor["numpy_dtype"])
    data = np.fromfile(root / tensor["file"], dtype=dtype)
    return data.reshape(tuple(tensor["shape"]))


def category(node_name: str) -> str:
    if "/pre_encode/" in node_name:
        return "preencoder"
    if "/feed_forward" in node_name and "/linear1/" in node_name:
        return "ffn_linear1"
    if "/feed_forward" in node_name and "/linear2/" in node_name:
        return "ffn_linear2"
    if "/self_attn/linear_q/" in node_name:
        return "attn_q"
    if "/self_attn/linear_k/" in node_name:
        return "attn_k"
    if "/self_attn/linear_v/" in node_name:
        return "attn_v"
    if "/self_attn/linear_out/" in node_name:
        return "attn_out"
    if "/self_attn/linear_pos/" in node_name:
        return "attn_pos"
    return "other"


def unpack_q4_codes(packed: np.ndarray, k: int) -> np.ndarray:
    # Artifact layout is [N, K_blocks, block_size/2], low nibble first.
    low = packed & np.uint8(0x0F)
    high = packed >> np.uint8(4)
    codes = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    codes[..., 0::2] = low
    codes[..., 1::2] = high
    flat = codes.reshape(codes.shape[0], -1)
    return flat[:, :k]


def update_agg(agg: dict[str, Any], values: np.ndarray) -> None:
    arr = values.reshape(-1)
    if arr.size == 0:
        return
    agg["count"] += int(arr.size)
    agg["min"] = min(agg["min"], float(arr.min()))
    agg["max"] = max(agg["max"], float(arr.max()))
    agg["sum"] += float(arr.sum())
    agg["sum_sq"] += float(np.square(arr.astype(np.float64)).sum())


def finalize_agg(agg: dict[str, Any]) -> dict[str, Any]:
    count = agg["count"]
    mean = agg["sum"] / count if count else 0.0
    var = max(0.0, agg["sum_sq"] / count - mean * mean) if count else 0.0
    return {"count": count, "min": agg["min"], "max": agg["max"], "mean": mean, "std": var**0.5}


def safe_pair_margin(centered_codes: np.ndarray, activation_max: int = 255) -> tuple[int, int, int]:
    # vpmaddubsw forms signed int16 pair sums before int32 widening. For a conservative
    # full-u8 activation bound, maximize each pair by choosing activation_max for both lanes.
    if centered_codes.shape[1] % 2:
        centered_codes = np.pad(centered_codes, ((0, 0), (0, 1)))
    pairs = centered_codes.reshape(centered_codes.shape[0], -1, 2).astype(np.int16)
    max_pos_coeff = np.maximum(pairs, 0).sum(axis=2).max(initial=0)
    max_neg_coeff = np.maximum(-pairs, 0).sum(axis=2).max(initial=0)
    max_pair_abs = int(max(max_pos_coeff, max_neg_coeff) * activation_max)
    margin = 32767 - max_pair_abs
    return int(max_pair_abs), int(margin), int(max(max_pos_coeff, max_neg_coeff))


def analyze_weights(root: Path, graph_label: str) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text())
    graph = next(g for g in manifest["graphs"] if g["label"] == graph_label)
    tensors = {t["name"]: t for t in graph["tensors"]}
    categories: dict[str, dict[str, Any]] = {}
    global_scale_values: list[np.ndarray] = []
    per_node: list[dict[str, Any]] = []

    for mm in graph["matmul_nbits"]:
        cat = category(mm["node_name"])
        categories.setdefault(
            cat,
            {
                "nodes": 0,
                "packed_bytes": 0,
                "fp32_equiv_bytes": 0,
                "codes": {"count": 0, "min": 999.0, "max": -999.0, "sum": 0.0, "sum_sq": 0.0},
                "centered": {"count": 0, "min": 999.0, "max": -999.0, "sum": 0.0, "sum_sq": 0.0},
                "scale_ratio_medians": [],
                "scale_ratio_p95s": [],
                "max_pair_abs": 0,
                "min_pair_margin": 32767,
                "max_pair_coeff": 0,
            },
        )
        packed = load_tensor(root, tensors[mm["weight"]])
        scales = load_tensor(root, tensors[mm["scales"]]).astype(np.float32)
        codes = unpack_q4_codes(packed, int(mm["k"]))
        centered = codes.astype(np.int16) - 8
        max_pair_abs, margin, max_pair_coeff = safe_pair_margin(centered)
        scale_abs = np.abs(scales.reshape(scales.shape[0], -1)).astype(np.float64)
        positive = np.where(scale_abs > 0, scale_abs, np.nan)
        per_output_min = np.nanmin(positive, axis=1)
        per_output_max = np.nanmax(positive, axis=1)
        scale_ratio = per_output_max / np.maximum(per_output_min, 1.0e-30)
        scale_ratio = scale_ratio[np.isfinite(scale_ratio)]
        rec = {
            "node": mm["node_name"],
            "category": cat,
            "k": int(mm["k"]),
            "n": int(mm["n"]),
            "block_size": int(mm["block_size"]),
            "code_min": int(codes.min()),
            "code_max": int(codes.max()),
            "centered_min": int(centered.min()),
            "centered_max": int(centered.max()),
            "max_pair_abs_full_u8": max_pair_abs,
            "pair_margin_full_u8": margin,
            "max_pair_coeff": max_pair_coeff,
            "scale_abs_min": float(scale_abs.min()),
            "scale_abs_p50": float(np.percentile(scale_abs, 50)),
            "scale_abs_p95": float(np.percentile(scale_abs, 95)),
            "scale_abs_max": float(scale_abs.max()),
            "per_output_scale_ratio_p50": float(np.percentile(scale_ratio, 50)) if scale_ratio.size else 1.0,
            "per_output_scale_ratio_p95": float(np.percentile(scale_ratio, 95)) if scale_ratio.size else 1.0,
            "per_output_scale_ratio_max": float(scale_ratio.max()) if scale_ratio.size else 1.0,
        }
        per_node.append(rec)
        cagg = categories[cat]
        cagg["nodes"] += 1
        cagg["packed_bytes"] += int(tensors[mm["weight"]]["byte_size"] + tensors[mm["scales"]]["byte_size"])
        cagg["fp32_equiv_bytes"] += int(mm["k"] * mm["n"] * 4)
        update_agg(cagg["codes"], codes)
        update_agg(cagg["centered"], centered)
        cagg["scale_ratio_medians"].append(rec["per_output_scale_ratio_p50"])
        cagg["scale_ratio_p95s"].append(rec["per_output_scale_ratio_p95"])
        cagg["max_pair_abs"] = max(cagg["max_pair_abs"], max_pair_abs)
        cagg["min_pair_margin"] = min(cagg["min_pair_margin"], margin)
        cagg["max_pair_coeff"] = max(cagg["max_pair_coeff"], max_pair_coeff)
        global_scale_values.append(scale_abs.reshape(-1))

    finalized: dict[str, Any] = {}
    for cat, data in categories.items():
        finalized[cat] = {
            "nodes": data["nodes"],
            "packed_mb": data["packed_bytes"] / (1024 * 1024),
            "fp32_equiv_mb": data["fp32_equiv_bytes"] / (1024 * 1024),
            "codes": finalize_agg(data["codes"]),
            "centered": finalize_agg(data["centered"]),
            "max_pair_abs_full_u8": data["max_pair_abs"],
            "min_pair_margin_full_u8": data["min_pair_margin"],
            "max_pair_coeff": data["max_pair_coeff"],
            "median_of_node_scale_ratio_p50": float(np.median(data["scale_ratio_medians"])),
            "max_node_scale_ratio_p95": float(np.max(data["scale_ratio_p95s"])),
        }
    all_scales = np.concatenate(global_scale_values)
    return {
        "graph": graph_label,
        "category_summary": finalized,
        "global_scales": {
            "abs_min": float(all_scales.min()),
            "abs_p50": float(np.percentile(all_scales, 50)),
            "abs_p95": float(np.percentile(all_scales, 95)),
            "abs_p99": float(np.percentile(all_scales, 99)),
            "abs_max": float(all_scales.max()),
        },
        "top_scale_ratio_nodes": sorted(per_node, key=lambda r: r["per_output_scale_ratio_p95"], reverse=True)[:10],
        "worst_pair_nodes": sorted(per_node, key=lambda r: r["pair_margin_full_u8"])[:10],
    }


def stats_for_array(name: str, arr: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(arr)
    finite = arr[np.isfinite(arr)]
    return {
        "name": name,
        "shape": list(arr.shape),
        "min": float(finite.min()),
        "p0_1": float(np.percentile(finite, 0.1)),
        "p1": float(np.percentile(finite, 1)),
        "p50": float(np.percentile(finite, 50)),
        "p99": float(np.percentile(finite, 99)),
        "p99_9": float(np.percentile(finite, 99.9)),
        "max": float(finite.max()),
        "abs_max": float(np.max(np.abs(finite))),
    }


def analyze_activation_fixtures(paths: list[Path]) -> list[dict[str, Any]]:
    interesting = [
        "norm_feed_forward",
        "feed_forward1__activation",
        "feed_forward2__activation",
        "norm_self_att",
        "Concat_output",
        "Reshape_8_output",
        "pos_enc",
        "__Slice_output_0",
    ]
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        data = np.load(path)
        for key in data.files:
            if not any(token in key for token in interesting):
                continue
            arr = data[key]
            if arr.dtype.kind != "f":
                continue
            row = stats_for_array(key, arr)
            row["source"] = str(path)
            rows.append(row)
    return rows


def analyze_graph_activation_taps(artifact: Path, extension_build: Path) -> list[dict[str, Any]]:
    sys.path.insert(0, str(extension_build))
    import _nemotron_int4_encoder as ext  # type: ignore

    taps = [
        "/pre_encode/out/Add_output_0",
        "/layers.0/norm_feed_forward1/LayerNormalization_output_0",
        "/layers.0/feed_forward1/activation/Mul_output_0",
        "/layers.0/norm_self_att/LayerNormalization_output_0",
        "/layers.0/self_attn/Concat_output_0",
        "/layers.0/self_attn/Reshape_8_output_0",
        "/layers.0/norm_feed_forward2/LayerNormalization_output_0",
        "/layers.0/feed_forward2/activation/Mul_output_0",
    ]
    rng = np.random.default_rng(1234)
    cases = {
        "steady_zero": np.zeros((1, 128, 41), np.float32),
        "steady_random_normal_0p01": rng.normal(0.0, 0.01, size=(1, 128, 41)).astype(np.float32),
        "steady_random_normal_1p0": rng.normal(0.0, 1.0, size=(1, 128, 41)).astype(np.float32),
    }
    rows: list[dict[str, Any]] = []
    for case, audio in cases.items():
        inputs = {
            "audio_signal": audio,
            "length": np.array([audio.shape[2]], np.int64),
            "cache_last_channel": np.zeros((1, 24, 56, 1024), np.float32),
            "cache_last_time": np.zeros((1, 24, 1024, 8), np.float32),
            "cache_last_channel_len": np.array([0], np.int64),
        }
        out = ext.execute_plan_subset_named(str(artifact), "steady", inputs, taps)
        for name in taps:
            row = stats_for_array(name, np.asarray(out[name]))
            row["source"] = case
            rows.append(row)
    return rows


def print_weight_summary(summary: dict[str, Any]) -> None:
    print(f"WEIGHT_GRAPH {summary['graph']}")
    print("global_scales", json.dumps(summary["global_scales"], sort_keys=True))
    print(
        "category nodes packed_mb fp32_mb code_range centered_range max_pair_abs_full_u8 margin "
        "max_pair_coeff median_scale_ratio_p50 max_scale_ratio_p95"
    )
    for cat, rec in sorted(summary["category_summary"].items()):
        print(
            cat,
            rec["nodes"],
            f"{rec['packed_mb']:.1f}",
            f"{rec['fp32_equiv_mb']:.1f}",
            f"{int(rec['codes']['min'])}..{int(rec['codes']['max'])}",
            f"{int(rec['centered']['min'])}..{int(rec['centered']['max'])}",
            rec["max_pair_abs_full_u8"],
            rec["min_pair_margin_full_u8"],
            rec["max_pair_coeff"],
            f"{rec['median_of_node_scale_ratio_p50']:.2f}",
            f"{rec['max_node_scale_ratio_p95']:.2f}",
        )
    print("top_scale_ratio_nodes")
    for rec in summary["top_scale_ratio_nodes"][:5]:
        print(
            rec["category"],
            rec["node"],
            f"ratio_p50={rec['per_output_scale_ratio_p50']:.2f}",
            f"ratio_p95={rec['per_output_scale_ratio_p95']:.2f}",
            f"ratio_max={rec['per_output_scale_ratio_max']:.2f}",
            f"scale_abs_p50={rec['scale_abs_p50']:.6g}",
        )
    print("worst_pair_nodes")
    for rec in summary["worst_pair_nodes"][:5]:
        print(
            rec["category"],
            rec["node"],
            "max_pair_abs",
            rec["max_pair_abs_full_u8"],
            "margin",
            rec["pair_margin_full_u8"],
        )


def print_activation_rows(rows: list[dict[str, Any]]) -> None:
    print("ACTIVATION_RANGES source name shape min p0.1 p1 p50 p99 p99.9 max abs_max")
    for row in rows:
        print(
            row["source"],
            row["name"],
            row["shape"],
            f"{row['min']:.6g}",
            f"{row['p0_1']:.6g}",
            f"{row['p1']:.6g}",
            f"{row['p50']:.6g}",
            f"{row['p99']:.6g}",
            f"{row['p99_9']:.6g}",
            f"{row['max']:.6g}",
            f"{row['abs_max']:.6g}",
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=Path(".tmp/nemotron-cpp-int4-graph-plan/artifact"))
    parser.add_argument("--graph", default="steady")
    parser.add_argument("--with-graph-activations", action="store_true")
    parser.add_argument(
        "--extension-build", type=Path, default=Path(".tmp/nemotron-int4-openblas-release-extension-build")
    )
    args = parser.parse_args()

    summary = analyze_weights(args.artifact, args.graph)
    print_weight_summary(summary)
    fixture_rows = analyze_activation_fixtures(
        [Path(".tmp/direct_layer0_steady_fixture.npz"), Path(".tmp/direct_layer0_fixture.npz")]
    )
    if fixture_rows:
        print_activation_rows(fixture_rows)
    if args.with_graph_activations:
        graph_rows = analyze_graph_activation_taps(args.artifact, args.extension_build)
        print_activation_rows(graph_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
