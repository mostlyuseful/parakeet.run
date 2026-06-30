#!/usr/bin/env python3
"""Export a NeMo ASR checkpoint to ONNX split artifacts for local runtime probing."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.nemo_checkpoint import extract_nemo_runtime_assets
from parakeet_run.nemotron_model import NEMOTRON_PROMPT_KERNEL


def _is_nemo_available() -> bool:
    return importlib.util.find_spec("nemo") is not None


def _load_onnx_module() -> Any | None:
    spec = importlib.util.find_spec("onnx")
    if spec is None:
        return None
    import onnx  # type: ignore[import-not-found]

    return onnx


def _onnx_io_summary(path: Path) -> dict[str, Any] | None:
    onnx = _load_onnx_module()
    if onnx is None:
        return None

    model = onnx.load(path)

    def _shape(value: Any) -> list[int | str]:
        dims: list[int | str] = []
        tensor_type = value.type.tensor_type
        for dim in tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(dim.dim_value)
            elif dim.HasField("dim_param"):
                dims.append(dim.dim_param)
            else:
                dims.append("?")
        return dims

    return {
        "inputs": [{"name": value.name, "shape": _shape(value)} for value in model.graph.input],
        "outputs": [{"name": value.name, "shape": _shape(value)} for value in model.graph.output],
    }


def _write_prompt_kernel_npz(model: Any, output_dir: Path) -> Path:
    state = model.state_dict()
    output_path = output_dir / NEMOTRON_PROMPT_KERNEL
    np.savez(
        output_path,
        weight1=state["prompt_kernel.0.weight"].detach().cpu().numpy().astype(np.float32, copy=False),
        bias1=state["prompt_kernel.0.bias"].detach().cpu().numpy().astype(np.float32, copy=False),
        weight2=state["prompt_kernel.2.weight"].detach().cpu().numpy().astype(np.float32, copy=False),
        bias2=state["prompt_kernel.2.bias"].detach().cpu().numpy().astype(np.float32, copy=False),
    )
    return output_path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="path to a .nemo checkpoint")
    parser.add_argument("output_dir", type=Path, help="directory to write exported ONNX artifacts into")
    parser.add_argument(
        "--cache-support",
        action="store_true",
        help="enable cache/state IO in the exported encoder graph when the model supports it",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="optional JSON file describing the emitted artifacts and ONNX graph IO",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    if not args.checkpoint.is_file():
        print(f"NeMo checkpoint not found: {args.checkpoint}", file=sys.stderr)
        return 2

    if not _is_nemo_available():
        print(
            "NVIDIA NeMo is not installed. For Nemotron export probes, run with for example:\n"
            "  uv run --with 'git+https://github.com/NVIDIA/NeMo.git@main#egg=nemo_toolkit[asr]' "
            "tools/export_nemo_to_onnx.py <checkpoint.nemo> <output_dir> --cache-support",
            file=sys.stderr,
        )
        return 2

    import nemo.collections.asr as nemo_asr  # type: ignore[import-not-found]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_stub = args.output_dir / "model.onnx"

    model = nemo_asr.models.ASRModel.restore_from(str(args.checkpoint), map_location="cpu")
    model.eval()
    streaming_manifest: dict[str, Any] | None = None
    if args.cache_support:
        model.set_export_config({"cache_support": True})
        encoder = model.encoder
        cache_last_channel, cache_last_time, cache_last_channel_len = encoder.get_initial_cache_state(
            batch_size=1,
            device="cpu",
            max_dim=100,
        )
        streaming_cfg = encoder.streaming_cfg
        streaming_manifest = {
            "chunk_size": streaming_cfg.chunk_size,
            "shift_size": streaming_cfg.shift_size,
            "cache_drop_size": streaming_cfg.cache_drop_size,
            "last_channel_cache_size": streaming_cfg.last_channel_cache_size,
            "valid_out_len": streaming_cfg.valid_out_len,
            "pre_encode_cache_size": streaming_cfg.pre_encode_cache_size,
            "drop_extra_pre_encoded": streaming_cfg.drop_extra_pre_encoded,
            "last_channel_num": streaming_cfg.last_channel_num,
            "last_time_num": streaming_cfg.last_time_num,
            "initial_cache_shapes": {
                "cache_last_channel": list(cache_last_channel.shape),
                "cache_last_time": list(cache_last_time.shape),
                "cache_last_channel_len": list(cache_last_channel_len.shape),
            },
            "initial_cache_len_values": cache_last_channel_len.tolist(),
        }
    model.export(str(output_stub), check_trace=False)

    if args.cache_support and getattr(model.encoder.streaming_cfg, "drop_extra_pre_encoded", 0) > 0:
        previous_drop = model.encoder.streaming_cfg.drop_extra_pre_encoded
        with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as tmpdir:
            tmp_output_stub = Path(tmpdir) / "model.onnx"
            model.encoder.streaming_cfg.drop_extra_pre_encoded = 0
            model.export(str(tmp_output_stub), check_trace=False)
            tmp_path = Path(tmpdir)
            step0_dir = args.output_dir / "encoder-step0"
            step0_dir.mkdir(parents=True, exist_ok=True)
            for path in tmp_path.iterdir():
                if not path.is_file() or path.name == "decoder_joint-model.onnx":
                    continue
                target = step0_dir / path.name
                shutil.copy2(path, target)
        model.encoder.streaming_cfg.drop_extra_pre_encoded = previous_drop

    _write_prompt_kernel_npz(model, args.output_dir)
    copied_assets = extract_nemo_runtime_assets(checkpoint_path=args.checkpoint, output_dir=args.output_dir)
    exported_files = sorted(path.name for path in args.output_dir.iterdir() if path.is_file())
    manifest = {
        "checkpoint": str(args.checkpoint),
        "output_dir": str(args.output_dir),
        "cache_support": args.cache_support,
        "exported_files": exported_files,
        "prompt_dictionary_size": copied_assets["prompt_dictionary_size"],
        "onnx_graphs": {},
    }
    if streaming_manifest is not None:
        manifest["streaming"] = streaming_manifest
    for name in exported_files:
        if name.endswith(".onnx"):
            summary = _onnx_io_summary(args.output_dir / name)
            if summary is not None:
                manifest["onnx_graphs"][name] = summary

    manifest_path = args.manifest if args.manifest is not None else args.output_dir / "nemotron-runtime-manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    if args.manifest is None:
        print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
