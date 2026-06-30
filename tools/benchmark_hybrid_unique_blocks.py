#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
import wave
from pathlib import Path
from tempfile import NamedTemporaryFile

from parakeet_run.config import Precision, Provider
from parakeet_run.power import detect_power_status, detect_system_power_context
from parakeet_run.standalone_vulkan_backend import transcribe_file_exact


def _write_wav_segment(*, source: Path, start_s: float, end_s: float) -> Path:
    with wave.open(str(source), "rb") as src:
        rate = src.getframerate()
        channels = src.getnchannels()
        sampwidth = src.getsampwidth()
        start_frame = max(0, int(start_s * rate))
        end_frame = max(start_frame, int(end_s * rate))
        src.setpos(start_frame)
        frames = src.readframes(end_frame - start_frame)
    tmp = NamedTemporaryFile(prefix="parakeet-unique-block-", suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    with wave.open(str(tmp_path), "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(sampwidth)
        dst.setframerate(rate)
        dst.writeframes(frames)
    return tmp_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", default=".tmp/clean-path-cpu-reference")
    parser.add_argument("--chunk-seconds", type=float, default=5.0)
    parser.add_argument("--stride-seconds", type=float, default=5.0)
    parser.add_argument("--max-blocks", type=int, default=4)
    parser.add_argument("--reuse-vulkan-runtime", action="store_true")
    parser.add_argument("--reuse-bridge-inputs", action="store_true")
    args = parser.parse_args()

    audio = Path(args.audio)
    model = Path(args.model)
    if args.reuse_vulkan_runtime:
        os.environ["PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME"] = "1"
    if args.reuse_bridge_inputs:
        os.environ["PARAKEET_STANDALONE_EXACT_REUSE_BRIDGE_INPUTS"] = "1"

    with wave.open(str(audio), "rb") as src:
        total_s = src.getnframes() / float(src.getframerate())

    blocks = []
    start = 0.0
    while start < total_s and len(blocks) < args.max_blocks:
        end = min(total_s, start + args.chunk_seconds)
        if end <= start:
            break
        blocks.append((start, end))
        start += args.stride_seconds

    results = []
    for idx, (start_s, end_s) in enumerate(blocks, start=1):
        seg = _write_wav_segment(source=audio, start_s=start_s, end_s=end_s)
        try:
            t0 = time.perf_counter()
            tx = transcribe_file_exact(
                input_path=str(seg),
                model_path=model,
                precision=Precision.fp32,
                provider=Provider.cpu,
            )
            elapsed = time.perf_counter() - t0
        finally:
            seg.unlink(missing_ok=True)
        audio_s = end_s - start_s
        results.append(
            {
                "block_index": idx,
                "start_seconds": start_s,
                "end_seconds": end_s,
                "audio_seconds": audio_s,
                "elapsed_seconds": elapsed,
                "rtf": elapsed / audio_s if audio_s > 0 else None,
                "text": tx.text,
            }
        )

    print(
        json.dumps(
            {
                "power_source": detect_power_status()["power_source"],
                "cpu_scaling_governor": detect_system_power_context()["cpu_scaling_governor"],
                "platform_profile": detect_system_power_context()["platform_profile"],
                "chunk_seconds": args.chunk_seconds,
                "stride_seconds": args.stride_seconds,
                "reuse_vulkan_runtime": args.reuse_vulkan_runtime,
                "reuse_bridge_inputs": args.reuse_bridge_inputs,
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
