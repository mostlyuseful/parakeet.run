#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from parakeet_run.config import Precision, Provider
from parakeet_run.power import detect_power_status, detect_system_power_context
from parakeet_run.standalone_vulkan_backend import transcribe_file_exact


def _write_wav_segment(*, source: Path, start_s: float, end_s: float, destination: Path) -> None:
    with wave.open(str(source), "rb") as src:
        rate = src.getframerate()
        channels = src.getnchannels()
        sampwidth = src.getsampwidth()
        start_frame = max(0, int(start_s * rate))
        end_frame = max(start_frame, int(end_s * rate))
        src.setpos(start_frame)
        frames = src.readframes(end_frame - start_frame)
    with wave.open(str(destination), "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(sampwidth)
        dst.setframerate(rate)
        dst.writeframes(frames)


def _worker(task: tuple[str, str, bool, bool]) -> dict[str, object]:
    input_path, model_path, reuse_vulkan_runtime, reuse_bridge_inputs = task
    if reuse_vulkan_runtime:
        os.environ["PARAKEET_STANDALONE_EXACT_REUSE_VULKAN_RUNTIME"] = "1"
    if reuse_bridge_inputs:
        os.environ["PARAKEET_STANDALONE_EXACT_REUSE_BRIDGE_INPUTS"] = "1"
    t0 = time.perf_counter()
    tx = transcribe_file_exact(
        input_path=input_path,
        model_path=Path(model_path),
        precision=Precision.fp32,
        provider=Provider.cpu,
    )
    elapsed = time.perf_counter() - t0
    with wave.open(input_path, "rb") as src:
        audio_s = src.getnframes() / float(src.getframerate())
    return {
        "input_path": input_path,
        "audio_seconds": audio_s,
        "elapsed_seconds": elapsed,
        "rtf": elapsed / audio_s if audio_s > 0 else None,
        "text": tx.text,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", default=".tmp/clean-path-cpu-reference")
    parser.add_argument("--chunk-seconds", type=float, default=5.0)
    parser.add_argument("--stride-seconds", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reuse-vulkan-runtime", action="store_true")
    parser.add_argument("--reuse-bridge-inputs", action="store_true")
    args = parser.parse_args()

    audio = Path(args.audio)
    model = Path(args.model)
    with wave.open(str(audio), "rb") as src:
        total_s = src.getnframes() / float(src.getframerate())

    segments: list[tuple[float, float]] = []
    start = 0.0
    while start < total_s and len(segments) < args.workers:
        end = min(total_s, start + args.chunk_seconds)
        if end <= start:
            break
        segments.append((start, end))
        start += args.stride_seconds

    with TemporaryDirectory(prefix="parakeet-unique-parallel-") as tmpdir:
        seg_paths: list[Path] = []
        for i, (start_s, end_s) in enumerate(segments, start=1):
            seg_path = Path(tmpdir) / f"block-{i}.wav"
            _write_wav_segment(source=audio, start_s=start_s, end_s=end_s, destination=seg_path)
            seg_paths.append(seg_path)

        tasks = [(str(p), str(model), args.reuse_vulkan_runtime, args.reuse_bridge_inputs) for p in seg_paths]
        wall_t0 = time.perf_counter()
        with mp.Pool(processes=len(tasks)) as pool:
            results = pool.map(_worker, tasks)
        wall_elapsed = time.perf_counter() - wall_t0

    total_audio_s = sum(float(r["audio_seconds"]) for r in results)
    print(
        json.dumps(
            {
                "power_source": detect_power_status()["power_source"],
                "cpu_scaling_governor": detect_system_power_context()["cpu_scaling_governor"],
                "platform_profile": detect_system_power_context()["platform_profile"],
                "chunk_seconds": args.chunk_seconds,
                "stride_seconds": args.stride_seconds,
                "workers": len(results),
                "reuse_vulkan_runtime": args.reuse_vulkan_runtime,
                "reuse_bridge_inputs": args.reuse_bridge_inputs,
                "aggregate_audio_seconds": total_audio_s,
                "aggregate_wall_seconds": wall_elapsed,
                "aggregate_rtf": wall_elapsed / total_audio_s if total_audio_s > 0 else None,
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    mp.set_start_method("spawn")
    raise SystemExit(main())
