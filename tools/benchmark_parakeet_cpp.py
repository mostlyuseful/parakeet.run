#!/usr/bin/env python3
"""Benchmark parakeet.cpp through its C-API with one model load and repeated transcribe calls."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Any


class ParakeetCppApi:
    def __init__(self, lib_path: Path) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._lib.parakeet_capi_abi_version.argtypes = []
        self._lib.parakeet_capi_abi_version.restype = ctypes.c_int
        self._lib.parakeet_capi_load.argtypes = [ctypes.c_char_p]
        self._lib.parakeet_capi_load.restype = ctypes.c_void_p
        self._lib.parakeet_capi_free.argtypes = [ctypes.c_void_p]
        self._lib.parakeet_capi_free.restype = None
        self._lib.parakeet_capi_transcribe_path.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        self._lib.parakeet_capi_transcribe_path.restype = ctypes.c_void_p
        self._lib.parakeet_capi_free_string.argtypes = [ctypes.c_void_p]
        self._lib.parakeet_capi_free_string.restype = None
        self._lib.parakeet_capi_last_error.argtypes = [ctypes.c_void_p]
        self._lib.parakeet_capi_last_error.restype = ctypes.c_char_p

    def abi_version(self) -> int:
        return int(self._lib.parakeet_capi_abi_version())

    def load(self, model_path: Path) -> ctypes.c_void_p:
        ctx = self._lib.parakeet_capi_load(os.fsencode(model_path))
        if not ctx:
            raise RuntimeError(f"parakeet_capi_load failed for {model_path}")
        return ctypes.c_void_p(ctx)

    def free(self, ctx: ctypes.c_void_p) -> None:
        self._lib.parakeet_capi_free(ctx)

    def last_error(self, ctx: ctypes.c_void_p) -> str:
        value = self._lib.parakeet_capi_last_error(ctx)
        return value.decode("utf-8") if value else ""

    def transcribe_path(self, ctx: ctypes.c_void_p, audio_path: Path, decoder: int) -> str:
        ptr = self._lib.parakeet_capi_transcribe_path(ctx, os.fsencode(audio_path), decoder)
        if not ptr:
            detail = self.last_error(ctx) or "unknown error"
            raise RuntimeError(f"parakeet_capi_transcribe_path failed: {detail}")
        try:
            return ctypes.string_at(ptr).decode("utf-8")
        finally:
            self._lib.parakeet_capi_free_string(ptr)


def _default_lib_path() -> Path | None:
    value = os.environ.get("PARAKEET_CPP_LIB_PATH")
    return Path(value) if value else None


def _default_model_path() -> Path | None:
    value = os.environ.get("PARAKEET_CPP_MODEL_PATH")
    return Path(value) if value else None


def _audio_duration_seconds(audio_path: Path) -> float:
    with wave.open(str(audio_path), "rb") as wav_file:
        frame_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
    return float(frame_count) / float(frame_rate)


def _decoder_flag(name: str) -> int:
    return {"default": 0, "ctc": 1, "tdt": 2}[name]


def benchmark_parakeet_cpp(
    *,
    lib_path: Path,
    model_path: Path,
    audio_path: Path,
    decoder: str,
    warmup_iterations: int,
    iterations: int,
) -> dict[str, Any]:
    api = ParakeetCppApi(lib_path)
    audio_duration_seconds = _audio_duration_seconds(audio_path)

    load_start = time.perf_counter()
    ctx = api.load(model_path)
    model_load_seconds = time.perf_counter() - load_start

    try:
        for _ in range(warmup_iterations):
            api.transcribe_path(ctx, audio_path, _decoder_flag(decoder))

        texts: list[str] = []
        iteration_seconds: list[float] = []
        for _ in range(iterations):
            start = time.perf_counter()
            texts.append(api.transcribe_path(ctx, audio_path, _decoder_flag(decoder)))
            iteration_seconds.append(time.perf_counter() - start)
    finally:
        api.free(ctx)

    avg_seconds = statistics.fmean(iteration_seconds)
    median_seconds = statistics.median(iteration_seconds)
    avg_rtf = avg_seconds / audio_duration_seconds
    median_rtf = median_seconds / audio_duration_seconds

    return {
        "implementation": "parakeet.cpp",
        "lib_path": str(lib_path),
        "model_path": str(model_path),
        "audio_path": str(audio_path),
        "audio_duration_seconds": audio_duration_seconds,
        "abi_version": api.abi_version(),
        "decoder": decoder,
        "warmup_iterations": warmup_iterations,
        "iterations": iterations,
        "model_load_seconds": model_load_seconds,
        "iteration_seconds": iteration_seconds,
        "average_seconds": avg_seconds,
        "median_seconds": median_seconds,
        "average_rtf": avg_rtf,
        "median_rtf": median_rtf,
        "transcript": texts[-1] if texts else "",
        "exact_transcript_stable": len(set(texts)) <= 1,
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_path", type=Path)
    parser.add_argument("--lib-path", type=Path, default=_default_lib_path())
    parser.add_argument("--model-path", type=Path, default=_default_model_path())
    parser.add_argument("--decoder", choices=["default", "ctc", "tdt"], default="default")
    parser.add_argument("--warmup-iterations", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args(argv)


def _format_report(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "parakeet.cpp benchmark",
            f"- audio: {report['audio_path']} ({report['audio_duration_seconds']:.3f}s)",
            f"- model: {report['model_path']}",
            f"- lib: {report['lib_path']}",
            f"- model load: {report['model_load_seconds']:.3f}s",
            f"- avg steady-state: {report['average_seconds']:.3f}s ({report['average_rtf']:.3f} RTF)",
            f"- median steady-state: {report['median_seconds']:.3f}s ({report['median_rtf']:.3f} RTF)",
            f"- transcript stable across timed runs: {report['exact_transcript_stable']}",
        ]
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.lib_path is None:
        print("set PARAKEET_CPP_LIB_PATH or pass --lib-path", file=sys.stderr)
        return 2
    if args.model_path is None:
        print("set PARAKEET_CPP_MODEL_PATH or pass --model-path", file=sys.stderr)
        return 2
    if not args.lib_path.is_file():
        print(f"shared library not found: {args.lib_path}", file=sys.stderr)
        return 2
    if not args.model_path.is_file():
        print(f"GGUF model not found: {args.model_path}", file=sys.stderr)
        return 2
    if not args.audio_path.is_file():
        print(f"audio fixture not found: {args.audio_path}", file=sys.stderr)
        return 2

    try:
        report = benchmark_parakeet_cpp(
            lib_path=args.lib_path,
            model_path=args.model_path,
            audio_path=args.audio_path,
            decoder=args.decoder,
            warmup_iterations=args.warmup_iterations,
            iterations=args.iterations,
        )
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
