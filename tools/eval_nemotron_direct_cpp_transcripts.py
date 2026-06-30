#!/usr/bin/env python3
"""Evaluate direct C++ Nemotron encoder chunks through the existing decoder/joint.

This is an experimental quality harness, not a product runtime. It constructs the
existing Nemotron live streaming session, optionally replaces its encoder calls
with the no-ORT C++ direct step0/steady chunk implementations, and lets the
existing decoder/joint path produce transcripts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.config import Precision, Provider
from parakeet_run.streaming import NemotronCacheAwareStreamingSession

_WORD_RE = re.compile(r"[A-Z0-9]+(?:'[A-Z0-9]+)?")


def _rss_mb() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def _normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.upper()))


def _edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    prev = list(range(len(b) + 1))
    for i, ai in enumerate(a, start=1):
        cur = [i]
        for j, bj in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ai == bj else 1)))
        prev = cur
    return prev[-1]


def _wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_norm = _normalize_text(reference)
    hyp_norm = _normalize_text(hypothesis)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = _edit_distance(ref_words, hyp_words) / max(1, len(ref_words))
    ref_chars = ref_norm.replace(" ", "")
    hyp_chars = hyp_norm.replace(" ", "")
    cer = _edit_distance(ref_chars, hyp_chars) / max(1, len(ref_chars))
    return wer, cer


@dataclass(frozen=True)
class ManifestItem:
    utterance_id: str
    audio_path: Path
    transcript: str


@dataclass(frozen=True)
class TranscriptEvalResult:
    utterance_id: str
    mode: str
    audio_path: str
    reference: str
    hypothesis: str
    normalized_reference: str
    normalized_hypothesis: str
    wer: float
    cer: float
    wall_seconds: float
    rss_before_mb: float | None
    rss_after_mb: float | None
    chunk_count: int
    encoder_seconds_total: float
    encoder_seconds_mean: float | None
    encoder_seconds_max: float | None
    first_chunk_seconds: float | None
    steady_chunk_seconds_mean: float | None
    decoder_joint_seconds_total: float
    decoder_joint_calls: int
    observations: list[dict[str, Any]]


def _load_manifest(path: Path) -> list[ManifestItem]:
    base = path.parent
    items: list[ManifestItem] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            audio_path = Path(payload["audio_path"])
            if not audio_path.is_absolute():
                audio_path = base / audio_path
            items.append(
                ManifestItem(
                    utterance_id=str(payload.get("utterance_id") or audio_path.stem),
                    audio_path=audio_path,
                    transcript=str(payload["transcript"]),
                )
            )
    return items


def _load_cpp_extension(extension_build_dir: Path):
    sys.path.insert(0, str(extension_build_dir))
    try:
        import _nemotron_int4_encoder as ext  # type: ignore[import-not-found]
    finally:
        try:
            sys.path.remove(str(extension_build_dir))
        except ValueError:
            pass
    return ext


def _install_direct_encoder(
    session: NemotronCacheAwareStreamingSession,
    *,
    ext: Any,
    artifact_path: Path,
    weight_mode: str,
) -> list[dict[str, Any]]:
    step0 = ext.DirectStep0ChunkExperiment(str(artifact_path), "step0", weight_mode)
    steady = ext.DirectSteadyChunkExperiment(str(artifact_path), "steady", weight_mode)
    calls: list[dict[str, Any]] = []

    def _direct_run(output_names: list[str], feed: dict[str, np.ndarray], *, is_first_chunk: bool):
        started = time.perf_counter()
        if is_first_chunk:
            # The live feature buffer is 41 frames, while the exported direct step0 contract is fixed at 33 frames.
            audio_signal = np.ascontiguousarray(feed["audio_signal"][:, :, -33:])
            length = np.array([33], dtype=np.int64)
            outputs = step0.run(
                audio_signal,
                length,
                feed["cache_last_channel"],
                feed["cache_last_time"],
                feed["cache_last_channel_len"],
            )
        else:
            outputs = steady.run(
                feed["audio_signal"],
                feed["length"],
                feed["cache_last_channel"],
                feed["cache_last_time"],
                feed["cache_last_channel_len"],
            )
        elapsed = time.perf_counter() - started
        calls.append({"is_first_chunk": bool(is_first_chunk), "seconds": elapsed})
        return [outputs[name] for name in output_names]

    session._runtime._run_encoder = _direct_run  # noqa: SLF001 - intentional experimental harness hook
    return calls


def _install_timed_ort_encoder(session: NemotronCacheAwareStreamingSession) -> list[dict[str, Any]]:
    original = session._runtime._run_encoder  # noqa: SLF001
    calls: list[dict[str, Any]] = []

    def _timed_run(output_names: list[str], feed: dict[str, np.ndarray], *, is_first_chunk: bool):
        started = time.perf_counter()
        outputs = original(output_names, feed, is_first_chunk=is_first_chunk)
        elapsed = time.perf_counter() - started
        calls.append({"is_first_chunk": bool(is_first_chunk), "seconds": elapsed})
        return outputs

    session._runtime._run_encoder = _timed_run  # noqa: SLF001 - intentional experimental harness hook
    return calls


def _run_one(
    *,
    item: ManifestItem,
    model_path: Path,
    mode: str,
    ext: Any | None,
    artifact_path: Path | None,
) -> TranscriptEvalResult:
    # Keep model-readiness warmup out of quality-harness timing by default.
    os.environ.setdefault("PARAKEET_NEMOTRON_DISABLE_STREAMING_WARMUP", "1")
    rss_before = _rss_mb()
    session = NemotronCacheAwareStreamingSession(
        model_path=model_path,
        precision=Precision.fp32,
        provider=Provider.cpu,
    )
    try:
        if mode == "ort":
            encoder_calls = _install_timed_ort_encoder(session)
        else:
            if ext is None or artifact_path is None:
                raise ValueError("direct C++ modes require extension build dir and artifact path")
            encoder_calls = _install_direct_encoder(session, ext=ext, artifact_path=artifact_path, weight_mode=mode)
        started = time.perf_counter()
        with item.audio_path.open("rb") as handle:
            session.feed(handle.read())
        completed = session.finalize()
        wall_seconds = time.perf_counter() - started
        rss_after = _rss_mb()
        hypothesis = str(completed.text)
        wer, cer = _wer_cer(item.transcript, hypothesis)
        encoder_seconds = [float(call["seconds"]) for call in encoder_calls]
        steady_seconds = [float(call["seconds"]) for call in encoder_calls if not bool(call["is_first_chunk"])]
        observations = list(session._last_model_chunk_observations)  # noqa: SLF001
        return TranscriptEvalResult(
            utterance_id=item.utterance_id,
            mode=mode,
            audio_path=str(item.audio_path),
            reference=item.transcript,
            hypothesis=hypothesis,
            normalized_reference=_normalize_text(item.transcript),
            normalized_hypothesis=_normalize_text(hypothesis),
            wer=wer,
            cer=cer,
            wall_seconds=wall_seconds,
            rss_before_mb=rss_before,
            rss_after_mb=rss_after,
            chunk_count=len(encoder_calls),
            encoder_seconds_total=sum(encoder_seconds),
            encoder_seconds_mean=(sum(encoder_seconds) / len(encoder_seconds) if encoder_seconds else None),
            encoder_seconds_max=(max(encoder_seconds) if encoder_seconds else None),
            first_chunk_seconds=(encoder_seconds[0] if encoder_seconds else None),
            steady_chunk_seconds_mean=(sum(steady_seconds) / len(steady_seconds) if steady_seconds else None),
            decoder_joint_seconds_total=sum(float(obs.get("decoder_joint_wall_seconds", 0.0)) for obs in observations),
            decoder_joint_calls=sum(int(obs.get("decoder_joint_calls", 0)) for obs in observations),
            observations=observations,
        )
    finally:
        session.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(os.environ.get("PARAKEET_TEST_NEMOTRON_MODEL_PATH", ".tmp/nemotron-dual-export-fresh")),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("tests/fixtures/librispeech_dummy_eval_manifest.jsonl"),
    )
    parser.add_argument(
        "--artifact-path",
        type=Path,
        default=Path(".tmp/nemotron-cpp-int4-graph-plan/artifact"),
    )
    parser.add_argument(
        "--extension-build-dir",
        type=Path,
        default=Path(".tmp/nemotron-int4-mixed-release-extension-build"),
    )
    parser.add_argument(
        "--mode",
        action="append",
        choices=("ort", "ffn_predequant", "ffn1_s4_ffn2_fp32"),
        help="mode to evaluate; repeatable",
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    modes = args.mode or ["ort", "ffn_predequant", "ffn1_s4_ffn2_fp32"]
    ext = None
    if any(mode != "ort" for mode in modes):
        ext = _load_cpp_extension(args.extension_build_dir)
    items = _load_manifest(args.manifest)
    results = [
        _run_one(item=item, model_path=args.model_path, mode=mode, ext=ext, artifact_path=args.artifact_path)
        for item in items
        for mode in modes
    ]
    payload = {
        "model_path": str(args.model_path),
        "manifest": str(args.manifest),
        "artifact_path": str(args.artifact_path),
        "extension_build_dir": str(args.extension_build_dir),
        "results": [asdict(result) for result in results],
    }
    text = json.dumps(payload, indent=2)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
