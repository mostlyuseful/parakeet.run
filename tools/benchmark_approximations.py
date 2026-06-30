#!/usr/bin/env python3
"""Benchmark baseline and approximation candidates against a transcript manifest.

This first-pass scaffold is intentionally manifest-driven so the same evaluator can
later run against a real LibriSpeech dev-clean subset or a smaller stratified sample.

Current implemented techniques:
- baseline-fp32
- parakeet-int8-proxy

The broader approximation registry is documented in the report and can be filled in
incrementally without changing the report/output shape.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

# ruff: noqa: E402
from parakeet_run.audio import load_wav_info
from parakeet_run.benchmark import collect_environment_metadata
from parakeet_run.config import ModelFamily, Precision, Provider
from parakeet_run.errors import AudioInputError
from parakeet_run.onnx_backend import load_onnx_model_runtime, transcribe_with_runtime
from parakeet_run.text_metrics import character_error_rate, normalize_transcript, word_error_rate


@dataclass(frozen=True)
class CorpusEntry:
    audio_path: Path
    transcript: str
    utterance_id: str


@dataclass(frozen=True)
class TechniqueSpec:
    key: str
    label: str
    implemented: bool
    complexity: str
    memory_reduction_fraction: float
    precision: Precision
    family_support: tuple[ModelFamily, ...]
    note: str


@dataclass(frozen=True)
class UtteranceReport:
    utterance_id: str
    audio_path: str
    audio_seconds: float
    elapsed_seconds: float
    real_time_factor: float
    provider: str
    transcript: str
    normalized_reference: str
    normalized_hypothesis: str
    word_error_rate: float
    character_error_rate: float


@dataclass(frozen=True)
class TechniqueReport:
    technique: str
    label: str
    model_family: str
    model_path: str
    implemented: bool
    complexity: str
    memory_reduction_fraction: float
    total_audio_seconds: float
    total_elapsed_seconds: float
    corpus_word_error_rate: float
    corpus_character_error_rate: float
    average_real_time_factor: float
    projected_rtf_by_target: dict[str, float]
    note: str
    utterances: list[UtteranceReport]
    environment: dict[str, object]


# Public benchmark references captured from accessible Geekbench Browser search snippets on 2026-06-13.
# These are deliberately documented as coarse single-core scaling placeholders for *projected* SBC RTF,
# not as measured ASR speed ratios.
SBC_SINGLE_CORE_SCALE_FACTORS: Final[dict[str, float]] = {
    "rpi4_cortex_a72": 1744.0 / 293.0,
    "intel_j4125": 1744.0 / 438.0,
    "intel_n5095": 1744.0 / 492.0,
}

TECHNIQUES: Final[dict[str, TechniqueSpec]] = {
    "baseline-fp32": TechniqueSpec(
        key="baseline-fp32",
        label="Baseline fp32 CPU",
        implemented=True,
        complexity="baseline",
        memory_reduction_fraction=0.0,
        precision=Precision.fp32,
        family_support=(ModelFamily.parakeet, ModelFamily.nemotron_streaming),
        note="Reference path using the existing CPU ONNX backend.",
    ),
    "parakeet-int8-proxy": TechniqueSpec(
        key="parakeet-int8-proxy",
        label="Parakeet int8 proxy via existing backend precision switch",
        implemented=True,
        complexity="low",
        memory_reduction_fraction=0.75,
        precision=Precision.int8,
        family_support=(ModelFamily.parakeet,),
        note=(
            "First-pass proxy for dynamic int8 evaluation using the current Parakeet backend precision toggle. "
            "This is a scaffold technique, not yet a fully audited graph-rewrite quantization pipeline."
        ),
    ),
    "int4-mixed": TechniqueSpec(
        key="int4-mixed",
        label="Int4 / mixed int8+fp16 quantization",
        implemented=False,
        complexity="high",
        memory_reduction_fraction=0.875,
        precision=Precision.fp32,
        family_support=(ModelFamily.parakeet, ModelFamily.nemotron_streaming),
        note="Planned; requires a dedicated post-training quantization flow and model validation.",
    ),
    "low-rank-matmul": TechniqueSpec(
        key="low-rank-matmul",
        label="Low-rank factorized projection MatMuls",
        implemented=False,
        complexity="high",
        memory_reduction_fraction=0.0,
        precision=Precision.fp32,
        family_support=(ModelFamily.parakeet, ModelFamily.nemotron_streaming),
        note="Planned; requires ONNX graph surgery and rank-ratio sweeps.",
    ),
    "gqa-mqa-sharing": TechniqueSpec(
        key="gqa-mqa-sharing",
        label="Grouped / multi-query attention head sharing",
        implemented=False,
        complexity="very-high",
        memory_reduction_fraction=0.0,
        precision=Precision.fp32,
        family_support=(ModelFamily.parakeet, ModelFamily.nemotron_streaming),
        note="Planned; likely the most invasive graph rewrite in this sweep.",
    ),
    "activation-approx": TechniqueSpec(
        key="activation-approx",
        label="Activation approximations",
        implemented=False,
        complexity="medium",
        memory_reduction_fraction=0.0,
        precision=Precision.fp32,
        family_support=(ModelFamily.parakeet, ModelFamily.nemotron_streaming),
        note="Planned; includes GELU/ReLU, SiLU/hardswish, and piecewise-linear variants.",
    ),
    "softmax-approx": TechniqueSpec(
        key="softmax-approx",
        label="Softmax approximations",
        implemented=False,
        complexity="high",
        memory_reduction_fraction=0.0,
        precision=Precision.fp32,
        family_support=(ModelFamily.parakeet, ModelFamily.nemotron_streaming),
        note="Planned; includes online-softmax and piecewise-linear variants.",
    ),
    "rmsnorm-swap": TechniqueSpec(
        key="rmsnorm-swap",
        label="LayerNorm to RMSNorm swap",
        implemented=False,
        complexity="medium",
        memory_reduction_fraction=0.0,
        precision=Precision.fp32,
        family_support=(ModelFamily.parakeet, ModelFamily.nemotron_streaming),
        note="Planned; requires validating whether each exported graph depends on LayerNorm bias semantics.",
    ),
}


def _resolve_audio_path(raw: str, *, manifest_path: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return (manifest_path.parent / path).resolve()


def load_manifest(path: Path, *, max_utterances: int | None = None) -> list[CorpusEntry]:
    entries: list[CorpusEntry] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        audio_raw = payload.get("audio_path")
        transcript = payload.get("transcript")
        utterance_id = payload.get("utterance_id")
        if not isinstance(audio_raw, str) or not audio_raw:
            raise ValueError(f"{path}:{line_number}: expected non-empty string audio_path")
        if not isinstance(transcript, str) or not transcript:
            raise ValueError(f"{path}:{line_number}: expected non-empty string transcript")
        if not isinstance(utterance_id, str) or not utterance_id:
            utterance_id = Path(audio_raw).stem
        entries.append(
            CorpusEntry(
                audio_path=_resolve_audio_path(audio_raw, manifest_path=path),
                transcript=transcript,
                utterance_id=utterance_id,
            )
        )
        if max_utterances is not None and len(entries) >= max_utterances:
            break
    if not entries:
        raise ValueError(f"manifest is empty: {path}")
    return entries


def probe_audio_duration_seconds(path: Path) -> float:
    try:
        return load_wav_info(path).duration_seconds
    except AudioInputError:
        output = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
        )
        return float(output.strip())


@contextmanager
def materialize_input_for_family(*, input_path: Path, model_family: ModelFamily):
    del model_family
    if input_path.suffix.lower() == ".wav":
        yield input_path
        return

    tmp_root = REPO_ROOT / ".tmp" / "benchmark-approximations-audio"
    tmp_root.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(prefix=f"{input_path.stem}-", suffix=".wav", dir=tmp_root, delete=False)
    temp_path = Path(temp.name)
    temp.close()
    try:
        subprocess.check_call(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(input_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-sample_fmt",
                "s16",
                str(temp_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        yield temp_path
    finally:
        temp_path.unlink(missing_ok=True)


def project_rtf(*, baseline_rtf: float, scale_factor: float) -> float:
    return baseline_rtf * scale_factor


def evaluate_technique(
    *,
    manifest_entries: list[CorpusEntry],
    model_path: Path,
    model_family: ModelFamily,
    provider: Provider,
    technique: TechniqueSpec,
) -> TechniqueReport:
    if model_family not in technique.family_support:
        raise ValueError(f"technique {technique.key} does not support model family {model_family.value}")
    if not technique.implemented:
        raise ValueError(f"technique {technique.key} is registered but not implemented yet")

    utterances: list[UtteranceReport] = []
    total_audio_seconds = 0.0
    total_elapsed_seconds = 0.0
    reference_texts: list[str] = []
    hypothesis_texts: list[str] = []
    runtime = load_onnx_model_runtime(
        model_path=model_path,
        precision=technique.precision,
        provider=provider,
        model_family=model_family,
    ).runtime

    for entry in manifest_entries:
        audio_seconds = probe_audio_duration_seconds(entry.audio_path)
        with materialize_input_for_family(input_path=entry.audio_path, model_family=model_family) as runtime_input_path:
            started = time.perf_counter()
            transcription = transcribe_with_runtime(
                input_path=str(runtime_input_path),
                runtime=runtime,
            )
            elapsed = time.perf_counter() - started
        total_audio_seconds += audio_seconds
        total_elapsed_seconds += elapsed
        normalized_reference = normalize_transcript(entry.transcript)
        normalized_hypothesis = normalize_transcript(transcription.text)
        reference_texts.append(entry.transcript)
        hypothesis_texts.append(transcription.text)
        utterances.append(
            UtteranceReport(
                utterance_id=entry.utterance_id,
                audio_path=str(entry.audio_path),
                audio_seconds=audio_seconds,
                elapsed_seconds=elapsed,
                real_time_factor=elapsed / audio_seconds,
                provider=transcription.provider,
                transcript=transcription.text,
                normalized_reference=normalized_reference,
                normalized_hypothesis=normalized_hypothesis,
                word_error_rate=word_error_rate(entry.transcript, transcription.text),
                character_error_rate=character_error_rate(entry.transcript, transcription.text),
            )
        )

    corpus_reference = " ".join(reference_texts)
    corpus_hypothesis = " ".join(hypothesis_texts)
    average_rtf = total_elapsed_seconds / total_audio_seconds if total_audio_seconds > 0 else float("inf")
    return TechniqueReport(
        technique=technique.key,
        label=technique.label,
        model_family=model_family.value,
        model_path=str(model_path),
        implemented=technique.implemented,
        complexity=technique.complexity,
        memory_reduction_fraction=technique.memory_reduction_fraction,
        total_audio_seconds=total_audio_seconds,
        total_elapsed_seconds=total_elapsed_seconds,
        corpus_word_error_rate=word_error_rate(corpus_reference, corpus_hypothesis),
        corpus_character_error_rate=character_error_rate(corpus_reference, corpus_hypothesis),
        average_real_time_factor=average_rtf,
        projected_rtf_by_target={
            target: project_rtf(baseline_rtf=average_rtf, scale_factor=scale_factor)
            for target, scale_factor in SBC_SINGLE_CORE_SCALE_FACTORS.items()
        },
        note=technique.note,
        utterances=utterances,
        environment=collect_environment_metadata(),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="JSONL manifest with audio_path/transcript entries")
    parser.add_argument("--model-path", type=Path, help="Local model runtime directory")
    parser.add_argument(
        "--model-family",
        choices=[family.value for family in ModelFamily],
        default=ModelFamily.parakeet.value,
        help="Model family to evaluate",
    )
    parser.add_argument(
        "--provider",
        choices=[provider.value for provider in Provider],
        default=Provider.cpu.value,
        help="Provider to request; CPU is the default research path",
    )
    parser.add_argument(
        "--technique",
        choices=sorted(TECHNIQUES.keys()),
        default="baseline-fp32",
        help="Technique to evaluate; this first scaffold implements only the baseline and Parakeet int8 proxy",
    )
    parser.add_argument(
        "--list-techniques",
        action="store_true",
        help="Print the known approximation registry and exit",
    )
    parser.add_argument(
        "--max-utterances",
        type=int,
        help="Optional deterministic prefix cap for bounded pilot runs",
    )
    parser.add_argument("--json-out", type=Path, help="Write a machine-readable JSON report")
    return parser


def _format_registry() -> str:
    rows = ["Known approximation techniques:"]
    for key in sorted(TECHNIQUES):
        spec = TECHNIQUES[key]
        families = ", ".join(family.value for family in spec.family_support)
        rows.append(
            "- "
            f"{spec.key}: implemented={str(spec.implemented).lower()} "
            f"complexity={spec.complexity} families=[{families}]"
        )
    return "\n".join(rows)


def _format_report(report: TechniqueReport) -> str:
    lines = [
        f"Technique: {report.technique} ({report.label})",
        f"Model family: {report.model_family}",
        f"Model path: {report.model_path}",
        f"Corpus WER: {report.corpus_word_error_rate:.6f}",
        f"Corpus CER: {report.corpus_character_error_rate:.6f}",
        f"Average RTF: {report.average_real_time_factor:.6f}",
        f"Audio seconds: {report.total_audio_seconds:.3f}",
        f"Elapsed seconds: {report.total_elapsed_seconds:.3f}",
        "Projected SBC RTF (estimate only):",
    ]
    for target, projected_rtf in report.projected_rtf_by_target.items():
        lines.append(f"  - {target}: {projected_rtf:.6f}")
    lines.append(f"Memory reduction fraction: {report.memory_reduction_fraction:.3f}")
    lines.append(f"Complexity: {report.complexity}")
    lines.append(f"Note: {report.note}")
    return "\n".join(lines)


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.list_techniques:
        print(_format_registry())
        return 0

    if args.manifest is None or args.model_path is None:
        parser.error("--manifest and --model-path are required unless --list-techniques is used")

    manifest_entries = load_manifest(args.manifest, max_utterances=args.max_utterances)
    technique = TECHNIQUES[args.technique]
    report = evaluate_technique(
        manifest_entries=manifest_entries,
        model_path=args.model_path,
        model_family=ModelFamily(args.model_family),
        provider=Provider(args.provider),
        technique=technique,
    )
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    print(_format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
