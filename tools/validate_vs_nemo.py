#!/usr/bin/env python3
"""Validate local ONNX Parakeet transcription against canonical NVIDIA NeMo."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import OnnxTranscription, transcribe_file
from parakeet_run.text_metrics import character_error_rate, word_error_rate

DEFAULT_NEMO_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
DEFAULT_AUDIO_PATH = Path(__file__).resolve().parents[1] / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav"


class NemoUnavailableError(RuntimeError):
    """Raised when the optional NeMo dependency is unavailable."""


def is_nemo_available() -> bool:
    """Return whether the NeMo ASR import path appears importable."""

    return importlib.util.find_spec("nemo") is not None


@dataclass(frozen=True)
class ModelPathMetadata:
    """Small model directory summary for parity diagnostics."""

    path: str
    exists: bool
    encoder_model_exists: bool
    decoder_joint_model_exists: bool
    vocab_exists: bool
    config_exists: bool

    @classmethod
    def from_path(cls, path: Path) -> ModelPathMetadata:
        return cls(
            path=str(path),
            exists=path.exists(),
            encoder_model_exists=(path / "encoder-model.onnx").exists(),
            decoder_joint_model_exists=(path / "decoder_joint-model.onnx").exists(),
            vocab_exists=(path / "vocab.txt").exists(),
            config_exists=(path / "config.json").exists(),
        )


@dataclass(frozen=True)
class NemoParityReport:
    """Result of one NeMo-vs-ONNX parity run."""

    audio_path: str
    nemo_model: str
    nemo_text: str
    onnx_text: str
    exact_match: bool
    normalized_wer: float
    normalized_cer: float
    selected_provider: str
    requested_provider: str
    available_providers: tuple[str, ...]
    model_path: ModelPathMetadata
    precision: str
    fallback_used: bool
    fallback_reason: str | None


def _extract_transcript_text(result: Any) -> str:
    """Extract text from NeMo transcribe output across supported return shapes."""

    if isinstance(result, str):
        return result
    if hasattr(result, "text"):
        text = result.text
        if isinstance(text, str):
            return text
    if isinstance(result, dict) and isinstance(result.get("text"), str):
        return result["text"]
    raise TypeError(f"could not extract transcript text from NeMo result of type {type(result).__name__}")


def transcribe_with_nemo(audio_path: Path, nemo_model: str = DEFAULT_NEMO_MODEL) -> str:
    """Transcribe one audio file with NVIDIA NeMo's canonical Parakeet model."""

    try:
        import nemo.collections.asr as nemo_asr  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on optional local install
        raise NemoUnavailableError(
            "NVIDIA NeMo ASR is not installed; run with uv, for example: "
            "uv run --with 'nemo_toolkit[asr]' tools/validate_vs_nemo.py"
        ) from exc

    model = nemo_asr.models.ASRModel.from_pretrained(nemo_model)
    result = model.transcribe([str(audio_path)])
    if isinstance(result, (list, tuple)):
        if len(result) != 1:
            raise RuntimeError(f"expected one NeMo transcription, got {len(result)}")
        result = result[0]
    return _extract_transcript_text(result)


def run_parity(
    *,
    audio_path: Path,
    onnx_model_path: Path,
    nemo_model: str = DEFAULT_NEMO_MODEL,
    provider: Provider = Provider.cpu,
    precision: Precision = Precision.fp32,
) -> NemoParityReport:
    """Run NeMo and local ONNX transcription for one fixture and return diagnostics."""

    nemo_text = transcribe_with_nemo(audio_path, nemo_model)
    onnx_result: OnnxTranscription = transcribe_file(
        input_path=str(audio_path),
        model_path=onnx_model_path,
        precision=precision,
        provider=provider,
    )

    return NemoParityReport(
        audio_path=str(audio_path),
        nemo_model=nemo_model,
        nemo_text=nemo_text,
        onnx_text=onnx_result.text,
        exact_match=nemo_text == onnx_result.text,
        normalized_wer=word_error_rate(nemo_text, onnx_result.text),
        normalized_cer=character_error_rate(nemo_text, onnx_result.text),
        selected_provider=onnx_result.provider,
        requested_provider=onnx_result.requested_provider.value,
        available_providers=onnx_result.available_providers,
        model_path=ModelPathMetadata.from_path(onnx_model_path),
        precision=precision.value,
        fallback_used=onnx_result.fallback_used,
        fallback_reason=onnx_result.fallback_reason,
    )


def format_parity_failure(report: NemoParityReport) -> str:
    """Format exact-match failure diagnostics for CLI and pytest output."""

    return "\n".join(
        [
            "NeMo/ONNX transcript parity failed",
            f"NeMo text: {report.nemo_text!r}",
            f"ONNX text: {report.onnx_text!r}",
            f"normalized WER: {report.normalized_wer:.6f}",
            f"normalized CER: {report.normalized_cer:.6f}",
            f"selected provider: {report.selected_provider}",
            f"requested provider: {report.requested_provider}",
            f"available providers: {', '.join(report.available_providers)}",
            f"precision: {report.precision}",
            f"fallback used: {report.fallback_used}",
            f"fallback reason: {report.fallback_reason}",
            f"audio path: {report.audio_path}",
            f"NeMo model: {report.nemo_model}",
            f"model path metadata: {json.dumps(asdict(report.model_path), sort_keys=True)}",
        ]
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audio-path",
        type=Path,
        default=Path(os.environ.get("PARAKEET_TEST_AUDIO_PATH", DEFAULT_AUDIO_PATH)),
        help="audio fixture to transcribe; defaults to PARAKEET_TEST_AUDIO_PATH or the committed LibriSpeech fixture",
    )
    parser.add_argument(
        "--onnx-model-path",
        type=Path,
        default=Path(os.environ["PARAKEET_TEST_MODEL_PATH"]) if os.environ.get("PARAKEET_TEST_MODEL_PATH") else None,
        help="local ONNX Parakeet export; defaults to PARAKEET_TEST_MODEL_PATH",
    )
    parser.add_argument("--nemo-model", default=DEFAULT_NEMO_MODEL, help="canonical NeMo model name")
    parser.add_argument("--provider", choices=[Provider.cpu.value], default=Provider.cpu.value)
    parser.add_argument("--precision", choices=[Precision.fp32.value], default=Precision.fp32.value)
    parser.add_argument("--json", action="store_true", help="print the full parity report as JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.onnx_model_path is None:
        print("set PARAKEET_TEST_MODEL_PATH or pass --onnx-model-path", file=sys.stderr)
        return 2
    if not args.audio_path.exists():
        print(f"audio fixture does not exist: {args.audio_path}", file=sys.stderr)
        return 2

    try:
        report = run_parity(
            audio_path=args.audio_path,
            onnx_model_path=args.onnx_model_path,
            nemo_model=args.nemo_model,
            provider=Provider(args.provider),
            precision=Precision(args.precision),
        )
    except NemoUnavailableError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(asdict(report), indent=2, sort_keys=True))
    elif report.exact_match:
        print(f"exact transcript parity passed: {report.onnx_text}")

    if not report.exact_match:
        print(format_parity_failure(report), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
