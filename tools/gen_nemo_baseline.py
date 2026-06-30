#!/usr/bin/env python3
"""Generate lightweight JSON NeMo transcript baselines for ASR fixtures."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from validate_vs_nemo import DEFAULT_NEMO_MODEL, NemoUnavailableError, transcribe_with_nemo

from parakeet_run.nemo_baseline import (
    BASELINE_SCHEMA_VERSION,
    NemoBaseline,
    sha256_file,
    write_baseline,
)
from parakeet_run.text_metrics import normalize_transcript

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tests/fixtures/nemo_baselines"


def _nemo_version() -> str | None:
    for package in ("nemo_toolkit", "nemo-toolkit", "nemo"):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _default_audio_id(audio_path: Path) -> str:
    return audio_path.stem


def _relative_to_repo(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _read_manual_transcript(args: argparse.Namespace) -> str | None:
    if args.raw_transcript and args.raw_transcript_file:
        raise ValueError("pass only one of --raw-transcript or --raw-transcript-file")
    if args.raw_transcript:
        return args.raw_transcript
    if args.raw_transcript_file:
        return args.raw_transcript_file.read_text(encoding="utf-8").strip()
    return None


def build_baseline(
    *,
    audio_path: Path,
    raw_transcript: str,
    nemo_model_id: str,
    decoder: str,
    head: str,
    source_kind: str,
    source_note: str | None,
    generated_at_utc: str | None,
) -> NemoBaseline:
    """Build one baseline record from an already generated transcript."""

    source: dict[str, str] = {"kind": source_kind}
    if source_note:
        source["note"] = source_note

    return NemoBaseline(
        schema_version=BASELINE_SCHEMA_VERSION,
        nemo_model_id=nemo_model_id,
        nemo_version=_nemo_version(),
        decoder=decoder,
        head=head,
        audio_id=_default_audio_id(audio_path),
        audio_path=_relative_to_repo(audio_path),
        audio_sha256=sha256_file(audio_path),
        raw_transcript=raw_transcript,
        normalized_transcript=normalize_transcript(raw_transcript),
        generated_at_utc=generated_at_utc,
        source=source,
    )


def generate_baseline(
    *,
    audio_path: Path,
    output_dir: Path,
    nemo_model_id: str,
    decoder: str,
    head: str,
    raw_transcript: str | None,
    source_note: str | None,
    generated_at_utc: str | None,
) -> Path:
    """Generate and write one fixture baseline."""

    if not audio_path.is_file():
        raise FileNotFoundError(f"audio fixture does not exist: {audio_path}")

    if raw_transcript is None:
        transcript = transcribe_with_nemo(audio_path, nemo_model_id)
        source_kind = "nemo"
    else:
        transcript = raw_transcript
        source_kind = "manual-transcript"

    baseline = build_baseline(
        audio_path=audio_path,
        raw_transcript=transcript,
        nemo_model_id=nemo_model_id,
        decoder=decoder,
        head=head,
        source_kind=source_kind,
        source_note=source_note,
        generated_at_utc=generated_at_utc,
    )
    output_path = output_dir / f"{baseline.audio_id}.json"
    write_baseline(output_path, baseline)
    return output_path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio_paths",
        nargs="+",
        type=Path,
        help="audio fixture(s) to transcribe with NeMo and write as JSON baselines",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--nemo-model", default=DEFAULT_NEMO_MODEL)
    parser.add_argument("--decoder", default="tdt")
    parser.add_argument("--head", default="tdt")
    parser.add_argument(
        "--raw-transcript",
        help="advanced/bootstrap mode: write this transcript instead of running NeMo; use only with source metadata",
    )
    parser.add_argument(
        "--raw-transcript-file",
        type=Path,
        help="advanced/bootstrap mode: read transcript from this file instead of running NeMo",
    )
    parser.add_argument(
        "--source-note",
        help="extra source metadata for manually supplied transcript artifacts",
    )
    parser.add_argument(
        "--generated-at-utc",
        default=os.environ.get("SOURCE_DATE_EPOCH"),
        help=(
            "generation timestamp. Defaults to current UTC time; if SOURCE_DATE_EPOCH is set, "
            "it is interpreted as Unix seconds"
        ),
    )
    parser.add_argument("--json", action="store_true", help="print generated artifact paths as JSON")
    return parser.parse_args(argv)


def _resolve_generated_at(value: str | None) -> str:
    if value is None:
        return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    if value.isdecimal():
        return datetime.fromtimestamp(int(value), UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return value


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    try:
        raw_transcript = _read_manual_transcript(args)
        generated_paths = [
            generate_baseline(
                audio_path=audio_path,
                output_dir=args.output_dir,
                nemo_model_id=args.nemo_model,
                decoder=args.decoder,
                head=args.head,
                raw_transcript=raw_transcript,
                source_note=args.source_note,
                generated_at_utc=_resolve_generated_at(args.generated_at_utc),
            )
            for audio_path in args.audio_paths
        ]
    except (FileNotFoundError, ValueError, NemoUnavailableError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps([str(path) for path in generated_paths], indent=2))
    else:
        for path in generated_paths:
            print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
