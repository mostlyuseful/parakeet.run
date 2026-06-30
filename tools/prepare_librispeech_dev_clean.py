#!/usr/bin/env python3
"""Download/extract LibriSpeech dev-clean and emit a benchmark manifest.

The tool supports both:
- the full dev-clean manifest
- a deterministic chapter-stratified sample manifest for faster local sweeps
"""

from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Final

LIBRISPEECH_DEV_CLEAN_URL: Final[str] = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
DEFAULT_DOWNLOAD_DIR: Final[Path] = Path(".tmp/librispeech-downloads")
DEFAULT_EXTRACT_DIR: Final[Path] = Path(".tmp/librispeech/dev-clean")
DEFAULT_MANIFEST_PATH: Final[Path] = Path(".tmp/librispeech/dev-clean-manifest.jsonl")
DEFAULT_SAMPLE_MANIFEST_PATH: Final[Path] = Path(".tmp/librispeech/dev-clean-sample128-manifest.jsonl")
DEFAULT_SAMPLE_SIZE: Final[int] = 128


@dataclass(frozen=True)
class TranscriptEntry:
    utterance_id: str
    transcript: str
    speaker_id: str
    chapter_id: str
    audio_path: Path


def _download_archive(*, url: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path
    urllib.request.urlretrieve(url, output_path)
    return output_path


def _extract_archive(*, archive_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_dir = extract_dir / "LibriSpeech"
    marker = root_dir / "dev-clean"
    if marker.exists():
        return marker
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(extract_dir)
    if not marker.exists():
        raise FileNotFoundError(f"expected extracted LibriSpeech dev-clean at {marker}")
    return marker


def _iter_transcript_files(source_dir: Path):
    yield from sorted(source_dir.rglob("*.trans.txt"))


def load_transcripts(source_dir: Path) -> list[TranscriptEntry]:
    entries: list[TranscriptEntry] = []
    for transcript_file in _iter_transcript_files(source_dir):
        chapter_dir = transcript_file.parent
        chapter_id = chapter_dir.name
        speaker_id = chapter_dir.parent.name
        for raw_line in transcript_file.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            utterance_id, transcript = raw_line.split(" ", 1)
            audio_path = chapter_dir / f"{utterance_id}.flac"
            if not audio_path.exists():
                raise FileNotFoundError(f"missing LibriSpeech audio file for {utterance_id}: {audio_path}")
            entries.append(
                TranscriptEntry(
                    utterance_id=utterance_id,
                    transcript=transcript.strip(),
                    speaker_id=speaker_id,
                    chapter_id=chapter_id,
                    audio_path=audio_path,
                )
            )
    if not entries:
        raise ValueError(f"no LibriSpeech transcript entries found under {source_dir}")
    return entries


def build_full_manifest(entries: list[TranscriptEntry]) -> list[dict[str, str]]:
    return [
        {
            "utterance_id": entry.utterance_id,
            "speaker_id": entry.speaker_id,
            "chapter_id": entry.chapter_id,
            "audio_path": str(entry.audio_path.resolve()),
            "transcript": entry.transcript,
        }
        for entry in entries
    ]


def build_chapter_stratified_sample(entries: list[TranscriptEntry], *, sample_size: int) -> list[dict[str, str]]:
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")
    grouped: dict[tuple[str, str], list[TranscriptEntry]] = defaultdict(list)
    for entry in entries:
        grouped[(entry.speaker_id, entry.chapter_id)].append(entry)
    for key in grouped:
        grouped[key].sort(key=lambda item: item.utterance_id)

    chapter_keys = sorted(grouped)
    selected: list[TranscriptEntry] = []
    chapter_index = 0
    while len(selected) < sample_size:
        progressed = False
        for chapter_key in chapter_keys:
            chapter_entries = grouped[chapter_key]
            if chapter_index < len(chapter_entries):
                selected.append(chapter_entries[chapter_index])
                progressed = True
                if len(selected) >= sample_size:
                    break
        if not progressed:
            break
        chapter_index += 1

    return build_full_manifest(selected)


def write_manifest(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
    output_path.write_text(content, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Existing extracted LibriSpeech dev-clean directory")
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=DEFAULT_DOWNLOAD_DIR,
        help=f"Archive download directory (default: {DEFAULT_DOWNLOAD_DIR})",
    )
    parser.add_argument(
        "--extract-dir",
        type=Path,
        default=DEFAULT_EXTRACT_DIR,
        help=f"Extraction directory root (default: {DEFAULT_EXTRACT_DIR})",
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Full-manifest output path (default: {DEFAULT_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--output-sample-manifest",
        type=Path,
        default=DEFAULT_SAMPLE_MANIFEST_PATH,
        help=f"Sample-manifest output path (default: {DEFAULT_SAMPLE_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help=f"Deterministic chapter-stratified sample size (default: {DEFAULT_SAMPLE_SIZE})",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Require --source-dir and skip archive download/extraction",
    )
    return parser


def _resolve_source_dir(args: argparse.Namespace) -> Path:
    if args.source_dir is not None:
        return args.source_dir
    if args.skip_download:
        raise ValueError("--skip-download requires --source-dir")
    archive_path = _download_archive(url=LIBRISPEECH_DEV_CLEAN_URL, output_path=args.download_dir / "dev-clean.tar.gz")
    return _extract_archive(archive_path=archive_path, extract_dir=args.extract_dir)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    source_dir = _resolve_source_dir(args)
    entries = load_transcripts(source_dir)
    full_manifest = build_full_manifest(entries)
    sample_manifest = build_chapter_stratified_sample(entries, sample_size=args.sample_size)
    write_manifest(full_manifest, args.output_manifest)
    write_manifest(sample_manifest, args.output_sample_manifest)
    print(f"source_dir={source_dir}")
    print(f"full_entries={len(full_manifest)} manifest={args.output_manifest}")
    print(
        f"sample_entries={len(sample_manifest)} sample_size={args.sample_size} manifest={args.output_sample_manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
