from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = REPO_ROOT / "tools" / "prepare_librispeech_dev_clean.py"
SPEC = importlib.util.spec_from_file_location("prepare_librispeech_dev_clean", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
prepare_librispeech_dev_clean = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prepare_librispeech_dev_clean
SPEC.loader.exec_module(prepare_librispeech_dev_clean)


def _make_chapter(root: Path, speaker: str, chapter: str, utterance_ids: list[str]) -> None:
    chapter_dir = root / speaker / chapter
    chapter_dir.mkdir(parents=True, exist_ok=True)
    transcript_lines = []
    for utterance_id in utterance_ids:
        (chapter_dir / f"{utterance_id}.flac").write_bytes(b"fake")
        transcript_lines.append(f"{utterance_id} transcript for {utterance_id}")
    (chapter_dir / f"{speaker}-{chapter}.trans.txt").write_text("\n".join(transcript_lines) + "\n", encoding="utf-8")


def test_load_transcripts_reads_entries_and_metadata(tmp_path: Path) -> None:
    source = tmp_path / "LibriSpeech" / "dev-clean"
    _make_chapter(source, "1", "10", ["1-10-0001", "1-10-0002"])

    entries = prepare_librispeech_dev_clean.load_transcripts(source)

    assert [entry.utterance_id for entry in entries] == ["1-10-0001", "1-10-0002"]
    assert entries[0].speaker_id == "1"
    assert entries[0].chapter_id == "10"
    assert entries[0].audio_path.name == "1-10-0001.flac"


def test_build_chapter_stratified_sample_spreads_across_chapters(tmp_path: Path) -> None:
    source = tmp_path / "LibriSpeech" / "dev-clean"
    _make_chapter(source, "1", "10", ["1-10-0001", "1-10-0002"])
    _make_chapter(source, "2", "20", ["2-20-0001", "2-20-0002"])
    _make_chapter(source, "3", "30", ["3-30-0001"])
    entries = prepare_librispeech_dev_clean.load_transcripts(source)

    sample = prepare_librispeech_dev_clean.build_chapter_stratified_sample(entries, sample_size=4)

    assert [row["utterance_id"] for row in sample] == [
        "1-10-0001",
        "2-20-0001",
        "3-30-0001",
        "1-10-0002",
    ]


def test_write_manifest_emits_jsonl(tmp_path: Path) -> None:
    output = tmp_path / "manifest.jsonl"
    rows = [{"utterance_id": "abc", "audio_path": "/tmp/a.flac", "transcript": "hello"}]

    prepare_librispeech_dev_clean.write_manifest(rows, output)

    payload = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert payload == rows
