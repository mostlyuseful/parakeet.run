#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "datasets",
#   "soundfile",
# ]
# ///
"""Fetch one public LibriSpeech-derived ASR benchmark fixture as WAV.

Source dataset: https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy
It is a small public dummy subset derived from LibriSpeech validation audio.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import soundfile as sf
from datasets import Audio, load_dataset

DATASET_NAME = "hf-internal-testing/librispeech_asr_dummy"
DATASET_CONFIG = "clean"
DEFAULT_SAMPLE_ID = "1272-128104-0000"
DEFAULT_OUTPUT = Path(f"tests/fixtures/librispeech_dummy_{DEFAULT_SAMPLE_ID}.wav")


def _default_output_for_sample(sample_id: str) -> Path:
    return Path(f"tests/fixtures/librispeech_dummy_{sample_id}.wav")


def _load_dataset():
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split="validation")
    return dataset.cast_column("audio", Audio(decode=False))


def _find_row(dataset, *, sample_id: str | None, index: int | None):
    if sample_id is not None and index is not None:
        raise SystemExit("choose either --id or --index, not both")

    if index is not None:
        return dataset[index]

    wanted_id = sample_id or DEFAULT_SAMPLE_ID
    for row in dataset:
        if row["id"] == wanted_id:
            return row
    raise SystemExit(f"sample id not found in validation split: {wanted_id}")


def _duration_seconds(samples, sample_rate: int) -> float:
    if sample_rate <= 0:
        return 0.0
    return float(len(samples)) / float(sample_rate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", dest="sample_id", help="dataset sample id, e.g. 1272-128104-0004")
    parser.add_argument("--index", type=int, help="validation-split row index")
    parser.add_argument(
        "--output", type=Path, help="output WAV path; defaults to tests/fixtures/librispeech_dummy_<id>.wav"
    )
    parser.add_argument("--print-duration", action="store_true", help="also print duration in seconds")
    args = parser.parse_args()

    dataset = _load_dataset()
    row = _find_row(dataset, sample_id=args.sample_id, index=args.index)
    output_path = args.output or _default_output_for_sample(row["id"])

    audio_bytes = row["audio"]["bytes"]
    samples, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, samples, sample_rate, subtype="PCM_16")

    transcript_path = output_path.with_suffix(".txt")
    transcript_path.write_text(row["text"] + "\n", encoding="utf-8")

    print(output_path)
    print(transcript_path)
    print(row["id"])
    print(row["text"])
    if args.print_duration:
        print(f"duration_seconds={_duration_seconds(samples, sample_rate):.3f}")


if __name__ == "__main__":
    main()
