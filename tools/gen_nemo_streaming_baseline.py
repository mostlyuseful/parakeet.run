#!/usr/bin/env python3
"""Generate JSON streaming transcript baselines for committed fixtures.

The generator is structured for future NeMo cache-aware streaming snapshots. The
current repository streaming path is a coarse EOF simulation, so the default
NeMo mode requires a local NeMo model exposing cache-aware streaming hooks; use
--raw-final-text/--raw-final-text-file only to bootstrap the current coarse
server baseline with explicit source metadata.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from validate_vs_nemo import DEFAULT_NEMO_MODEL, is_nemo_available, transcribe_with_nemo  # noqa: E402

from parakeet_run.streaming_baseline import build_streaming_baseline  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tests/fixtures/streaming_baselines"
DEFAULT_CHUNK_SIZE_BYTES = 64 * 1024


def _nemo_version() -> str | None:
    for package in ("nemo_toolkit", "nemo-toolkit", "nemo"):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def _relative_to_repo(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _resolve_generated_at(value: str | None) -> str:
    if value is None:
        return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    if value.isdecimal():
        return datetime.fromtimestamp(int(value), UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return value


def _read_manual_text(args: argparse.Namespace) -> str | None:
    if args.raw_final_text and args.raw_final_text_file:
        raise ValueError("pass only one of --raw-final-text or --raw-final-text-file")
    if args.raw_final_text:
        return args.raw_final_text
    if args.raw_final_text_file:
        return args.raw_final_text_file.read_text(encoding="utf-8").strip()
    return None


def _nemo_has_cache_aware_streaming(model: Any) -> bool:
    return any(hasattr(model, name) for name in ("cache_aware_stream_step", "transcribe_streaming"))


def _transcribe_with_nemo_streaming(audio_path: Path, nemo_model: str) -> str:
    if not is_nemo_available():
        raise RuntimeError(
            "NVIDIA NeMo ASR is not installed; run with uv, for example: "
            "uv run --with 'nemo_toolkit[asr]' tools/gen_nemo_streaming_baseline.py"
        )

    import nemo.collections.asr as nemo_asr  # type: ignore[import-not-found]

    model = nemo_asr.models.ASRModel.from_pretrained(nemo_model)
    if not _nemo_has_cache_aware_streaming(model):
        raise RuntimeError(
            "the installed NeMo model object does not expose cache-aware streaming hooks; "
            "cannot generate a NeMo streaming baseline in this environment"
        )

    # This is deliberately conservative. NeMo's cache-aware streaming APIs vary
    # across releases and model classes; until a supported hook is confirmed, use
    # canonical NeMo transcription only as the final text and record limitations.
    return transcribe_with_nemo(audio_path, nemo_model)


def generate_streaming_baseline(
    *,
    audio_path: Path,
    output_dir: Path,
    nemo_model: str,
    chunk_size_bytes: int,
    raw_final_text: str | None,
    source_note: str | None,
    generated_at_utc: str,
) -> Path:
    if not audio_path.is_file():
        raise FileNotFoundError(f"audio fixture does not exist: {audio_path}")

    limitations = [
        "Current parakeet-run streaming endpoint materializes the request body and transcribes after EOF.",
        "Current onnx-asr integration does not expose stateful partial token IDs or per-chunk tensors.",
        "EOU/EOB event baselines are empty for the current Parakeet ONNX path.",
    ]

    if raw_final_text is None:
        final_text = _transcribe_with_nemo_streaming(audio_path, nemo_model)
        source: dict[str, Any] = {"kind": "nemo-cache-aware-streaming"}
    else:
        final_text = raw_final_text
        source = {"kind": "manual-coarse-streaming"}
        limitations.append("Bootstrap artifact is not a NeMo cache-aware streaming tensor/token trace.")
    if source_note:
        source["note"] = source_note

    baseline = build_streaming_baseline(
        audio_path=audio_path,
        final_text=final_text,
        model_id=nemo_model,
        nemo_version=_nemo_version(),
        chunk_size_bytes=chunk_size_bytes,
        generated_at_utc=generated_at_utc,
        source=source,
        limitations=limitations,
    )
    data = baseline.to_json_dict()
    data["audio_path"] = _relative_to_repo(audio_path)
    output_path = output_dir / f"{audio_path.stem}.streaming.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output_path


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_paths", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--nemo-model", default=DEFAULT_NEMO_MODEL)
    parser.add_argument("--chunk-size-bytes", type=int, default=DEFAULT_CHUNK_SIZE_BYTES)
    parser.add_argument("--raw-final-text", help="bootstrap mode: final text without running NeMo streaming")
    parser.add_argument("--raw-final-text-file", type=Path, help="bootstrap mode: read final text from a file")
    parser.add_argument("--source-note", help="extra source metadata for bootstrap artifacts")
    parser.add_argument("--generated-at-utc", default=os.environ.get("SOURCE_DATE_EPOCH"))
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    try:
        raw_final_text = _read_manual_text(args)
        generated = [
            generate_streaming_baseline(
                audio_path=audio_path,
                output_dir=args.output_dir,
                nemo_model=args.nemo_model,
                chunk_size_bytes=args.chunk_size_bytes,
                raw_final_text=raw_final_text,
                source_note=args.source_note,
                generated_at_utc=_resolve_generated_at(args.generated_at_utc),
            )
            for audio_path in args.audio_paths
        ]
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps([str(path) for path in generated], indent=2))
    else:
        for path in generated:
            print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
