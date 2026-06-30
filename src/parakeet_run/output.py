"""Output helpers for batch transcription results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def make_output_payload(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the stable batch JSON payload."""

    return {"results": results}


def write_json_outputs(results: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    """Write one JSON result file per input and return written paths."""

    out_dir.mkdir(parents=True, exist_ok=True)
    used_names: dict[str, int] = {}
    written: list[Path] = []

    for result in results:
        input_ref = str(result["input"])
        if input_ref == "-":
            stem = "stdin"
        else:
            stem = Path(input_ref).stem or "transcript"

        count = used_names.get(stem, 0)
        used_names[stem] = count + 1
        filename = f"{stem}.json" if count == 0 else f"{stem}-{count + 1}.json"
        output_path = out_dir / filename
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        written.append(output_path)

    return written
