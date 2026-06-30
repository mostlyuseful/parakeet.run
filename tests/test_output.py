from __future__ import annotations

import json

from parakeet_run.output import make_output_payload, write_json_outputs


def test_make_output_payload_uses_stable_results_schema() -> None:
    results = [{"input": "a.wav", "text": "hello"}]

    assert make_output_payload(results) == {"results": results}


def test_write_json_outputs_handles_stdin_and_duplicate_stems(tmp_path) -> None:
    results = [
        {"input": "one/same.wav", "text": "one"},
        {"input": "two/same.wav", "text": "two"},
        {"input": "-", "text": "stdin"},
    ]

    written = write_json_outputs(results, tmp_path)

    assert [path.name for path in written] == ["same.json", "same-2.json", "stdin.json"]
    assert json.loads((tmp_path / "same.json").read_text(encoding="utf-8")) == results[0]
    assert json.loads((tmp_path / "same-2.json").read_text(encoding="utf-8")) == results[1]
    assert json.loads((tmp_path / "stdin.json").read_text(encoding="utf-8")) == results[2]
