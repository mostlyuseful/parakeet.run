from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "audit_nemotron_ggml_lowering.py"
SPEC = importlib.util.spec_from_file_location("audit_nemotron_ggml_lowering", TOOL_PATH)
audit_nemotron_ggml_lowering = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit_nemotron_ggml_lowering
assert SPEC.loader is not None
SPEC.loader.exec_module(audit_nemotron_ggml_lowering)


def test_compare_handles_float_and_int_tensors() -> None:
    rows = audit_nemotron_ggml_lowering._compare(
        {
            "f": np.array([[1.0, 3.0]], dtype=np.float32),
            "i": np.array([2, 5], dtype=np.int64),
        },
        {
            "f": np.array([[1.5, 1.0]], dtype=np.float32),
            "i": np.array([1, 5], dtype=np.int64),
        },
    )
    by_name = {row.name: row for row in rows}
    assert by_name["f"].max_abs_error == 2.0
    assert by_name["i"].max_abs_error == 1.0
    assert by_name["i"].max_rel_error == 0.0


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_NEMOTRON_RUNTIME_DIR"),
    reason="set PARAKEET_TEST_NEMOTRON_RUNTIME_DIR to run real lowered-vs-plain Nemotron chunk audit",
)
def test_real_chunk_audit_reports_lowered_equals_plain(tmp_path: Path) -> None:
    runtime_dir = Path(os.environ["PARAKEET_TEST_NEMOTRON_RUNTIME_DIR"])
    report_path = tmp_path / "audit-report.json"

    rc = audit_nemotron_ggml_lowering.main(
        [
            "--runtime-dir",
            str(runtime_dir),
            "--audio-path",
            str(Path(__file__).resolve().parent / "fixtures" / "librispeech_dummy_1272-128104-0000.wav"),
            "--chunk-index",
            "0",
            "--work-dir",
            str(tmp_path / "work"),
            "--output-json",
            str(report_path),
        ]
    )

    assert rc == 0
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["plain_run"]["parity_status"] == "passed"
    assert payload["lowered_run"]["parity_status"] == "passed"
    assert payload["lowered_vs_plain"] is not None
    assert all(row["max_abs_error"] == 0.0 for row in payload["lowered_vs_plain"])
