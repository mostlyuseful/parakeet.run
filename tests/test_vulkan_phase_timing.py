from __future__ import annotations

import json
from pathlib import Path

from parakeet_run.vulkan_phase_timing import (
    aggregate_phase_events,
    load_phase_events,
    phase_report_to_markdown,
)


def test_load_and_aggregate_phase_events(tmp_path: Path) -> None:
    log = tmp_path / "phases.jsonl"
    log.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "op": "MatMul",
                        "provider": "VulkanExecutionProvider",
                        "elements": 8,
                        "input_bytes": 32,
                        "output_bytes": 16,
                        "lhs_input_bytes": 12,
                        "rhs_input_bytes": 20,
                        "rhs_upload_bytes": 0,
                        "buffer_us": 1,
                        "upload_us": 2,
                        "lhs_upload_us": 2,
                        "rhs_upload_us": 0,
                        "setup_us": 3,
                        "submit_wait_us": 10,
                        "download_us": 4,
                        "total_us": 20,
                        "rhs_upload_skipped": True,
                    }
                ),
                json.dumps(
                    {
                        "op": "MatMul",
                        "elements": 8,
                        "input_bytes": 64,
                        "output_bytes": 16,
                        "lhs_input_bytes": 24,
                        "rhs_input_bytes": 40,
                        "rhs_upload_bytes": 40,
                        "buffer_us": 2,
                        "upload_us": 4,
                        "lhs_upload_us": 1,
                        "rhs_upload_us": 3,
                        "setup_us": 6,
                        "submit_wait_us": 20,
                        "download_us": 8,
                        "total_us": 40,
                    }
                ),
                json.dumps(
                    {
                        "op": "Add",
                        "elements": 4,
                        "input_bytes": 32,
                        "output_bytes": 16,
                        "buffer_us": 1,
                        "upload_us": 5,
                        "setup_us": 2,
                        "submit_wait_us": 3,
                        "download_us": 1,
                        "total_us": 12,
                    }
                ),
            ]
        )
        + "\n"
    )

    report = aggregate_phase_events(load_phase_events(log))

    assert report["event_count"] == 3
    assert report["ops"]["MatMul"]["count"] == 2
    assert report["ops"]["MatMul"]["phase_totals_us"]["submit_wait_us"] == 30
    assert report["ops"]["MatMul"]["upload_detail_totals_us"] == {"lhs_upload_us": 3, "rhs_upload_us": 3}
    assert report["ops"]["MatMul"]["lhs_input_bytes"] == 36
    assert report["ops"]["MatMul"]["rhs_upload_bytes"] == 40
    assert report["ops"]["MatMul"]["largest_phase"] == "submit_wait_us"
    assert report["ops"]["MatMul"]["rhs_upload_skipped_count"] == 1
    assert report["ops"]["Add"]["largest_phase"] == "upload_us"


def test_phase_report_to_markdown_includes_ops() -> None:
    markdown = phase_report_to_markdown(
        {
            "event_count": 1,
            "ops": {
                "Mul": {
                    "count": 1,
                    "total_us": 42,
                    "avg_total_us": 42.0,
                    "largest_phase": "upload_us",
                    "phase_totals_us": {
                        "buffer_us": 1,
                        "upload_us": 20,
                        "setup_us": 2,
                        "submit_wait_us": 3,
                        "download_us": 4,
                    },
                }
            },
        }
    )

    assert "Vulkan kernel phase-timing report" in markdown
    assert "Mul" in markdown
    assert "upload_us" in markdown
    assert "lhs upload ms" in markdown
