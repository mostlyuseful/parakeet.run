from __future__ import annotations

import json
from pathlib import Path

from parakeet_run.vulkan_residency_trace import (
    load_residency_trace_events,
    residency_trace_report_to_markdown,
    summarize_residency_trace,
)


def test_residency_trace_matches_consumers_to_matmul_outputs(tmp_path: Path) -> None:
    log = tmp_path / "trace.jsonl"
    log.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "op": "MatMul",
                        "input0": 10,
                        "input1": 20,
                        "output": 30,
                        "input0_elements": 8,
                        "input1_elements": 8,
                        "output_elements": 16,
                        "cache_replaced": True,
                    }
                ),
                json.dumps(
                    {
                        "op": "Mul",
                        "input0": 30,
                        "input1": 40,
                        "output": 50,
                        "input0_elements": 16,
                        "input1_elements": 16,
                        "output_elements": 16,
                        "host_glue": True,
                        "resident_input": True,
                        "deferred_wait": True,
                        "materialization_reason": "host_fallback_consumer_boundary",
                        "output_layout": "linear",
                        "output_shape": [1, 16],
                        "cache_invalidated": True,
                        "cache_invalidation_reason": "host_fallback_consumer_boundary",
                    }
                ),
                json.dumps(
                    {
                        "op": "Reshape",
                        "input0": 30,
                        "input1": 0,
                        "output": 60,
                        "input0_elements": 16,
                        "input1_elements": 0,
                        "output_elements": 16,
                        "host_copy": True,
                        "resident_input": True,
                        "materialization_reason": "reshape_cpu_boundary_copy",
                        "output_layout": "reshape-alias",
                        "output_shape": [1, 4, 4],
                        "cache_invalidated": True,
                        "cache_invalidation_reason": "reshape_cpu_boundary_copy",
                    }
                ),
                json.dumps(
                    {
                        "op": "Reshape",
                        "input0": 31,
                        "input1": 0,
                        "output": 61,
                        "input0_elements": 16,
                        "input1_elements": 0,
                        "output_elements": 16,
                        "host_copy": False,
                    }
                ),
            ]
        )
        + "\n"
    )

    report = summarize_residency_trace(load_residency_trace_events(log))

    assert report["event_count"] == 4
    assert report["matmul_output_events"] == 1
    assert report["matmul_output_event_bytes"] == 64
    assert report["unique_matmul_output_addresses"] == 1
    assert report["consumer_match_edges"] == 2
    assert report["consumer_matches"] == {"Mul": 1, "Reshape": 1}
    assert report["host_glue_counts"] == {"Mul": 1}
    assert report["host_copy_counts"] == {"Reshape": 1}
    assert report["resident_propagation_counts"] == {"Reshape": 1}
    assert report["resident_input_counts"] == {"Mul": 1, "Reshape": 1}
    assert report["deferred_wait_counts"] == {"Mul": 1}
    assert report["materialization_reason_counts"] == {
        "host_fallback_consumer_boundary": 1,
        "reshape_cpu_boundary_copy": 1,
    }
    assert report["cache_invalidation_counts"] == {"Mul": 1, "Reshape": 1}
    assert report["cache_invalidation_reason_counts"] == {
        "host_fallback_consumer_boundary": 1,
        "reshape_cpu_boundary_copy": 1,
    }
    assert report["cache_replaced_counts"] == {"MatMul": 1}
    assert report["layout_counts"] == {"linear": 1, "reshape-alias": 1}


def test_residency_trace_markdown_includes_interpretation() -> None:
    markdown = residency_trace_report_to_markdown(
        {
            "event_count": 1,
            "matmul_output_events": 1,
            "matmul_output_event_bytes": 4,
            "unique_matmul_output_addresses": 1,
            "consumer_match_edges": 0,
            "op_counts": {"MatMul": 1},
            "host_glue_counts": {},
            "host_copy_counts": {},
            "resident_propagation_counts": {},
            "resident_input_counts": {},
            "deferred_wait_counts": {},
            "materialization_reason_counts": {},
            "cache_invalidation_counts": {},
            "cache_invalidation_reason_counts": {},
            "cache_replaced_counts": {},
            "layout_counts": {},
            "consumer_matches": {},
            "interpretation": {
                "matched_consumer_input": "matched input note",
                "next_residency_step": "next step note",
            },
        }
    )

    assert "Vulkan residency trace report" in markdown
    assert "MatMul" in markdown
    assert "resident/device propagation" in markdown
    assert "resident input" in markdown
    assert "cache invalidated" in markdown
    assert "cache invalidation reasons" in markdown
    assert "materialization reasons" in markdown
    assert "matched input note" in markdown
