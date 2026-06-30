from __future__ import annotations

from parakeet_run.vulkan_command_batching import (
    CommandBatchingEdge,
    command_batching_report_to_markdown,
    summarize_command_batching_plan,
)


def test_summarize_command_batching_plan_flags_submit_wait_but_no_safe_region() -> None:
    edges = [
        CommandBatchingEdge("mm0", "MatMul", "mul0", "Mul", "x", False, "host glue"),
        CommandBatchingEdge("mm1", "MatMul", "reshape0", "Reshape", "y", False, "host glue"),
        CommandBatchingEdge("mm2", "MatMul", "sigmoid0", "Sigmoid", "z", False, "cpu"),
    ]
    phase_report = {
        "ops": {
            "MatMul": {"total_us": 1000, "phase_totals_us": {"submit_wait_us": 250}},
            "MatMulDeferredWait": {"total_us": 200, "phase_totals_us": {"submit_wait_us": 200}},
        }
    }

    report = summarize_command_batching_plan(edges, phase_report)

    assert report["total_projection_edges"] == 3
    assert report["batchable_now_edges"] == 0
    assert report["safe_adjacent_command_region_found"] is False
    assert report["vulkan_host_glue_edges"] == 2
    assert report["cpu_boundary_edges"] == 1
    assert report["phase_estimate_us"]["timed_command_submit_wait_us"] == 250
    assert report["phase_estimate_us"]["deferred_wait_us"] == 200
    assert report["phase_estimate_us"]["combined_wait_share"] == 0.375


def test_summarize_command_batching_plan_detects_direct_command_chain() -> None:
    report = summarize_command_batching_plan(
        [
            CommandBatchingEdge(
                "mm0",
                "MatMul",
                "attn0",
                "VulkanProjectionAttentionMatMul",
                "x",
                True,
                "command",
            )
        ],
        {
            "ops": {
                "MatMul": {"total_us": 100, "phase_totals_us": {"submit_wait_us": 10}},
                "VulkanProjectionAttentionMatMul": {"total_us": 50, "phase_totals_us": {"submit_wait_us": 20}},
            }
        },
    )

    assert report["batchable_now_edges"] == 1
    assert report["safe_adjacent_command_region_found"] is True
    assert report["batchable_now_consumer_op_counts"] == {"VulkanProjectionAttentionMatMul": 1}
    assert report["phase_estimate_us"]["timed_command_submit_wait_us"] == 30


def test_command_batching_markdown_mentions_ort_blocker() -> None:
    report = summarize_command_batching_plan(
        [CommandBatchingEdge("mm", "MatMul", "add", "Add", "x", False, "host glue")],
        {"ops": {"MatMul": {"total_us": 100, "phase_totals_us": {"submit_wait_us": 10}}}},
    )

    markdown = command_batching_report_to_markdown(report)

    assert "Vulkan command submission batching plan" in markdown
    assert "no direct MatMul -> Vulkan command-kernel chain" in markdown
    assert "Timed command-kernel submit/wait aggregate" in markdown
    assert "Safe adjacent command region found now: `False`" in markdown
