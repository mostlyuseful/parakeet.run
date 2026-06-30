from __future__ import annotations

from parakeet_run.vulkan_residency import ResidencyEdge, residency_report_to_markdown, summarize_residency_plan


def test_summarize_residency_plan_estimates_transfer_opportunity() -> None:
    edges = [
        ResidencyEdge("mm0", "MatMul", "mul0", "Mul", "x", True, "candidate"),
        ResidencyEdge("mm1", "MatMul", "add0", "Add", "y", True, "candidate"),
        ResidencyEdge("mm2", "MatMul", "sigmoid0", "Sigmoid", "z", False, "cpu"),
    ]
    phase_report = {
        "ops": {
            "MatMul": {"phase_totals_us": {"download_us": 300}},
            "Mul": {"count": 2, "phase_totals_us": {"upload_us": 20, "download_us": 40}},
            "Add": {"count": 1, "phase_totals_us": {"upload_us": 5, "download_us": 7}},
        }
    }

    report = summarize_residency_plan(edges, phase_report)

    assert report["total_projection_edges"] == 3
    assert report["candidate_edges"] == 2
    assert report["cpu_boundary_edges"] == 1
    assert report["candidate_consumer_op_counts"] == {"Add": 1, "Mul": 1}
    assert report["phase_estimate_us"]["candidate_consumer_upload_us"] == 15
    assert report["phase_estimate_us"]["candidate_consumer_download_us"] == 27
    assert report["phase_estimate_us"]["first_order_transfer_opportunity_us"] == 342


def test_residency_markdown_mentions_materialization_contract() -> None:
    report = summarize_residency_plan(
        [ResidencyEdge("mm", "MatMul", "reshape", "Reshape", "x", True, "candidate")],
        {"ops": {"MatMul": {"phase_totals_us": {"download_us": 100}}}},
    )

    markdown = residency_report_to_markdown(report)

    assert "Vulkan device-resident boundary plan" in markdown
    assert "ORT CPU tensors remain the observable contract" in markdown
    assert "Reshape" in markdown
