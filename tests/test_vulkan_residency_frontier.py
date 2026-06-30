from __future__ import annotations

from parakeet_run.vulkan_residency_frontier import (
    ResidencyFrontierEdge,
    residency_frontier_report_to_markdown,
    summarize_residency_frontier,
)


def test_summarize_residency_frontier_recommends_mul_matmul_chain() -> None:
    report = summarize_residency_frontier(
        [
            ResidencyFrontierEdge("Mul", "MatMul", "mul0", "mm1", "x", True, "candidate"),
            ResidencyFrontierEdge("Reshape", "Transpose", "reshape0", "transpose0", "y", False, "layout"),
            ResidencyFrontierEdge("Add", "LayerNormalization", "add0", "ln0", "z", False, "cpu"),
        ]
    )

    assert report["frontier_edges"] == 3
    assert report["device_chain_candidate_edges"] == 1
    assert report["device_chain_candidate_counts"] == {"Mul->MatMul": 1}
    assert report["recommended_next_increment"]["target"] == "Mul->MatMul resident command chain"


def test_summarize_residency_frontier_reports_stale_target_when_no_candidates() -> None:
    report = summarize_residency_frontier(
        [ResidencyFrontierEdge("Reshape", "Transpose", "reshape0", "transpose0", "y", False, "layout")]
    )

    assert report["device_chain_candidate_edges"] == 0
    assert report["recommended_next_increment"]["target"] == "No Mul->MatMul resident command chain in this graph"


def test_residency_frontier_markdown_mentions_rejected_alternatives() -> None:
    report = summarize_residency_frontier(
        [ResidencyFrontierEdge("Mul", "MatMul", "mul0", "mm1", "x", True, "candidate")]
    )

    markdown = residency_frontier_report_to_markdown(report)

    assert "Vulkan device-residency frontier report" in markdown
    assert "Mul->MatMul" in markdown
    assert "Rejected alternatives" in markdown
