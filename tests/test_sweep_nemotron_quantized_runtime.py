from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "sweep_nemotron_quantized_runtime.py"
SPEC = importlib.util.spec_from_file_location("sweep_nemotron_quantized_runtime", TOOL_PATH)
sweep_nemotron_quantized_runtime = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sweep_nemotron_quantized_runtime
assert SPEC.loader is not None
SPEC.loader.exec_module(sweep_nemotron_quantized_runtime)


def test_candidate_presets_have_unique_labels() -> None:
    configs = sweep_nemotron_quantized_runtime.candidate_presets("quick")
    labels = [config.label for config in configs]
    assert len(labels) == len(set(labels))
    assert "torchcap-default" in labels
    assert any(config.ort_intra_op_num_threads == 8 for config in configs)


def test_profile_command_includes_session_flags(tmp_path: Path) -> None:
    config = sweep_nemotron_quantized_runtime.SweepConfig(
        label="x",
        ort_intra_op_num_threads=8,
        ort_inter_op_num_threads=1,
        ort_execution_mode="sequential",
        ort_graph_optimization="all",
        ort_mem_pattern="off",
        ort_cpu_mem_arena="off",
    )

    cmd = sweep_nemotron_quantized_runtime.profile_command(
        model_path=Path("model"),
        audio_paths=[Path("a.wav")],
        config=config,
        json_out=tmp_path / "r.json",
        markdown_out=tmp_path / "r.md",
        profile_tool=Path("profile.py"),
    )

    assert "--ort-intra-op-num-threads" in cmd
    assert "8" in cmd
    assert "--ort-execution-mode" in cmd
    assert "sequential" in cmd
    assert "--ort-mem-pattern" in cmd
    assert "off" in cmd
    assert cmd[-1] == "a.wav"


def test_aggregate_profile_reports_computes_per_fixture_medians(tmp_path: Path) -> None:
    def write_report(path: Path, short_rtf: float, long_rtf: float) -> None:
        payload = {
            "environment": {"power_source": "ac"},
            "runs": [
                {
                    "input": "short.wav",
                    "audio_duration_seconds": 5.0,
                    "real_time_factor": short_rtf,
                    "processing_wall_seconds": short_rtf * 5.0,
                    "wer": 0.0,
                    "cer": 0.0,
                    "normalized_reference_match": True,
                    "timing_summary_seconds": {
                        "encoder_session": 1.0,
                        "rnnt_decoder_joint_session": 0.5,
                        "feature_buffer_logmel": 0.1,
                    },
                },
                {
                    "input": "long.wav",
                    "audio_duration_seconds": 10.0,
                    "real_time_factor": long_rtf,
                    "processing_wall_seconds": long_rtf * 10.0,
                    "wer": 0.1,
                    "cer": 0.02,
                    "normalized_reference_match": False,
                    "timing_summary_seconds": {
                        "encoder_session": 2.0,
                        "rnnt_decoder_joint_session": 0.7,
                        "feature_buffer_logmel": 0.2,
                    },
                },
            ],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    p1 = tmp_path / "r1.json"
    p2 = tmp_path / "r2.json"
    write_report(p1, short_rtf=0.8, long_rtf=0.5)
    write_report(p2, short_rtf=1.0, long_rtf=0.7)

    aggregate = sweep_nemotron_quantized_runtime.aggregate_profile_reports([p1, p2])

    by_input = {summary["input"]: summary for summary in aggregate["summaries"]}
    assert by_input["short.wav"]["median_rtf"] == 0.9
    assert by_input["long.wav"]["median_rtf"] == 0.6
    assert aggregate["max_median_rtf"] == 0.9
    assert aggregate["all_median_rtf_below_1"] is True
