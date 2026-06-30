#!/usr/bin/env python3
"""Fresh-process ORT/thread/session sweep for quantized Nemotron runtimes.

This wrapper intentionally launches ``tools/profile_nemotron_live_cpu.py`` in a
new process for every repetition/config. That avoids torch interop-thread reuse
failures and makes the quantized runtime measurements comparable to the fresh
sub-1 RTF checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
PROFILE_TOOL = REPO / "tools/profile_nemotron_live_cpu.py"
DEFAULT_AUDIO_PATHS = (
    REPO / "tests/fixtures/librispeech_dummy_1272-128104-0000.wav",
    REPO / "tests/fixtures/librispeech_dummy_1272-128104-0004.wav",
)


@dataclass(frozen=True)
class SweepConfig:
    label: str
    ort_intra_op_num_threads: int | None = None
    ort_inter_op_num_threads: int | None = None
    ort_execution_mode: str | None = None
    ort_graph_optimization: str | None = None
    ort_mem_pattern: str | None = None
    ort_cpu_mem_arena: str | None = None
    env: dict[str, str] = field(default_factory=dict)


def candidate_presets(name: str) -> list[SweepConfig]:
    torch_cap = {
        "PARAKEET_NEMOTRON_TORCH_NUM_THREADS": "1",
        "PARAKEET_NEMOTRON_TORCH_NUM_INTEROP_THREADS": "1",
    }
    quick = [
        SweepConfig("torchcap-default", env=torch_cap),
        SweepConfig(
            "torchcap-intra4-inter1-seq-all",
            ort_intra_op_num_threads=4,
            ort_inter_op_num_threads=1,
            ort_execution_mode="sequential",
            ort_graph_optimization="all",
            env=torch_cap,
        ),
        SweepConfig(
            "torchcap-intra8-inter1-seq-all",
            ort_intra_op_num_threads=8,
            ort_inter_op_num_threads=1,
            ort_execution_mode="sequential",
            ort_graph_optimization="all",
            env=torch_cap,
        ),
        SweepConfig(
            "torchcap-intra12-inter1-seq-all",
            ort_intra_op_num_threads=12,
            ort_inter_op_num_threads=1,
            ort_execution_mode="sequential",
            ort_graph_optimization="all",
            env=torch_cap,
        ),
        SweepConfig(
            "torchcap-intra8-inter2-parallel-all",
            ort_intra_op_num_threads=8,
            ort_inter_op_num_threads=2,
            ort_execution_mode="parallel",
            ort_graph_optimization="all",
            env=torch_cap,
        ),
        SweepConfig(
            "torchcap-default-arena-off",
            ort_cpu_mem_arena="off",
            env=torch_cap,
        ),
    ]
    if name == "quick":
        return quick
    if name == "minimal":
        return quick[:3]
    if name != "full":
        raise ValueError(f"unknown preset: {name}")
    return quick + [
        SweepConfig(
            "torchcap-intra2-inter1-seq-all",
            ort_intra_op_num_threads=2,
            ort_inter_op_num_threads=1,
            ort_execution_mode="sequential",
            ort_graph_optimization="all",
            env=torch_cap,
        ),
        SweepConfig(
            "torchcap-intra16-inter1-seq-all",
            ort_intra_op_num_threads=16,
            ort_inter_op_num_threads=1,
            ort_execution_mode="sequential",
            ort_graph_optimization="all",
            env=torch_cap,
        ),
        SweepConfig(
            "torchcap-intra8-inter1-seq-extended",
            ort_intra_op_num_threads=8,
            ort_inter_op_num_threads=1,
            ort_execution_mode="sequential",
            ort_graph_optimization="extended",
            env=torch_cap,
        ),
        SweepConfig(
            "torchcap-intra8-inter1-seq-all-mempattern-off",
            ort_intra_op_num_threads=8,
            ort_inter_op_num_threads=1,
            ort_execution_mode="sequential",
            ort_graph_optimization="all",
            ort_mem_pattern="off",
            env=torch_cap,
        ),
    ]


def load_config_json(path: Path) -> list[SweepConfig]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    configs: list[SweepConfig] = []
    for item in payload:
        configs.append(SweepConfig(**item))
    labels = [cfg.label for cfg in configs]
    if len(set(labels)) != len(labels):
        raise ValueError("config labels must be unique")
    return configs


def profile_command(
    *,
    model_path: Path,
    audio_paths: list[Path],
    config: SweepConfig,
    json_out: Path,
    markdown_out: Path,
    profile_tool: Path = PROFILE_TOOL,
) -> list[str]:
    cmd = [
        "uv",
        "run",
        "--no-sync",
        "python",
        str(profile_tool),
        "--model-path",
        str(model_path),
        "--iterations",
        "1",
        "--json-out",
        str(json_out),
        "--markdown-out",
        str(markdown_out),
        "--json",
    ]
    if config.ort_intra_op_num_threads is not None:
        cmd += ["--ort-intra-op-num-threads", str(config.ort_intra_op_num_threads)]
    if config.ort_inter_op_num_threads is not None:
        cmd += ["--ort-inter-op-num-threads", str(config.ort_inter_op_num_threads)]
    if config.ort_execution_mode is not None:
        cmd += ["--ort-execution-mode", config.ort_execution_mode]
    if config.ort_graph_optimization is not None:
        cmd += ["--ort-graph-optimization", config.ort_graph_optimization]
    if config.ort_mem_pattern is not None:
        cmd += ["--ort-mem-pattern", config.ort_mem_pattern]
    if config.ort_cpu_mem_arena is not None:
        cmd += ["--ort-cpu-mem-arena", config.ort_cpu_mem_arena]
    cmd += [str(path) for path in audio_paths]
    return cmd


def _median(values: list[float]) -> float:
    return float(statistics.median(values)) if values else float("nan")


def aggregate_profile_reports(report_paths: list[Path]) -> dict[str, Any]:
    by_input: dict[str, list[dict[str, Any]]] = {}
    environments: list[dict[str, Any]] = []
    for path in report_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        environments.append(payload.get("environment", {}))
        for run in payload.get("runs", []):
            by_input.setdefault(str(run["input"]), []).append(run)
    summaries: list[dict[str, Any]] = []
    for input_path, rows in sorted(by_input.items()):
        rtf_values = [float(row["real_time_factor"]) for row in rows]
        wall_values = [float(row["processing_wall_seconds"]) for row in rows]
        summaries.append(
            {
                "input": input_path,
                "runs": len(rows),
                "audio_duration_seconds": rows[0]["audio_duration_seconds"],
                "median_rtf": _median(rtf_values),
                "rtf_values": rtf_values,
                "median_processing_wall_seconds": _median(wall_values),
                "wer_values": [row.get("wer") for row in rows],
                "cer_values": [row.get("cer") for row in rows],
                "normalized_reference_match_values": [row.get("normalized_reference_match") for row in rows],
                "median_encoder_session_seconds": _median(
                    [float(row["timing_summary_seconds"].get("encoder_session", 0.0)) for row in rows]
                ),
                "median_decoder_joint_seconds": _median(
                    [float(row["timing_summary_seconds"].get("rnnt_decoder_joint_session", 0.0)) for row in rows]
                ),
                "median_feature_seconds": _median(
                    [float(row["timing_summary_seconds"].get("feature_buffer_logmel", 0.0)) for row in rows]
                ),
            }
        )
    max_median_rtf = max((summary["median_rtf"] for summary in summaries), default=float("nan"))
    return {
        "summaries": summaries,
        "max_median_rtf": max_median_rtf,
        "all_median_rtf_below_1": all(summary["median_rtf"] < 1.0 for summary in summaries),
        "environments": environments,
    }


def run_sweep(
    *,
    model_path: Path,
    audio_paths: list[Path],
    configs: list[SweepConfig],
    repetitions: int,
    work_dir: Path,
    timeout: int,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for config in configs:
        config_dir = work_dir / config.label
        config_dir.mkdir(parents=True, exist_ok=True)
        report_paths: list[Path] = []
        for repetition in range(1, repetitions + 1):
            json_out = config_dir / f"run-{repetition}.json"
            markdown_out = config_dir / f"run-{repetition}.md"
            stdout_out = config_dir / f"run-{repetition}.stdout"
            stderr_out = config_dir / f"run-{repetition}.stderr"
            env = os.environ.copy()
            env.update(config.env)
            cmd = profile_command(
                model_path=model_path,
                audio_paths=audio_paths,
                config=config,
                json_out=json_out,
                markdown_out=markdown_out,
            )
            proc = subprocess.run(
                cmd,
                cwd=str(REPO),
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            stdout_out.write_text(proc.stdout, encoding="utf-8")
            stderr_out.write_text(proc.stderr, encoding="utf-8")
            if proc.returncode != 0:
                raise subprocess.CalledProcessError(proc.returncode, proc.args, output=proc.stdout, stderr=proc.stderr)
            report_paths.append(json_out)
        aggregate = aggregate_profile_reports(report_paths)
        results.append(
            {
                "label": config.label,
                "config": asdict(config),
                "profile_jsons": [str(path) for path in report_paths],
                **aggregate,
            }
        )
    results.sort(key=lambda item: item["max_median_rtf"])
    return {
        "model_path": str(model_path),
        "audio_paths": [str(path) for path in audio_paths],
        "repetitions": repetitions,
        "results": results,
        "best": results[0] if results else None,
    }


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Nemotron quantized runtime tuning sweep",
        "",
        f"Model path: `{report['model_path']}`",
        f"Repetitions: `{report['repetitions']}`",
        "",
        "| rank | config | max median RTF | all < 1 | fixture medians |",
        "|---:|---|---:|---|---|",
    ]
    for rank, result in enumerate(report["results"], start=1):
        fixture_bits = []
        for summary in result["summaries"]:
            fixture_bits.append(f"{Path(summary['input']).name}: {summary['median_rtf']:.4f}")
        lines.append(
            f"| {rank} | `{result['label']}` | {result['max_median_rtf']:.4f} | "
            f"`{result['all_median_rtf_below_1']}` | {'; '.join(fixture_bits)} |"
        )
    lines.append("")
    if report.get("best"):
        lines.append("## Best config")
        lines.append("")
        lines.append(f"`{report['best']['label']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--audio-path", type=Path, action="append", default=[])
    parser.add_argument("--preset", choices=["minimal", "quick", "full"], default="quick")
    parser.add_argument("--config-json", type=Path)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--work-dir", type=Path, default=REPO / ".tmp/nemotron-quant-tuning-sweep")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--timeout", type=int, default=1800)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.repetitions < 1:
        raise ValueError("--repetitions must be >= 1")
    audio_paths = args.audio_path or list(DEFAULT_AUDIO_PATHS)
    configs = load_config_json(args.config_json) if args.config_json else candidate_presets(args.preset)
    report = run_sweep(
        model_path=args.model_path,
        audio_paths=audio_paths,
        configs=configs,
        repetitions=args.repetitions,
        work_dir=args.work_dir,
        timeout=args.timeout,
    )
    output_json = args.output_json or args.work_dir / "sweep-result.json"
    output_md = args.output_md or args.work_dir / "sweep-result.md"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(output_md, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
