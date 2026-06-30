#!/usr/bin/env python
"""Render the SVG chart fragment embedded in docs/rtf-progress.md.

By default this reads the markdown data table and writes the SVG fragment to stdout.
Pass --update to replace the embedded SVG in the markdown file.
"""

from __future__ import annotations

import argparse
import html
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOC = REPO_ROOT / "docs/rtf-progress.md"

OVERVIEW_ANNOTATED_EXPERIMENTS = frozenset({1, 2, 4, 14, 15, 16, 17, 18, 19})
PARITY_START_EXPERIMENT = 15


@dataclass(frozen=True)
class RtfExperiment:
    experiment: int
    change: str
    plot_label: str
    cpu_median_rtf: float
    vulkan_median_rtf: float
    vulkan_speedup_vs_cpu: str
    power_source: str = "unknown"
    repetitions: int = 1
    cpu_rtf_low: float | None = None
    cpu_rtf_high: float | None = None
    vulkan_rtf_low: float | None = None
    vulkan_rtf_high: float | None = None


@dataclass(frozen=True)
class ChartArea:
    left: float
    right: float
    top: float
    bottom: float


def _split_markdown_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _parse_optional_float(value: str) -> float | None:
    value = value.strip()
    if value in {"", "-", "n/a"}:
        return None
    return float(value)


def _parse_range(value: str) -> tuple[float | None, float | None]:
    value = value.strip()
    if value in {"", "-", "n/a"}:
        return None, None
    if ".." in value:
        low, high = value.split("..", 1)
    elif "-" in value:
        low, high = value.split("-", 1)
    else:
        parsed = _parse_optional_float(value)
        return parsed, parsed
    return _parse_optional_float(low), _parse_optional_float(high)


def parse_rtf_experiments(markdown: str) -> list[RtfExperiment]:
    """Parse the RTF data table from docs/rtf-progress.md."""

    lines = markdown.splitlines()
    table_start = None
    header_cells: list[str] = []
    for index, line in enumerate(lines):
        cells = _split_markdown_row(line) if line.startswith("|") else []
        if cells[:3] == ["Experiment", "Change", "Plot label"]:
            table_start = index + 2
            header_cells = cells
            break
    if table_start is None:
        raise ValueError("could not find RTF data table")

    column = {name: idx for idx, name in enumerate(header_cells)}
    required = ["Experiment", "Change", "Plot label", "CPU median RTF", "Vulkan median RTF", "Vulkan speedup vs CPU"]
    if any(name not in column for name in required):
        raise ValueError("RTF data table is missing required columns")

    experiments: list[RtfExperiment] = []
    for line in lines[table_start:]:
        if not line.startswith("|"):
            break
        cells = _split_markdown_row(line)
        if len(cells) < len(header_cells):
            break
        cpu_low, cpu_high = _parse_range(cells[column["CPU RTF range"]]) if "CPU RTF range" in column else (None, None)
        vk_low, vk_high = (
            _parse_range(cells[column["Vulkan RTF range"]]) if "Vulkan RTF range" in column else (None, None)
        )
        experiments.append(
            RtfExperiment(
                experiment=int(cells[column["Experiment"]]),
                change=cells[column["Change"]],
                plot_label=cells[column["Plot label"]],
                power_source=cells[column["Power"]] if "Power" in column else "unknown",
                repetitions=int(cells[column["Repetitions"]]) if "Repetitions" in column else 1,
                cpu_median_rtf=float(cells[column["CPU median RTF"]]),
                cpu_rtf_low=cpu_low,
                cpu_rtf_high=cpu_high,
                vulkan_median_rtf=float(cells[column["Vulkan median RTF"]]),
                vulkan_rtf_low=vk_low,
                vulkan_rtf_high=vk_high,
                vulkan_speedup_vs_cpu=cells[column["Vulkan speedup vs CPU"]],
            )
        )
    if not experiments:
        raise ValueError("RTF data table has no experiment rows")
    return experiments


def _format_tick(value: float, step: float) -> str:
    if step >= 0.5:
        return f"{value:.1f}"
    if step >= 0.1:
        return f"{value:.2f}"
    return f"{value:.2f}"


def _tick_step(y_min: float, y_max: float) -> float:
    span = y_max - y_min
    if span <= 0.12:
        return 0.02
    if span <= 0.3:
        return 0.05
    if span <= 1.0:
        return 0.1
    return 0.5


def _render_chart(
    parts: list[str],
    *,
    experiments: list[RtfExperiment],
    area: ChartArea,
    title: str,
    subtitle: str,
    y_min: float,
    y_max: float,
    annotated_experiments: set[int] | frozenset[int],
    label_offsets: dict[int, float],
    small_labels: bool,
) -> None:
    left, right, top, bottom = area.left, area.right, area.top, area.bottom
    plot_width = right - left
    plot_height = bottom - top
    step = _tick_step(y_min, y_max)
    first = experiments[0].experiment
    last = experiments[-1].experiment

    def x_at(experiment: int) -> float:
        if len(experiments) == 1:
            return (left + right) / 2.0
        return left + (experiment - first) * plot_width / (last - first)

    def y_at(value: float) -> float:
        return bottom - (value - y_min) / (y_max - y_min) * plot_height

    parts.append(f'<text x="{left:.1f}" y="{top - 26:.1f}" class="section-title">{html.escape(title)}</text>')
    parts.append(f'<text x="{left:.1f}" y="{top - 8:.1f}" class="small">{html.escape(subtitle)}</text>')

    tick = y_min
    while tick <= y_max + 1e-9:
        y = y_at(tick)
        parts.append(f'<line class="grid" x1="{left:.0f}" y1="{y:.1f}" x2="{right:.0f}" y2="{y:.1f}"/>')
        parts.append(f'<text x="{left - 12:.1f}" y="{y + 4:.1f}" text-anchor="end">{_format_tick(tick, step)}</text>')
        tick += step

    parts.append(f'<line class="axis" x1="{left:.0f}" y1="{top:.0f}" x2="{left:.0f}" y2="{bottom:.0f}"/>')
    parts.append(f'<line class="axis" x1="{left:.0f}" y1="{bottom:.0f}" x2="{right:.0f}" y2="{bottom:.0f}"/>')

    for exp in experiments:
        x = x_at(exp.experiment)
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="{top:.0f}" x2="{x:.1f}" y2="{bottom:.0f}"/>')
        parts.append(f'<text x="{x:.1f}" y="{bottom + 24:.1f}" text-anchor="middle">{exp.experiment}</text>')

    parts.append(f'<text x="{(left + right) / 2:.1f}" y="{bottom + 50:.1f}" text-anchor="middle">Experiment nr</text>')
    parts.append(
        f'<text transform="translate({left - 48:.1f} {(top + bottom) / 2:.1f}) rotate(-90)" '
        'text-anchor="middle">Median RTF (lower is better)</text>'
    )

    cpu_points = " ".join(f"{x_at(exp.experiment):.1f},{y_at(exp.cpu_median_rtf):.1f}" for exp in experiments)
    vk_points = " ".join(f"{x_at(exp.experiment):.1f},{y_at(exp.vulkan_median_rtf):.1f}" for exp in experiments)
    parts.append(f'<polyline class="line cpu" points="{cpu_points}"/>')
    parts.append(f'<polyline class="line vk" points="{vk_points}"/>')

    def render_error_bar(x: float, low: float | None, high: float | None, css_class: str) -> None:
        if low is None or high is None or math.isclose(low, high):
            return
        low_y = y_at(low)
        high_y = y_at(high)
        top_y = min(low_y, high_y)
        bottom_y = max(low_y, high_y)
        parts.append(f'<line class="err {css_class}" x1="{x:.1f}" y1="{top_y:.1f}" x2="{x:.1f}" y2="{bottom_y:.1f}"/>')
        parts.append(
            f'<line class="err {css_class}" x1="{x - 5:.1f}" y1="{top_y:.1f}" x2="{x + 5:.1f}" y2="{top_y:.1f}"/>'
        )
        parts.append(
            f'<line class="err {css_class}" x1="{x - 5:.1f}" y1="{bottom_y:.1f}" x2="{x + 5:.1f}" y2="{bottom_y:.1f}"/>'
        )

    label_class = "label-small" if small_labels else "label"
    for exp in experiments:
        x = x_at(exp.experiment)
        cpu_y = y_at(exp.cpu_median_rtf)
        vk_y = y_at(exp.vulkan_median_rtf)
        change = html.escape(exp.change)
        label = html.escape(exp.plot_label)
        render_error_bar(x - 3.5, exp.cpu_rtf_low, exp.cpu_rtf_high, "cpu")
        render_error_bar(x + 3.5, exp.vulkan_rtf_low, exp.vulkan_rtf_high, "vk")
        power = html.escape(exp.power_source)
        repetitions = exp.repetitions
        parts.append(
            f'<circle class="cpu" cx="{x:.1f}" cy="{cpu_y:.1f}" r="4.5">'
            f"<title>CPU {change}: {exp.cpu_median_rtf:.3f} RTF; power={power}; reps={repetitions}</title></circle>"
        )
        parts.append(
            f'<circle class="vk" cx="{x:.1f}" cy="{vk_y:.1f}" r="4.5">'
            f"<title>Vulkan {change}: {exp.vulkan_median_rtf:.3f} RTF; "
            f"power={power}; reps={repetitions}</title></circle>"
        )
        if exp.experiment in annotated_experiments:
            dy = label_offsets.get(exp.experiment, -10.0)
            parts.append(
                f'<text class="{label_class}" x="{x:.1f}" y="{vk_y + dy:.1f}" text-anchor="middle">{label}</text>'
            )


def _zoom_range(experiments: list[RtfExperiment]) -> tuple[float, float]:
    values = [exp.cpu_median_rtf for exp in experiments] + [exp.vulkan_median_rtf for exp in experiments]
    lower = max(0.0, math.floor((min(values) - 0.01) / 0.01) * 0.01)
    upper = math.ceil((max(values) + 0.01) / 0.01) * 0.01
    return lower, upper


def render_rtf_progress_svg(experiments: list[RtfExperiment]) -> str:
    """Render the progress charts as a standalone SVG fragment."""

    overview_area = ChartArea(left=78.0, right=980.0, top=112.0, bottom=360.0)
    zoom_area = ChartArea(left=78.0, right=980.0, top=510.0, bottom=780.0)
    parity_experiments = [exp for exp in experiments if exp.experiment >= PARITY_START_EXPERIMENT]
    if not parity_experiments:
        parity_experiments = experiments
    zoom_y_min, zoom_y_max = _zoom_range(parity_experiments)

    parts: list[str] = [
        '<svg viewBox="0 0 1020 860" role="img" aria-labelledby="title desc" xmlns="http://www.w3.org/2000/svg">',
        '<title id="title">CPU and Vulkan median real-time-factor progress by experiment</title>',
        '<desc id="desc">Two stacked line charts. The first shows the full experiment history from experiment 1 '
        "through the latest run. The second zooms into the parity-era experiments starting at experiment 15, "
        "using a tighter linear y-axis so near-parity improvements remain readable.</desc>",
        "<style>text{font:13px sans-serif;fill:#24292f}"
        ".axis{stroke:#24292f;stroke-width:1.5}"
        ".grid{stroke:#d8dee4;stroke-width:1}"
        ".cpu{stroke:#0969da;fill:#0969da}"
        ".vk{stroke:#cf222e;fill:#cf222e}"
        ".line{fill:none;stroke-width:3}"
        ".err{fill:none;stroke-width:1.5;stroke-opacity:.7}"
        ".label{font-size:12px}"
        ".label-small{font-size:11px}"
        ".section-title{font-size:16px;font-weight:600}"
        ".small{font-size:11px;fill:#57606a}</style>",
        '<text x="78" y="34" class="section-title">RTF progress charts</text>',
        '<text x="78" y="54" class="small">Top: full-history overview. Bottom: zoomed parity-era view '
        "(experiment 15 onward) with a tighter linear scale.</text>",
        '<text x="78" y="72" class="small">Point tooltips include detected power source/repetition count; '
        "vertical whiskers show min..max RTF when repetitions are recorded.</text>",
        '<rect x="760" y="20" width="220" height="58" fill="white" stroke="#d8dee4"/>',
        '<line class="line vk" x1="775" y1="45" x2="803" y2="45"/><text x="813" y="49">Vulkan median RTF</text>',
        '<line class="line cpu" x1="775" y1="67" x2="803" y2="67"/><text x="813" y="71">CPU median RTF</text>',
    ]

    _render_chart(
        parts,
        experiments=experiments,
        area=overview_area,
        title="Full history overview",
        subtitle="All experiments on a shared linear scale. "
        + "This keeps the early outliers visible without forcing dense inline labels.",
        y_min=0.0,
        y_max=2.0,
        annotated_experiments=OVERVIEW_ANNOTATED_EXPERIMENTS,
        label_offsets={1: -12.0, 2: -12.0, 4: -12.0, 14: -12.0, 15: 18.0, 16: -12.0, 17: -12.0, 18: -12.0, 19: -12.0},
        small_labels=True,
    )
    _render_chart(
        parts,
        experiments=parity_experiments,
        area=zoom_area,
        title="Parity-era zoom",
        subtitle="Experiments 15 onward on a tighter linear scale so current near-parity changes stay readable.",
        y_min=zoom_y_min,
        y_max=zoom_y_max,
        annotated_experiments={exp.experiment for exp in parity_experiments},
        label_offsets={15: 22.0, 16: -14.0, 17: -14.0, 18: -14.0, 19: 22.0},
        small_labels=False,
    )

    parts.append("</svg>")
    return "".join(parts)


def replace_embedded_svg(markdown: str, svg: str) -> str:
    match = re.search(r"<svg\b.*?</svg>", markdown, flags=re.DOTALL)
    if match is None:
        raise ValueError("could not find embedded SVG fragment to replace")
    return markdown[: match.start()] + svg + markdown[match.end() :]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("markdown", nargs="?", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--update", action="store_true", help="replace the embedded SVG in the markdown file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    markdown = args.markdown.read_text(encoding="utf-8")
    svg = render_rtf_progress_svg(parse_rtf_experiments(markdown))
    if args.update:
        args.markdown.write_text(replace_embedded_svg(markdown, svg), encoding="utf-8")
    else:
        sys.stdout.write(svg)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
