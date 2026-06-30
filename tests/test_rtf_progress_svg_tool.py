from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
_TOOL_PATH = _TOOLS_DIR / "render_rtf_progress_svg.py"
_SPEC = importlib.util.spec_from_file_location("render_rtf_progress_svg", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
render_rtf_progress_svg = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = render_rtf_progress_svg
_SPEC.loader.exec_module(render_rtf_progress_svg)

parse_rtf_experiments = render_rtf_progress_svg.parse_rtf_experiments
render_svg = render_rtf_progress_svg.render_rtf_progress_svg
replace_embedded_svg = render_rtf_progress_svg.replace_embedded_svg


def test_render_rtf_progress_svg_parses_markdown_table() -> None:
    rows = [
        "| Experiment | Change | Plot label | Power | Repetitions | CPU median RTF | "
        "CPU RTF range | Vulkan median RTF | Vulkan RTF range | Vulkan speedup vs CPU |",
        "| ---: | --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: |",
        "| 1 | Initial mixed path | initial mixed | unknown | 1 | 0.092 | - | 1.958 | - | 0.047x |",
        "| 2 | Runtime cache (0008) | runtime cache | ac | 3 | 0.096 | 0.091..0.101 | 0.834 | 0.800..0.860 | 0.115x |",
    ]
    markdown = "\n".join(
        ["# RTF progress", "", "<svg>old</svg>", "", "## Data", "", *rows, "", "## Diagnostic-only checkpoints"]
    )

    experiments = parse_rtf_experiments(markdown)
    svg = render_svg(experiments)

    assert [experiment.experiment for experiment in experiments] == [1, 2]
    assert experiments[1].power_source == "ac"
    assert experiments[1].repetitions == 3
    assert experiments[1].vulkan_rtf_low == 0.8
    assert "CPU and Vulkan median real-time-factor progress" in svg
    assert "Initial mixed path" in svg
    assert "Runtime cache (0008)" in svg
    assert 'class="err vk"' in svg


def test_replace_embedded_svg_replaces_first_svg_fragment() -> None:
    markdown = "before\n<svg>old</svg>\nafter\n"

    updated = replace_embedded_svg(markdown, "<svg>new</svg>")

    assert updated == "before\n<svg>new</svg>\nafter\n"
