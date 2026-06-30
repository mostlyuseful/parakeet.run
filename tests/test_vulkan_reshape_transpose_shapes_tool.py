from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
_TOOL_PATH = _TOOLS_DIR / "profile_vulkan_reshape_transpose_shapes.py"
_SPEC = importlib.util.spec_from_file_location("profile_vulkan_reshape_transpose_shapes", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
profile_vulkan_reshape_transpose_shapes = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = profile_vulkan_reshape_transpose_shapes
_SPEC.loader.exec_module(profile_vulkan_reshape_transpose_shapes)

report_to_markdown = profile_vulkan_reshape_transpose_shapes.report_to_markdown


def test_report_to_markdown_includes_runtime_shape_counts() -> None:
    markdown = report_to_markdown(
        {
            "model_path": "model",
            "rewrite": "none",
            "batch": 1,
            "frames": 32,
            "patterns": 72,
            "reshape_output_runtime_shape_counts": {"[1, 4, 8, 128]": 48},
            "transpose_output_runtime_shape_counts": {"[1, 8, 4, 128]": 24},
            "following_matmul_output_runtime_shape_counts": {"[1, 8, 4, 4]": 24},
        }
    )

    assert "Vulkan Reshape -> Transpose runtime shape profile" in markdown
    assert "patterns: `72`" in markdown
    assert "[1, 4, 8, 128]" in markdown
