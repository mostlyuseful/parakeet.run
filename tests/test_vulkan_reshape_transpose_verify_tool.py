from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
_TOOL_PATH = _TOOLS_DIR / "verify_vulkan_reshape_transpose_frontier.py"
_SPEC = importlib.util.spec_from_file_location("verify_vulkan_reshape_transpose_frontier", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
verify_vulkan_reshape_transpose_frontier = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = verify_vulkan_reshape_transpose_frontier
_SPEC.loader.exec_module(verify_vulkan_reshape_transpose_frontier)

AUDITED_CASES = verify_vulkan_reshape_transpose_frontier.AUDITED_CASES
_transposed_shape = verify_vulkan_reshape_transpose_frontier._transposed_shape
_shape_vector = verify_vulkan_reshape_transpose_frontier._shape_vector


def test_audited_cases_cover_three_runtime_shape_families() -> None:
    assert tuple(sorted(AUDITED_CASES)) == ("qk-4", "qk-7", "value-128")


def test_value_case_preserves_shape_consumer_contract() -> None:
    value_case = AUDITED_CASES["value-128"]

    assert value_case.with_shape_consumer is True
    assert _transposed_shape(value_case) == (1, 8, 4, 128)
    assert _shape_vector(value_case).tolist() == [1, 4, 8, 128]
