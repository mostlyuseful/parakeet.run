from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "export_nemo_to_onnx.py"
SPEC = importlib.util.spec_from_file_location("export_nemo_to_onnx", TOOL_PATH)
export_nemo_to_onnx = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = export_nemo_to_onnx
assert SPEC.loader is not None
SPEC.loader.exec_module(export_nemo_to_onnx)


class _FakeModel:
    def state_dict(self):
        return {
            "prompt_kernel.0.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
            "prompt_kernel.0.bias": torch.arange(3, dtype=torch.float32),
            "prompt_kernel.2.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "prompt_kernel.2.bias": torch.arange(2, dtype=torch.float32),
        }


def test_write_prompt_kernel_npz_exports_runtime_tensors(tmp_path: Path) -> None:
    output_path = export_nemo_to_onnx._write_prompt_kernel_npz(_FakeModel(), tmp_path)

    assert output_path == tmp_path / "prompt_kernel.npz"
    with np.load(output_path) as data:
        np.testing.assert_array_equal(data["weight1"], np.arange(12, dtype=np.float32).reshape(3, 4))
        np.testing.assert_array_equal(data["bias1"], np.arange(3, dtype=np.float32))
        np.testing.assert_array_equal(data["weight2"], np.arange(6, dtype=np.float32).reshape(2, 3))
        np.testing.assert_array_equal(data["bias2"], np.arange(2, dtype=np.float32))
