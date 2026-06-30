from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SHADER_PATH = REPO_ROOT / "external/onnxruntime/onnxruntime/core/providers/vulkan/vulkan_attention_layout_matmul.comp"
SPIRV_INCLUDE_PATH = (
    REPO_ROOT / "external/onnxruntime/onnxruntime/core/providers/vulkan/vulkan_attention_layout_matmul_spirv.inc"
)


def test_attention_layout_shader_source_is_checked_in() -> None:
    assert SHADER_PATH.is_file()
    shader = SHADER_PATH.read_text(encoding="utf-8")
    assert "params.perm_kind == 0u" in shader
    assert "params.output_transpose == 1u" in shader
    assert "Reshape [B, A, H, K] -> Transpose [B, H, K, A]" in shader
    assert "Reshape [B, A, H, K] -> Transpose [B, H, A, K]" in shader


def test_attention_layout_shader_compiles_to_spirv(tmp_path: Path) -> None:
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")

    output_path = tmp_path / "attention_layout.spv"
    result = subprocess.run(
        [glslang, "-V", str(SHADER_PATH), "-o", str(output_path)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert output_path.stat().st_size > 0


def test_embedded_attention_layout_spirv_array_exists() -> None:
    assert SPIRV_INCLUDE_PATH.is_file()
    content = SPIRV_INCLUDE_PATH.read_text(encoding="utf-8")
    assert "static constexpr uint32_t kAttentionLayoutMatMulSpirv[]" in content
    assert "0x07230203u" in content
