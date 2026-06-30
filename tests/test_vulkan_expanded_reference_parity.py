from __future__ import annotations

from pathlib import Path

import pytest

from parakeet_run.vulkan_expanded_reference_parity import (
    create_deterministic_reference_inputs,
    verify_expanded_reference_parity,
)
from parakeet_run.vulkan_layer_island_fusion import rewrite_layer_island_model


@pytest.fixture
def layer_island_candidate_model_dir(tmp_path: Path) -> Path:
    module_path = Path(__file__).with_name("test_vulkan_layer_island_fusion.py")
    spec = __import__("importlib.util").util.spec_from_file_location("_test_vulkan_layer_island_fusion", module_path)
    assert spec is not None and spec.loader is not None
    module = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._write_synthetic_layer_candidate_model_dir(tmp_path)


def test_create_deterministic_reference_inputs_uses_concrete_model_inputs(
    layer_island_candidate_model_dir: Path,
) -> None:
    feeds = create_deterministic_reference_inputs(layer_island_candidate_model_dir)

    assert tuple(feeds) == ("x", "pos_enc", "attn_mask", "conv_mask")
    assert feeds["x"].shape == (1, 4, 1024)
    assert feeds["pos_enc"].shape == (1, 7, 1024)
    assert feeds["attn_mask"].shape == (1, 4, 4)
    assert feeds["conv_mask"].shape == (1, 4)
    assert feeds["attn_mask"].dtype == bool
    assert feeds["conv_mask"].dtype == bool


def test_verify_expanded_reference_parity_matches_layer_island_rewrite(
    layer_island_candidate_model_dir: Path, tmp_path: Path
) -> None:
    pytest.importorskip("onnxruntime")

    rewritten_dir = tmp_path / "rewritten"
    rewritten_dir.mkdir()
    rewrite_layer_island_model(layer_island_candidate_model_dir, rewritten_dir / "encoder-model.onnx")

    report = verify_expanded_reference_parity(layer_island_candidate_model_dir, rewritten_dir)

    assert report.output_shapes == ((1, 4, 1024),)
    assert report.max_abs_errors == (0.0,)
    assert report.input_names == ("x", "pos_enc", "attn_mask", "conv_mask")


def test_create_deterministic_reference_inputs_supports_symbolic_audio_signal_shapes(tmp_path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    model_path = tmp_path / "symbolic-audio-signal.onnx"
    graph = helper.make_graph(
        [helper.make_node("Identity", ["audio_signal"], ["y"], name="identity")],
        "symbolic-audio-signal",
        [
            helper.make_tensor_value_info(
                "audio_signal",
                TensorProto.FLOAT,
                ["audio_signal_dynamic_axes_1", 128, "audio_signal_dynamic_axes_2"],
            ),
            helper.make_tensor_value_info("length", TensorProto.INT64, ["length_dynamic_axes_1"]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["audio_signal_dynamic_axes_1", 128, 16])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)])
    onnx.save(model, model_path)

    feeds = create_deterministic_reference_inputs(model_path, batch=2, frames=16)

    assert feeds["audio_signal"].shape == (2, 128, 16)
    assert feeds["length"].shape == (2,)
    assert feeds["length"].tolist() == [16, 16]
