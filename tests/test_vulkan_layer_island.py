from __future__ import annotations

import pytest

from parakeet_run.vulkan_layer_island import (
    VULKAN_ENCODER_LAYER_BLOCK_INPUT_COUNT,
    VulkanEncoderLayerBlockContract,
    build_vulkan_encoder_layer_block_node,
)


def test_layer_island_contract_defaults_match_audited_plan() -> None:
    contract = VulkanEncoderLayerBlockContract().validate()

    assert contract.hidden_size == 1024
    assert contract.num_heads == 8
    assert contract.head_size == 128
    assert contract.ffn_hidden_size == 4096
    assert contract.score_scale == pytest.approx(11.313708)
    assert contract.softmax_axis == -1
    assert contract.mask_fill_value == pytest.approx(-10000.0)
    assert contract.mask_zero_value == pytest.approx(0.0)


def test_layer_island_contract_rejects_mismatched_hidden_shape() -> None:
    with pytest.raises(ValueError, match=r"hidden_size must equal num_heads \* head_size"):
        VulkanEncoderLayerBlockContract(hidden_size=1024, num_heads=7, head_size=128).validate()


def test_build_layer_island_node_emits_expected_custom_op() -> None:
    onnx = pytest.importorskip("onnx")

    inputs = tuple(f"input_{index}" for index in range(VULKAN_ENCODER_LAYER_BLOCK_INPUT_COUNT))
    node = build_vulkan_encoder_layer_block_node(
        inputs=inputs,
        output="y",
        name="layer0__VulkanEncoderLayerBlock",
    )

    assert node.op_type == "VulkanEncoderLayerBlock"
    assert node.domain == "com.microsoft"
    assert list(node.input) == list(inputs)
    assert list(node.output) == ["y"]

    attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
    assert attrs["hidden_size"] == 1024
    assert attrs["num_heads"] == 8
    assert attrs["head_size"] == 128
    assert attrs["ffn_hidden_size"] == 4096
    assert attrs["score_scale"] == pytest.approx(11.313708)
    assert attrs["softmax_axis"] == -1
    assert attrs["mask_fill_value"] == pytest.approx(-10000.0)
    assert attrs["mask_zero_value"] == pytest.approx(0.0)


def test_build_layer_island_node_requires_exact_input_arity() -> None:
    pytest.importorskip("onnx")

    with pytest.raises(ValueError, match="requires 29 inputs"):
        build_vulkan_encoder_layer_block_node(
            inputs=("x", "pos_enc"),
            output="y",
            name="bad_layer_island",
        )
