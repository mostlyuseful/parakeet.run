"""Shared contract helpers for the first Vulkan encoder attention-block island."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

try:
    import onnx
except ImportError:  # pragma: no cover
    onnx = None  # type: ignore[assignment]

VULKAN_ENCODER_ATTENTION_BLOCK_INPUT_COUNT = 14
VULKAN_ENCODER_ATTENTION_BLOCK_INPUT_NAMES = (
    "x",
    "pos_enc",
    "attn_mask",
    "norm_self_att_weight",
    "norm_self_att_bias",
    "linear_q_weight",
    "linear_k_weight",
    "linear_v_weight",
    "linear_pos_weight",
    "pos_bias_u",
    "pos_bias_v",
    "out_proj_weight",
    "norm_conv_weight",
    "norm_conv_bias",
)


@dataclass(frozen=True)
class VulkanEncoderAttentionBlockContract:
    hidden_size: int = 1024
    num_heads: int = 8
    head_size: int = 128
    score_scale: float = 11.313708
    softmax_axis: int = -1
    mask_fill_value: float = -10000.0
    mask_zero_value: float = 0.0

    def validate(self) -> "VulkanEncoderAttentionBlockContract":
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if self.head_size <= 0:
            raise ValueError("head_size must be positive")
        if self.hidden_size != self.num_heads * self.head_size:
            raise ValueError("hidden_size must equal num_heads * head_size for the audited attention-block contract")
        if self.softmax_axis != -1:
            raise ValueError("softmax_axis must be -1 for the audited attention-block contract")
        return self

    def as_attributes(self) -> dict[str, int | float]:
        self.validate()
        return {
            "hidden_size": self.hidden_size,
            "num_heads": self.num_heads,
            "head_size": self.head_size,
            "score_scale": self.score_scale,
            "softmax_axis": self.softmax_axis,
            "mask_fill_value": self.mask_fill_value,
            "mask_zero_value": self.mask_zero_value,
        }


def build_vulkan_encoder_attention_block_node(
    *,
    inputs: tuple[str, ...] | list[str],
    output: str,
    name: str,
    contract: VulkanEncoderAttentionBlockContract | None = None,
) -> Any:
    if onnx is None:
        raise RuntimeError("onnx is required to build VulkanEncoderAttentionBlock nodes")

    normalized_inputs = tuple(inputs)
    if len(normalized_inputs) != VULKAN_ENCODER_ATTENTION_BLOCK_INPUT_COUNT:
        raise ValueError(
            "VulkanEncoderAttentionBlock requires "
            f"{VULKAN_ENCODER_ATTENTION_BLOCK_INPUT_COUNT} inputs, got {len(normalized_inputs)}"
        )

    resolved_contract = (contract or VulkanEncoderAttentionBlockContract()).validate()
    return onnx.helper.make_node(
        "VulkanEncoderAttentionBlock",
        list(normalized_inputs),
        [output],
        name=name,
        domain="com.microsoft",
        **resolved_contract.as_attributes(),
    )
