"""Prepare a combined rewritten Parakeet model with projection fusion and attention-layout rewrites."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from parakeet_run.vulkan_attention_block_island_fusion import (
    AttentionBlockIslandRewriteResult,
    rewrite_attention_block_island_model,
)
from parakeet_run.vulkan_attention_masked_softmax_fusion import (
    AttentionMaskedSoftmaxRewriteResult,
    rewrite_attention_masked_softmax_model,
)
from parakeet_run.vulkan_layer_island_fusion import LayerIslandRewriteResult, rewrite_layer_island_model
from parakeet_run.vulkan_projection_fusion import (
    ProjectionFusionRewriteResult,
    rewrite_projection_elementwise_fusion_model,
    rewrite_projection_multi_output_mul_fusion_model,
)
from parakeet_run.vulkan_reshape_transpose_frontier import (
    ReshapeTransposeRewriteResult,
    rewrite_reshape_transpose_frontier_model,
)
from parakeet_run.vulkan_residual_layernorm_fusion import (
    ResidualLayerNormRewriteResult,
    rewrite_residual_layernorm_fusion_model,
)


@dataclass(frozen=True)
class StackedVulkanRewriteResult:
    input_model_dir: Path
    output_model_dir: Path
    elementwise_rewrite: ProjectionFusionRewriteResult
    multi_output_rewrite: ProjectionFusionRewriteResult
    residual_layernorm_rewrite: ResidualLayerNormRewriteResult
    attention_layout_rewrite: ReshapeTransposeRewriteResult
    attention_masked_softmax_rewrite: AttentionMaskedSoftmaxRewriteResult
    layer_island_rewrite: LayerIslandRewriteResult
    attention_block_island_rewrite: AttentionBlockIslandRewriteResult


StackedRewritePreset = Literal["safe", "profile", "full-experimental"]
STACKED_REWRITE_PRESETS: tuple[StackedRewritePreset, ...] = ("safe", "profile", "full-experimental")


@dataclass(frozen=True)
class StackedVulkanRewritePresetConfig:
    include_elementwise_fusion: bool
    include_projection_add_fusion: bool
    include_dynamic_mul_fusion: bool
    include_multi_output_silu_fusion: bool
    include_residual_layernorm_fusion: bool
    include_attention_layout_fusion: bool
    include_attention_masked_softmax_fusion: bool
    include_layer_island_fusion: bool
    include_attention_block_island_fusion: bool


def stacked_vulkan_rewrite_preset_config(rewrite_preset: str = "safe") -> StackedVulkanRewritePresetConfig:
    """Resolve a named stacked rewrite preset to concrete rewrite toggles."""

    if rewrite_preset == "safe":
        return StackedVulkanRewritePresetConfig(
            include_elementwise_fusion=True,
            include_projection_add_fusion=False,
            include_dynamic_mul_fusion=False,
            include_multi_output_silu_fusion=True,
            include_residual_layernorm_fusion=False,
            include_attention_layout_fusion=True,
            include_attention_masked_softmax_fusion=False,
            include_layer_island_fusion=False,
            include_attention_block_island_fusion=False,
        )
    if rewrite_preset == "profile":
        return StackedVulkanRewritePresetConfig(
            include_elementwise_fusion=True,
            include_projection_add_fusion=True,
            include_dynamic_mul_fusion=False,
            include_multi_output_silu_fusion=True,
            include_residual_layernorm_fusion=True,
            include_attention_layout_fusion=True,
            include_attention_masked_softmax_fusion=False,
            include_layer_island_fusion=False,
            include_attention_block_island_fusion=False,
        )
    if rewrite_preset == "full-experimental":
        return StackedVulkanRewritePresetConfig(
            include_elementwise_fusion=True,
            include_projection_add_fusion=True,
            include_dynamic_mul_fusion=True,
            include_multi_output_silu_fusion=True,
            include_residual_layernorm_fusion=True,
            include_attention_layout_fusion=True,
            include_attention_masked_softmax_fusion=False,
            include_layer_island_fusion=False,
            include_attention_block_island_fusion=False,
        )
    raise ValueError(f"unknown Vulkan stacked rewrite preset: {rewrite_preset!r}")


def _default_bool(value: bool | None, default: bool) -> bool:
    return default if value is None else value


_LAYER_NODE_RE = re.compile(r"/layers\.(\d+)(?:/|$)")


def parse_layer_selection(selection: str | None) -> frozenset[int] | None:
    """Parse a comma-separated layer selector such as ``0,2,4-6``."""

    if selection is None or not selection.strip():
        return None
    layers: set[int] = set()
    for part in selection.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if start > end:
                raise ValueError(f"invalid descending layer range: {part!r}")
            layers.update(range(start, end + 1))
        else:
            layers.add(int(part))
    return frozenset(layers)


def _make_layer_node_filter(layer_selection: frozenset[int] | None):
    if layer_selection is None:
        return None

    def node_filter(name: str) -> bool:
        match = _LAYER_NODE_RE.search(name)
        return match is not None and int(match.group(1)) in layer_selection

    return node_filter


def _empty_projection_rewrite_result(input_model_path: Path, output_model_path: Path) -> ProjectionFusionRewriteResult:
    return ProjectionFusionRewriteResult(
        input_model_path=input_model_path,
        output_model_path=output_model_path,
        rewritten_nodes=0,
        rewritten_op_counts={},
        skipped_candidates=0,
        skipped_reasons={},
    )


def _empty_attention_rewrite_result(input_model_path: Path, output_model_path: Path) -> ReshapeTransposeRewriteResult:
    return ReshapeTransposeRewriteResult(
        input_model_path=input_model_path,
        output_model_path=output_model_path,
        rewritten_nodes=0,
        skipped_candidates=0,
        skipped_reasons={},
    )


def _empty_residual_layernorm_rewrite_result(
    input_model_path: Path, output_model_path: Path
) -> ResidualLayerNormRewriteResult:
    return ResidualLayerNormRewriteResult(
        input_model_path=input_model_path,
        output_model_path=output_model_path,
        rewritten_nodes=0,
        rewritten_op_counts={},
        skipped_candidates=0,
        skipped_reasons={},
    )


def _empty_attention_masked_softmax_rewrite_result(
    input_model_path: Path, output_model_path: Path
) -> AttentionMaskedSoftmaxRewriteResult:
    return AttentionMaskedSoftmaxRewriteResult(
        input_model_path=input_model_path,
        output_model_path=output_model_path,
        rewritten_nodes=0,
        rewritten_op_counts={},
        skipped_candidates=0,
        skipped_reasons={},
    )


def _empty_layer_island_rewrite_result(input_model_path: Path, output_model_path: Path) -> LayerIslandRewriteResult:
    return LayerIslandRewriteResult(
        input_model_path=input_model_path,
        output_model_path=output_model_path,
        rewritten_nodes=0,
        rewritten_op_counts={},
        skipped_candidates=0,
        skipped_reasons={},
    )


def _empty_attention_block_island_rewrite_result(
    input_model_path: Path, output_model_path: Path
) -> AttentionBlockIslandRewriteResult:
    return AttentionBlockIslandRewriteResult(
        input_model_path=input_model_path,
        output_model_path=output_model_path,
        rewritten_nodes=0,
        rewritten_op_counts={},
        skipped_candidates=0,
        skipped_reasons={},
    )


def _symlink_hardlink_or_copy(src: str, dst: str) -> None:
    resolved_src = str(Path(src).resolve())
    try:
        os.symlink(resolved_src, dst)
        return
    except OSError:
        pass
    _hardlink_or_copy(resolved_src, dst)


def _hardlink_or_copy(src: str, dst: str) -> None:
    resolved_src = str(Path(src).resolve())
    try:
        os.link(resolved_src, dst)
    except OSError:
        shutil.copy2(resolved_src, dst)


def prepare_stacked_vulkan_model_dir(
    model_dir: Path,
    output_dir: Path,
    *,
    encoder_source_model: Path | None = None,
    rewrite_preset: str = "safe",
    include_elementwise_fusion: bool | None = None,
    include_projection_add_fusion: bool | None = None,
    include_dynamic_mul_fusion: bool | None = None,
    include_multi_output_silu_fusion: bool | None = None,
    include_residual_layernorm_fusion: bool | None = None,
    include_attention_layout_fusion: bool | None = None,
    include_attention_masked_softmax_fusion: bool | None = None,
    include_layer_island_fusion: bool | None = None,
    include_attention_block_island_fusion: bool | None = None,
    include_layers: frozenset[int] | None = None,
) -> StackedVulkanRewriteResult:
    """Copy a model directory and apply the audited Vulkan rewrites in impact order.

    Rewrite order:
    1. single-output projection Add/Mul fusion
    2. multi-output SiLU projection fusion
    3. residual Add -> LayerNormalization rewrite
    4. attention-layout Reshape->Transpose->MatMul rewrite
    5. attention score Where->Softmax->Where rewrite
    6. large encoder-layer island rewrite
    7. large attention-block island rewrite
    """

    preset_config = stacked_vulkan_rewrite_preset_config(rewrite_preset)
    include_elementwise_fusion = _default_bool(include_elementwise_fusion, preset_config.include_elementwise_fusion)
    include_projection_add_fusion = _default_bool(
        include_projection_add_fusion, preset_config.include_projection_add_fusion
    )
    include_dynamic_mul_fusion = _default_bool(include_dynamic_mul_fusion, preset_config.include_dynamic_mul_fusion)
    include_multi_output_silu_fusion = _default_bool(
        include_multi_output_silu_fusion, preset_config.include_multi_output_silu_fusion
    )
    include_residual_layernorm_fusion = _default_bool(
        include_residual_layernorm_fusion, preset_config.include_residual_layernorm_fusion
    )
    include_attention_layout_fusion = _default_bool(
        include_attention_layout_fusion, preset_config.include_attention_layout_fusion
    )
    include_attention_masked_softmax_fusion = _default_bool(
        include_attention_masked_softmax_fusion, preset_config.include_attention_masked_softmax_fusion
    )
    include_layer_island_fusion = _default_bool(include_layer_island_fusion, preset_config.include_layer_island_fusion)
    include_attention_block_island_fusion = _default_bool(
        include_attention_block_island_fusion, preset_config.include_attention_block_island_fusion
    )

    node_name_filter = _make_layer_node_filter(include_layers)

    model_dir = model_dir.expanduser()
    output_dir = output_dir.expanduser()
    encoder_source_model = encoder_source_model.expanduser() if encoder_source_model is not None else None
    if not model_dir.is_dir():
        raise SystemExit(f"model_dir must be a directory: {model_dir}")
    if output_dir.exists():
        raise SystemExit(f"output_dir already exists: {output_dir}")
    if not (model_dir / "encoder-model.onnx").is_file():
        raise SystemExit(f"encoder-model.onnx not found under: {model_dir}")

    shutil.copytree(model_dir, output_dir, copy_function=_symlink_hardlink_or_copy)
    final_encoder_path = output_dir / "encoder-model.onnx"
    if encoder_source_model is None:
        # copytree uses hardlinks/symlinks for model artifacts to keep large external
        # data cheap. The ONNX graph file itself is rewritten in-place below, and ORT
        # validates external-data paths against the copied model directory, so break
        # links for both the graph file and its sidecar data blob if present.
        private_encoder_path = output_dir / ".encoder-model.onnx.private-copy"
        shutil.copy2(final_encoder_path, private_encoder_path)
        private_encoder_path.replace(final_encoder_path)
        final_encoder_data_path = final_encoder_path.with_name(final_encoder_path.name + ".data")
        if final_encoder_data_path.exists():
            private_encoder_data_path = output_dir / ".encoder-model.onnx.data.private-copy"
            shutil.copy2(final_encoder_data_path, private_encoder_data_path)
            private_encoder_data_path.replace(final_encoder_data_path)
    if encoder_source_model is not None:
        if not encoder_source_model.is_file():
            raise SystemExit(f"encoder_source_model must be a file: {encoder_source_model}")
        final_encoder_path.unlink(missing_ok=True)
        shutil.copy2(encoder_source_model, final_encoder_path)
        source_data = encoder_source_model.with_name(encoder_source_model.name + ".data")
        target_data = final_encoder_path.with_name(final_encoder_path.name + ".data")
        if source_data.exists():
            target_data.unlink(missing_ok=True)
            _hardlink_or_copy(str(source_data), str(target_data))

    with tempfile.TemporaryDirectory(prefix="parakeet-stacked-rewrite-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        stage1_path = tmp_path / "encoder-stage1.onnx"
        stage2_path = tmp_path / "encoder-stage2.onnx"

        stage0_source = final_encoder_path
        if include_elementwise_fusion:
            include_ops = {"Mul"}
            if include_projection_add_fusion:
                include_ops.add("Add")
            elementwise_rewrite = rewrite_projection_elementwise_fusion_model(
                stage0_source,
                stage1_path,
                include_ops=include_ops,
                fuse_dynamic_mul=include_dynamic_mul_fusion,
                node_name_filter=node_name_filter,
            )
            stage1_source: Path = stage1_path if elementwise_rewrite.rewritten_nodes > 0 else stage0_source
        else:
            elementwise_rewrite = _empty_projection_rewrite_result(stage0_source, stage1_path)
            stage1_source = stage0_source

        if include_multi_output_silu_fusion:
            multi_output_rewrite = rewrite_projection_multi_output_mul_fusion_model(
                stage1_source, stage2_path, node_name_filter=node_name_filter
            )
            stage2_source: Path = stage2_path if multi_output_rewrite.rewritten_nodes > 0 else stage1_source
        else:
            multi_output_rewrite = _empty_projection_rewrite_result(stage1_source, stage2_path)
            stage2_source = stage1_source

        residual_layernorm_path = tmp_path / "encoder-residual-layernorm.onnx"
        if include_residual_layernorm_fusion:
            residual_layernorm_rewrite = rewrite_residual_layernorm_fusion_model(
                stage2_source, residual_layernorm_path, node_name_filter=node_name_filter
            )
            stage3_source: Path = (
                residual_layernorm_path if residual_layernorm_rewrite.rewritten_nodes > 0 else stage2_source
            )
        else:
            residual_layernorm_rewrite = _empty_residual_layernorm_rewrite_result(
                stage2_source, residual_layernorm_path
            )
            stage3_source = stage2_source

        attention_layout_path = tmp_path / "encoder-attention-layout.onnx"
        if include_attention_layout_fusion:
            attention_layout_rewrite = rewrite_reshape_transpose_frontier_model(
                stage3_source, attention_layout_path, node_name_filter=node_name_filter
            )
            stage4_source: Path = (
                attention_layout_path if attention_layout_rewrite.rewritten_nodes > 0 else stage3_source
            )
        else:
            attention_layout_rewrite = _empty_attention_rewrite_result(stage3_source, attention_layout_path)
            stage4_source = stage3_source

        attention_masked_softmax_path = tmp_path / "encoder-attention-masked-softmax.onnx"
        if include_attention_masked_softmax_fusion:
            attention_masked_softmax_rewrite = rewrite_attention_masked_softmax_model(
                stage4_source, attention_masked_softmax_path, node_name_filter=node_name_filter
            )
            stage5_source: Path = (
                attention_masked_softmax_path if attention_masked_softmax_rewrite.rewritten_nodes > 0 else stage4_source
            )
        else:
            attention_masked_softmax_rewrite = _empty_attention_masked_softmax_rewrite_result(
                stage4_source, attention_masked_softmax_path
            )
            stage5_source = stage4_source

        layer_island_path = tmp_path / "encoder-layer-island.onnx"
        if include_layer_island_fusion:
            data_base = final_encoder_path.with_name(final_encoder_path.name + ".data")
            stage5_data = stage5_source.with_name(final_encoder_path.name + ".data")
            if data_base.exists() and not stage5_data.exists():
                shutil.copy2(data_base, stage5_data)
            layer_island_rewrite = rewrite_layer_island_model(
                stage5_source, layer_island_path, node_name_filter=node_name_filter
            )
            stage6_source: Path = layer_island_path if layer_island_rewrite.rewritten_nodes > 0 else stage5_source
        else:
            layer_island_rewrite = _empty_layer_island_rewrite_result(stage5_source, layer_island_path)
            stage6_source = stage5_source

        if include_attention_block_island_fusion:
            attention_block_island_rewrite = rewrite_attention_block_island_model(
                stage6_source, final_encoder_path, node_name_filter=node_name_filter
            )
            if attention_block_island_rewrite.rewritten_nodes == 0 and stage6_source != final_encoder_path:
                shutil.copy2(stage6_source, final_encoder_path)
        else:
            if stage6_source != final_encoder_path:
                shutil.copy2(stage6_source, final_encoder_path)
            attention_block_island_rewrite = _empty_attention_block_island_rewrite_result(
                stage6_source, final_encoder_path
            )

    return StackedVulkanRewriteResult(
        input_model_dir=model_dir,
        output_model_dir=output_dir,
        elementwise_rewrite=elementwise_rewrite,
        multi_output_rewrite=multi_output_rewrite,
        residual_layernorm_rewrite=residual_layernorm_rewrite,
        attention_layout_rewrite=attention_layout_rewrite,
        attention_masked_softmax_rewrite=attention_masked_softmax_rewrite,
        layer_island_rewrite=layer_island_rewrite,
        attention_block_island_rewrite=attention_block_island_rewrite,
    )
