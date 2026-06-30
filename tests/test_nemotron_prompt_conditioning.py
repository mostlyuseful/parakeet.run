from __future__ import annotations

import numpy as np
import pytest

from parakeet_run.nemotron_onnx_backend import (
    NemotronConformerStreamingRnnt,
    NemotronPromptKernel,
    _NemotronPromptConditioningOrt,
)


def test_apply_prompt_conditioning_matches_explicit_two_layer_mlp_contract() -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._prompt_kernel = NemotronPromptKernel(
        prompt_id=1,
        num_prompts=3,
        enc_hidden=2,
        weight1=np.array(
            [
                [1.0, 0.0, 0.0, 1.0, 2.0],
                [0.0, 1.0, 3.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        bias1=np.array([0.5, -0.5], dtype=np.float32),
        weight2=np.array(
            [
                [1.0, 2.0],
                [3.0, 4.0],
            ],
            dtype=np.float32,
        ),
        bias2=np.array([0.25, -0.75], dtype=np.float32),
    )

    encoded = np.array([[[2.0, 5.0]]], dtype=np.float32)
    result = runtime._apply_prompt_conditioning(encoded)

    prompt = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    concat = np.concatenate([encoded[0, 0], prompt]).astype(np.float32)
    hidden = np.maximum(runtime._prompt_kernel.weight1 @ concat + runtime._prompt_kernel.bias1, 0.0)
    expected = runtime._prompt_kernel.weight2 @ hidden + runtime._prompt_kernel.bias2

    np.testing.assert_allclose(result[0, 0], expected, rtol=0.0, atol=1e-6)


def test_apply_prompt_conditioning_to_valid_frames_trims_invalid_padding() -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._prompt_kernel = NemotronPromptKernel(
        prompt_id=0,
        num_prompts=1,
        enc_hidden=2,
        weight1=np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        bias1=np.zeros((1,), dtype=np.float32),
        weight2=np.array([[2.0], [3.0]], dtype=np.float32),
        bias2=np.zeros((2,), dtype=np.float32),
    )
    encoded = np.arange(1 * 5 * 2, dtype=np.float32).reshape(1, 5, 2)

    result = runtime._apply_prompt_conditioning_to_valid_frames(encoded, np.array([3], dtype=np.int64))

    assert result.shape == (1, 3, 2)
    expected = runtime._apply_prompt_conditioning(encoded[:, :3, :])
    np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-6)


def test_prompt_conditioning_ort_graph_matches_python_mlp() -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._prompt_kernel = NemotronPromptKernel(
        prompt_id=1,
        num_prompts=3,
        enc_hidden=2,
        weight1=np.array(
            [
                [1.0, 0.0, 0.0, 1.0, 2.0],
                [0.0, 1.0, 3.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        bias1=np.array([0.5, -0.5], dtype=np.float32),
        weight2=np.array(
            [
                [1.0, 2.0],
                [3.0, 4.0],
            ],
            dtype=np.float32,
        ),
        bias2=np.array([0.25, -0.75], dtype=np.float32),
    )
    encoded = np.array([[[2.0, 5.0], [3.0, 7.0]]], dtype=np.float32)

    expected = runtime._apply_prompt_conditioning(encoded)
    result = _NemotronPromptConditioningOrt(kernel=runtime._prompt_kernel).run(encoded)

    np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-6)


def test_apply_prompt_conditioning_is_noop_without_prompt_kernel() -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._prompt_kernel = None
    encoded = np.arange(6, dtype=np.float32).reshape(1, 3, 2)

    result = runtime._apply_prompt_conditioning(encoded)

    np.testing.assert_array_equal(result, encoded)


def test_apply_prompt_conditioning_rejects_unexpected_hidden_size() -> None:
    runtime = NemotronConformerStreamingRnnt.__new__(NemotronConformerStreamingRnnt)
    runtime._prompt_kernel = NemotronPromptKernel(
        prompt_id=0,
        num_prompts=2,
        enc_hidden=4,
        weight1=np.zeros((2, 6), dtype=np.float32),
        bias1=np.zeros((2,), dtype=np.float32),
        weight2=np.zeros((4, 2), dtype=np.float32),
        bias2=np.zeros((4,), dtype=np.float32),
    )

    with pytest.raises(RuntimeError, match="unexpected Nemotron encoder output shape before prompt conditioning"):
        runtime._apply_prompt_conditioning(np.zeros((1, 2, 3), dtype=np.float32))
