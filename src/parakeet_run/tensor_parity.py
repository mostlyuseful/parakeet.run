"""Diagnostic ONNX boundary tensor capture and parity helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from parakeet_run.config import Precision, Provider
from parakeet_run.nemo_baseline import sha256_file
from parakeet_run.onnx_backend import load_parakeet_onnx_asr_model
from parakeet_run.providers import resolve_onnxruntime_providers
from parakeet_run.text_metrics import normalize_transcript

TENSOR_BASELINE_SCHEMA_VERSION = 1
DEFAULT_TENSOR_ATOL = 1e-4
DEFAULT_TENSOR_RTOL = 1e-4
DEFAULT_MODEL_ID = "nemo-parakeet-tdt-0.6b-v3"


@dataclass(frozen=True)
class BoundaryCapture:
    """Captured tensors at stable ONNX/onnx-asr boundaries."""

    metadata: dict[str, Any]
    tensors: dict[str, npt.NDArray[Any]]


@dataclass(frozen=True)
class TensorComparison:
    """Comparison result for one tensor."""

    name: str
    expected_shape: tuple[int, ...]
    actual_shape: tuple[int, ...]
    max_abs_diff: float | None
    mean_abs_diff: float | None
    worst_index: tuple[int, ...] | None
    passed: bool
    reason: str | None = None


def _tensor_metadata(tensors: dict[str, npt.NDArray[Any]]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "dtype": str(array.dtype),
            "shape": list(array.shape),
        }
        for name, array in tensors.items()
    }


def _load_onnx_asr_model(*, model_path: Path, precision: Precision, provider: Provider):
    provider_selection = resolve_onnxruntime_providers(provider)
    providers = list(provider_selection.providers)

    return load_parakeet_onnx_asr_model(model_path=model_path, precision=precision, providers=providers)


def capture_onnx_boundary_tensors(
    *,
    audio_path: Path,
    model_path: Path,
    precision: Precision = Precision.fp32,
    provider: Provider = Provider.cpu,
) -> BoundaryCapture:
    """Capture available ONNX graph boundary tensors for one audio fixture.

    `onnx-asr` currently exposes the production model as an adapter with private
    ASR/preprocessor/session attributes. The stable boundaries available without
    reimplementing the pipeline are the loaded waveform, preprocessor/log-mel
    output, encoder input lengths, raw encoder ONNX output, transposed encoder
    output consumed by decoding, a first decoder/joint step, and greedy token IDs.
    """

    adapter = _load_onnx_asr_model(model_path=model_path, precision=precision, provider=provider)

    from onnx_asr.utils import read_wav_files

    waveforms, waveforms_lens, sample_rate = read_wav_files(audio_path)
    waveforms, waveforms_lens = adapter.resampler(waveforms, waveforms_lens, sample_rate)

    asr = adapter.asr
    features, features_lens = asr._preprocessor(waveforms, waveforms_lens)
    raw_encoder_outputs, encoder_lengths = asr._encoder.run(
        ["outputs", "encoded_lengths"],
        {"audio_signal": features, "length": features_lens},
    )
    encoder_outputs = raw_encoder_outputs.transpose(0, 2, 1)

    first_decoder_logits, first_decoder_step, first_decoder_state = asr._decode(
        [],
        asr._create_state(),
        encoder_outputs[0, 0],
    )
    decoded = next(asr._decoding(encoder_outputs, encoder_lengths), None)
    if decoded:
        token_ids_raw = decoded[0]
        token_timestamps_raw = decoded[1]
    else:
        token_ids_raw = []
        token_timestamps_raw = []
    token_ids_arr = np.asarray(token_ids_raw, dtype=np.int64)
    token_timestamps_arr = (
        np.asarray(token_timestamps_raw, dtype=np.int64)
        if token_timestamps_raw is not None
        else np.asarray([], dtype=np.int64)
    )
    transcript = asr._decode_tokens(token_ids_arr.tolist(), token_timestamps_arr.tolist(), None).text

    tensors: dict[str, npt.NDArray[Any]] = {
        "waveforms": np.asarray(waveforms),
        "waveforms_lens": np.asarray(waveforms_lens),
        "features": np.asarray(features),
        "features_lens": np.asarray(features_lens),
        "encoder_outputs_raw": np.asarray(raw_encoder_outputs),
        "encoder_outputs": np.asarray(encoder_outputs),
        "encoder_lengths": np.asarray(encoder_lengths),
        "decoder_first_logits": np.asarray(first_decoder_logits),
        "decoder_first_step": np.asarray([first_decoder_step], dtype=np.int64),
        "decoder_first_state_1": np.asarray(first_decoder_state[0]),
        "decoder_first_state_2": np.asarray(first_decoder_state[1]),
        "token_ids": token_ids_arr,
        "token_timestamps": token_timestamps_arr,
    }
    metadata: dict[str, Any] = {
        "schema_version": TENSOR_BASELINE_SCHEMA_VERSION,
        "source": {
            "kind": "onnx-asr-debug-capture",
            "note": (
                "Captured from ONNX graph boundaries exposed by onnx-asr; "
                "refresh with NeMo-derived tensors when available."
            ),
        },
        "model_id": DEFAULT_MODEL_ID,
        "model_path": str(model_path),
        "precision": precision.value,
        "provider": provider.value,
        "audio_path": str(audio_path),
        "audio_id": audio_path.stem,
        "audio_sha256": sha256_file(audio_path),
        "sample_rate": int(sample_rate),
        "raw_transcript": transcript,
        "normalized_transcript": normalize_transcript(transcript),
        "covered_boundaries": [
            "waveforms",
            "preprocessor/log-mel features",
            "encoder input lengths",
            "encoder ONNX outputs",
            "decoder/joint first-step logits/state",
            "greedy token IDs/timestamps",
        ],
        "unavailable_boundaries": [
            "NeMo internal Conformer layer tensors",
            "subsampling internals",
            "per-step full decoder/joint logits",
            "CTC head outputs for TDT export",
        ],
        "tensors": _tensor_metadata(tensors),
    }
    return BoundaryCapture(metadata=metadata, tensors=tensors)


def write_tensor_baseline(*, metadata_path: Path, npz_path: Path, capture: BoundaryCapture) -> None:
    """Write tensor baseline metadata JSON plus compressed NPZ arrays."""

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path, **capture.tensors)
    metadata = dict(capture.metadata)
    try:
        metadata["npz_path"] = str(npz_path.resolve().relative_to(metadata_path.parent.resolve()))
    except ValueError:
        metadata["npz_path"] = str(npz_path)
    metadata["tensors"] = _tensor_metadata(capture.tensors)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_tensor_baseline(metadata_path: Path) -> BoundaryCapture:
    """Load a tensor baseline from metadata JSON and its companion NPZ."""

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(metadata["schema_version"]) != TENSOR_BASELINE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported tensor baseline schema version {metadata['schema_version']}; "
            f"expected {TENSOR_BASELINE_SCHEMA_VERSION}"
        )
    npz_path = Path(metadata["npz_path"])
    if not npz_path.is_absolute():
        npz_path = metadata_path.parent / npz_path
    with np.load(npz_path) as loaded:
        tensors = {name: np.asarray(loaded[name]) for name in loaded.files}
    return BoundaryCapture(metadata=metadata, tensors=tensors)


def compare_tensors(
    *,
    expected: dict[str, npt.NDArray[Any]],
    actual: dict[str, npt.NDArray[Any]],
    atol: float = DEFAULT_TENSOR_ATOL,
    rtol: float = DEFAULT_TENSOR_RTOL,
) -> list[TensorComparison]:
    """Compare expected and actual tensor maps with explicit diagnostics."""

    comparisons: list[TensorComparison] = []
    for name, expected_array in expected.items():
        if name not in actual:
            comparisons.append(
                TensorComparison(
                    name=name,
                    expected_shape=tuple(expected_array.shape),
                    actual_shape=(),
                    max_abs_diff=None,
                    mean_abs_diff=None,
                    worst_index=None,
                    passed=False,
                    reason="missing actual tensor",
                )
            )
            continue
        actual_array = actual[name]
        expected_shape = tuple(expected_array.shape)
        actual_shape = tuple(actual_array.shape)
        if expected_shape != actual_shape:
            comparisons.append(
                TensorComparison(
                    name=name,
                    expected_shape=expected_shape,
                    actual_shape=actual_shape,
                    max_abs_diff=None,
                    mean_abs_diff=None,
                    worst_index=None,
                    passed=False,
                    reason="shape mismatch",
                )
            )
            continue

        diff = np.abs(actual_array.astype(np.float64) - expected_array.astype(np.float64))
        max_abs_diff = float(diff.max()) if diff.size else 0.0
        mean_abs_diff = float(diff.mean()) if diff.size else 0.0
        worst_index = tuple(int(i) for i in np.unravel_index(int(diff.argmax()), diff.shape)) if diff.size else ()
        passed = bool(np.allclose(actual_array, expected_array, atol=atol, rtol=rtol))
        comparisons.append(
            TensorComparison(
                name=name,
                expected_shape=expected_shape,
                actual_shape=actual_shape,
                max_abs_diff=max_abs_diff,
                mean_abs_diff=mean_abs_diff,
                worst_index=worst_index,
                passed=passed,
                reason=None if passed else f"values differ beyond atol={atol} rtol={rtol}",
            )
        )

    for name, actual_array in actual.items():
        if name not in expected:
            comparisons.append(
                TensorComparison(
                    name=name,
                    expected_shape=(),
                    actual_shape=tuple(actual_array.shape),
                    max_abs_diff=None,
                    mean_abs_diff=None,
                    worst_index=None,
                    passed=False,
                    reason="unexpected actual tensor",
                )
            )
    return comparisons


def format_tensor_comparison_failures(comparisons: list[TensorComparison]) -> str:
    """Format failed tensor comparisons for pytest assertion output."""

    failures = [comparison for comparison in comparisons if not comparison.passed]
    if not failures:
        return "all tensor comparisons passed"
    lines = ["ONNX boundary tensor parity failed"]
    for failure in failures:
        lines.extend(
            [
                f"tensor: {failure.name}",
                f"  reason: {failure.reason}",
                f"  expected shape: {failure.expected_shape}",
                f"  actual shape: {failure.actual_shape}",
                f"  max abs diff: {failure.max_abs_diff}",
                f"  mean abs diff: {failure.mean_abs_diff}",
                f"  worst index: {failure.worst_index}",
            ]
        )
    return "\n".join(lines)
