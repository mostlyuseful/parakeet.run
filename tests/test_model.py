from __future__ import annotations

import os
from pathlib import Path

import pytest

from parakeet_run.config import Precision
from parakeet_run.model import (
    create_cpu_session,
    discover_onnx_models,
    format_model_contract,
    inspect_cpu_model,
    select_onnx_model,
)


def ort_sample_model() -> Path:
    import onnxruntime.datasets as datasets

    model_path = Path(datasets.__file__).parent / "sigmoid.onnx"
    if not model_path.exists():
        pytest.skip("ONNX Runtime sample model is unavailable")
    return model_path


def test_discover_onnx_models_recursively_and_infers_precision(tmp_path: Path) -> None:
    fp32_model = tmp_path / "encoder.onnx"
    int8_model = tmp_path / "quant" / "decoder_int8.onnx"
    fp32_model.write_bytes(b"not a real model")
    int8_model.parent.mkdir()
    int8_model.write_bytes(b"not a real model")

    models = discover_onnx_models(tmp_path)

    assert [(model.path, model.precision) for model in models] == [
        (fp32_model, Precision.fp32),
        (int8_model, Precision.int8),
    ]


def test_select_onnx_model_by_precision(tmp_path: Path) -> None:
    fp32_model = tmp_path / "model.onnx"
    int8_model = tmp_path / "model-int8.onnx"
    fp32_model.write_bytes(b"not a real model")
    int8_model.write_bytes(b"not a real model")

    assert select_onnx_model(tmp_path, Precision.fp32).path == fp32_model
    assert select_onnx_model(tmp_path, Precision.int8).path == int8_model


def test_create_cpu_session_and_format_contract_with_ort_sample_model() -> None:
    model_file = select_onnx_model(ort_sample_model(), Precision.fp32)

    session = create_cpu_session(model_file)
    contract = inspect_cpu_model(model_file.path, Precision.fp32)
    formatted = format_model_contract(contract)

    assert "CPUExecutionProvider" in session.get_providers()
    assert contract.inputs
    assert contract.outputs
    assert "inputs:" in formatted
    assert "outputs:" in formatted


@pytest.mark.skipif(
    not os.environ.get("PARAKEET_TEST_MODEL_PATH"),
    reason="set PARAKEET_TEST_MODEL_PATH to validate a downloaded Parakeet ONNX directory",
)
def test_create_cpu_session_for_downloaded_parakeet_model() -> None:
    contract = inspect_cpu_model(
        Path(os.environ["PARAKEET_TEST_MODEL_PATH"]),
        Precision(os.environ.get("PARAKEET_TEST_PRECISION", Precision.fp32.value)),
    )

    assert "CPUExecutionProvider" in contract.providers
    assert contract.inputs
    assert contract.outputs
