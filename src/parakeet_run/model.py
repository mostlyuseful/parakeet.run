"""ONNX model discovery and CPU session contract helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parakeet_run.config import Precision
from parakeet_run.errors import ModelInputError

INT8_NAME_HINTS = ("int8", "q8", "quant")


@dataclass(frozen=True)
class ModelFile:
    """A discovered ONNX model file."""

    path: Path
    precision: Precision


@dataclass(frozen=True)
class GraphValueInfo:
    """ONNX graph input/output metadata exposed by ONNX Runtime."""

    name: str
    type: str
    shape: tuple[Any, ...]


@dataclass(frozen=True)
class ModelContract:
    """Selected model file and graph I/O contract."""

    model_file: ModelFile
    providers: tuple[str, ...]
    inputs: tuple[GraphValueInfo, ...]
    outputs: tuple[GraphValueInfo, ...]


def _is_int8_name(path: Path) -> bool:
    name = path.as_posix().lower()
    return any(hint in name for hint in INT8_NAME_HINTS)


def infer_precision(path: Path) -> Precision:
    """Infer model precision from a filename/path convention."""

    if _is_int8_name(path):
        return Precision.int8
    return Precision.fp32


def discover_onnx_models(model_path: Path) -> tuple[ModelFile, ...]:
    """Recursively discover ONNX files in a local Hugging Face model directory."""

    root = model_path.expanduser()
    if not root.exists():
        raise ModelInputError(
            f"model path does not exist: {root}. Download the ONNX model with "
            "`uvx --with=huggingface_hub hf download istupakov/parakeet-tdt-0.6b-v3-onnx` "
            "and pass the local directory with --model-path."
        )
    if root.is_file():
        candidates = (root,) if root.suffix.lower() == ".onnx" else ()
    else:
        candidates = tuple(sorted(root.rglob("*.onnx")))

    if not candidates:
        raise ModelInputError(
            f"no .onnx files found under model path: {root}. Expected files like encoder-model.onnx and "
            "decoder_joint-model.onnx from the Hugging Face ONNX export."
        )

    return tuple(ModelFile(path=path, precision=infer_precision(path)) for path in candidates)


def select_onnx_model(model_path: Path, precision: Precision) -> ModelFile:
    """Select one ONNX model file for the requested precision."""

    models = discover_onnx_models(model_path)
    matches = tuple(model for model in models if model.precision is precision)

    if precision is Precision.fp32 and not matches and len(models) == 1:
        # Many HF exports do not mark the default full-precision ONNX filename.
        return models[0]

    if not matches:
        available = ", ".join(f"{model.path} ({model.precision.value})" for model in models)
        raise ModelInputError(
            f"no {precision.value} ONNX model found under {model_path}; available models: {available}"
        )

    return sorted(matches, key=lambda model: (len(model.path.parts), model.path.as_posix()))[0]


def create_cpu_session(model_file: ModelFile):
    """Create an ONNX Runtime CPU session for a selected model file."""

    import onnxruntime as ort

    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime CPUExecutionProvider is not available")

    return ort.InferenceSession(
        str(model_file.path),
        providers=["CPUExecutionProvider"],
    )


def _value_info(value: Any) -> GraphValueInfo:
    shape = tuple("?" if dim is None else dim for dim in value.shape)
    return GraphValueInfo(name=value.name, type=value.type, shape=shape)


def inspect_cpu_model(model_path: Path, precision: Precision) -> ModelContract:
    """Select a model, create a CPU session, and return its graph contract."""

    model_file = select_onnx_model(model_path, precision)
    session = create_cpu_session(model_file)
    return ModelContract(
        model_file=model_file,
        providers=tuple(session.get_providers()),
        inputs=tuple(_value_info(value) for value in session.get_inputs()),
        outputs=tuple(_value_info(value) for value in session.get_outputs()),
    )


def format_model_contract(contract: ModelContract) -> str:
    """Format model contract metadata for humans."""

    lines = [
        f"model: {contract.model_file.path}",
        f"precision: {contract.model_file.precision.value}",
        f"providers: {', '.join(contract.providers)}",
        "inputs:",
    ]
    lines.extend(f"  - name={value.name} type={value.type} shape={list(value.shape)}" for value in contract.inputs)
    lines.append("outputs:")
    lines.extend(f"  - name={value.name} type={value.type} shape={list(value.shape)}" for value in contract.outputs)
    return "\n".join(lines)
