from __future__ import annotations

import json
import threading
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from parakeet_run.errors import AudioInputError, ModelInputError
from parakeet_run.nemotron_model import validate_nemotron_runtime_dir


@dataclass(frozen=True)
class NemotronNemoBatchAdapter:
    model: Any
    prompt_id: int
    blank_id: int
    lock: threading.Lock

    def recognize(self, input_path: str) -> str:
        from parakeet_run.optional_deps import require_torch

        torch = require_torch(purpose="Nemotron NeMo batch transcription")
        audio = _load_pcm_wav(Path(input_path))
        signal = torch.from_numpy(audio).unsqueeze(0)
        signal_length = torch.tensor([signal.shape[1]], dtype=torch.int64)
        prompt_indices = torch.tensor([self.prompt_id], dtype=torch.long)
        with self.lock, torch.no_grad():
            processed_signal, processed_signal_length = self.model.preprocessor(
                input_signal=signal,
                length=signal_length,
            )
            encoded, encoded_length = self.model.forward(
                processed_signal=processed_signal,
                processed_signal_length=processed_signal_length,
                prompt_indices=prompt_indices,
            )
            hypotheses = self.model.decoding.rnnt_decoder_predictions_tensor(
                encoded,
                encoded_length,
                return_hypotheses=True,
            )
        hypothesis = hypotheses[0]
        text = getattr(hypothesis, "text", None)
        if isinstance(text, str):
            return text
        ids = [int(token) for token in hypothesis.y_sequence if int(token) != self.blank_id]
        return self.model.tokenizer.ids_to_text(ids)


def _load_pcm_wav(path: Path) -> np.ndarray:
    if not path.exists():
        raise AudioInputError(f"audio file does not exist: {path}")
    try:
        with wave.open(str(path), "rb") as wav_file:
            if wav_file.getnchannels() != 1:
                raise AudioInputError(f"Nemotron CPU path currently requires mono PCM WAV input: {path}")
            if wav_file.getsampwidth() != 2:
                raise AudioInputError(f"Nemotron CPU path currently requires 16-bit PCM WAV input: {path}")
            if wav_file.getframerate() != 16000:
                raise AudioInputError(f"Nemotron CPU path currently requires 16kHz PCM WAV input: {path}")
            frame_count = wav_file.getnframes()
            if frame_count <= 0:
                raise AudioInputError(f"empty audio file: {path}")
            pcm = wav_file.readframes(frame_count)
    except AudioInputError:
        raise
    except (wave.Error, EOFError) as exc:
        raise AudioInputError(f"unsupported or corrupt audio file: {path}. Use a 16kHz mono PCM WAV file.") from exc
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def load_nemotron_nemo_model(*, model_path: Path):
    return _load_nemotron_nemo_model_cached(str(model_path.resolve()))


@lru_cache(maxsize=4)
def _load_nemotron_nemo_model_cached(model_path: str) -> NemotronNemoBatchAdapter:
    runtime_dir = validate_nemotron_runtime_dir(Path(model_path))
    checkpoint = runtime_dir.source_checkpoint
    if checkpoint is None:
        raise ModelInputError(
            f"Nemotron runtime manifest does not record the source checkpoint: {runtime_dir.manifest}"
        )
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise ModelInputError(f"Nemotron source checkpoint from runtime manifest does not exist: {checkpoint_path}")

    try:
        import nemo.collections.asr as nemo_asr  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelInputError(
            "Nemotron CPU runtime currently requires NVIDIA NeMo at load time. Run with for example: "
            "uv run --with 'git+https://github.com/NVIDIA/NeMo.git@main#egg=nemo_toolkit[asr]' ..."
        ) from exc

    model = nemo_asr.models.ASRModel.restore_from(str(checkpoint_path), map_location="cpu")
    model.eval()
    if hasattr(model, "set_inference_prompt"):
        model.set_inference_prompt("auto")
    prompt_dictionary = json.loads(runtime_dir.prompt_dictionary.read_text(encoding="utf-8"))
    if not isinstance(prompt_dictionary, dict) or "auto" not in prompt_dictionary:
        raise ModelInputError(
            "Nemotron runtime directory is missing the required prompt_dictionary['auto']: "
            f"{runtime_dir.prompt_dictionary}"
        )
    return NemotronNemoBatchAdapter(
        model=model,
        prompt_id=int(prompt_dictionary["auto"]),
        blank_id=len(model.joint.vocabulary),
        lock=threading.Lock(),
    )
