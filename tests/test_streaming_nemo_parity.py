from __future__ import annotations

import importlib.util
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from parakeet_run.api import ServerConfig, create_app
from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import OnnxTranscription
from parakeet_run.streaming_baseline import (
    compare_streaming_events,
    load_streaming_baseline,
    parse_sse_events,
    validate_streaming_baseline_for_audio,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
LIBRISPEECH_DUMMY_WAV = FIXTURES_DIR / "librispeech_dummy_1272-128104-0000.wav"
LIBRISPEECH_STREAMING_BASELINE = FIXTURES_DIR / "streaming_baselines/librispeech_dummy_1272-128104-0000.streaming.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
GEN_STREAM_BASELINE_PATH = REPO_ROOT / "tools" / "gen_nemo_streaming_baseline.py"


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fake_stream_transcriber(
    *, input_path: str, model_path: Path, precision: Precision, provider: Provider
) -> OnnxTranscription:
    assert Path(input_path).is_file()
    baseline = load_streaming_baseline(LIBRISPEECH_STREAMING_BASELINE)
    return OnnxTranscription(
        input=input_path,
        text=baseline.final_text,
        model_path=model_path,
        precision=precision,
        provider="CPUExecutionProvider",
        requested_provider=provider,
        available_providers=("CPUExecutionProvider",),
        fallback_used=False,
        fallback_reason=None,
    )


async def _scheduled_audio_chunks() -> AsyncIterator[bytes]:
    baseline = load_streaming_baseline(LIBRISPEECH_STREAMING_BASELINE)
    data = LIBRISPEECH_DUMMY_WAV.read_bytes()
    for chunk in baseline.chunk_schedule:
        yield data[int(chunk["start_byte"]) : int(chunk["end_byte"])]


def test_committed_streaming_baseline_schema_and_limitations() -> None:
    baseline = load_streaming_baseline(LIBRISPEECH_STREAMING_BASELINE)

    validate_streaming_baseline_for_audio(baseline=baseline, audio_path=LIBRISPEECH_DUMMY_WAV)
    assert baseline.model_id == "nvidia/parakeet-tdt-0.6b-v3"
    assert baseline.chunk_schedule
    assert baseline.chunk_schedule[-1]["final"] is True
    assert [event["event"] for event in baseline.events] == ["transcript.delta", "transcript.completed"]
    assert baseline.token_ids is None
    assert baseline.eou_events == []
    assert baseline.eob_events == []
    assert "stateful partial token IDs" in " ".join(baseline.limitations)


@pytest.mark.anyio
async def test_sse_streaming_matches_committed_coarse_streaming_baseline(tmp_path: Path) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    app = create_app(
        ServerConfig(model_path=model_path, provider=Provider.cpu, precision=Precision.fp32),
        transcriber=_fake_stream_transcriber,
    )
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/v1/audio/transcriptions/stream",
            content=_scheduled_audio_chunks(),
            headers={"accept": "text/event-stream", "content-type": "audio/wav"},
        )

    baseline = load_streaming_baseline(LIBRISPEECH_STREAMING_BASELINE)
    actual_events = parse_sse_events(response.text)
    mismatches = compare_streaming_events(baseline.events, actual_events)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert not mismatches, "\n".join(mismatches)


def test_streaming_baseline_generator_help() -> None:
    generator = _load_module(GEN_STREAM_BASELINE_PATH, "gen_nemo_streaming_baseline_test")

    with pytest.raises(SystemExit) as exc_info:
        generator.main(["--help"])
    assert exc_info.value.code == 0


def test_nemo_cache_aware_streaming_generation_skips_without_supported_nemo() -> None:
    validate_vs_nemo = _load_module(REPO_ROOT / "tools" / "validate_vs_nemo.py", "validate_vs_nemo_streaming_test")
    if not validate_vs_nemo.is_nemo_available():
        pytest.skip("install NVIDIA NeMo ASR with uv to generate cache-aware streaming baselines")

    generator = _load_module(GEN_STREAM_BASELINE_PATH, "gen_nemo_streaming_baseline_nemo_test")
    exit_code = generator.main([str(LIBRISPEECH_DUMMY_WAV), "--output-dir", "/tmp/parakeet-streaming-baseline-test"])
    if exit_code == 2:
        pytest.skip("installed NeMo/model does not expose cache-aware streaming hooks required for streaming baselines")
    assert exit_code == 0
