"""Request-level batching helpers for the HTTP server."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from fastapi.concurrency import run_in_threadpool

from parakeet_run.config import Precision, Provider
from parakeet_run.onnx_backend import OnnxTranscription

Transcriber = Callable[..., OnnxTranscription]
BatchObserver = Callable[[int], None | Awaitable[None]]


class BatchQueueFullError(RuntimeError):
    """Raised when the server-side request batch queue is full."""


@dataclass(frozen=True)
class BatchRequest:
    """A pending transcription request in the server batching queue."""

    input_path: str
    model_path: Path
    precision: Precision
    provider: Provider
    future: asyncio.Future[OnnxTranscription]


class BatchTranscriptionQueue:
    """Small async request-level batching queue.

    The current ONNX backend still transcribes one file at a time internally.
    This queue groups compatible pending HTTP requests inside a short window and
    processes each grouped batch through the same worker path. That preserves the
    scheduling/backpressure abstraction needed for future true batched inference
    while keeping per-request responses and errors independent today.
    """

    def __init__(
        self,
        *,
        transcriber: Transcriber,
        queue_window_ms: int,
        max_batch_size: int,
        max_queue_size: int,
        batch_observer: BatchObserver | None = None,
    ) -> None:
        if queue_window_ms < 0:
            raise ValueError("batch queue window must be non-negative")
        if max_batch_size < 1:
            raise ValueError("max batch size must be at least 1")
        if max_queue_size < 1:
            raise ValueError("max queue size must be at least 1")

        self._transcriber = transcriber
        self._queue_window_seconds = queue_window_ms / 1000.0
        self._max_batch_size = max_batch_size
        self._queue: asyncio.Queue[BatchRequest] = asyncio.Queue(maxsize=max_queue_size)
        self._batch_observer = batch_observer
        self._worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        """Start the background batching worker."""

        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="parakeet-batch-queue")

    async def stop(self) -> None:
        """Stop the background batching worker."""

        if self._worker is None:
            return
        self._worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._worker
        self._worker = None

    async def submit(
        self,
        *,
        input_path: str,
        model_path: Path,
        precision: Precision,
        provider: Provider,
    ) -> OnnxTranscription:
        """Submit one request and await its transcription."""

        await self.start()
        loop = asyncio.get_running_loop()
        future: asyncio.Future[OnnxTranscription] = loop.create_future()
        request = BatchRequest(
            input_path=input_path,
            model_path=model_path,
            precision=precision,
            provider=provider,
            future=future,
        )
        try:
            self._queue.put_nowait(request)
        except asyncio.QueueFull as exc:
            raise BatchQueueFullError("server transcription queue is full; retry later") from exc
        return await future

    async def _run(self) -> None:
        while True:
            first = await self._queue.get()
            batch = [first]
            await self._collect_batch(batch)
            await self._process_batch(batch)
            for _request in batch:
                self._queue.task_done()

    async def _collect_batch(self, batch: list[BatchRequest]) -> None:
        if self._max_batch_size <= 1:
            return

        if self._queue_window_seconds == 0:
            while len(batch) < self._max_batch_size:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            return

        deadline = asyncio.get_running_loop().time() + self._queue_window_seconds
        while len(batch) < self._max_batch_size:
            timeout = deadline - asyncio.get_running_loop().time()
            if timeout <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), timeout=timeout))
            except TimeoutError:
                break

    async def _process_batch(self, batch: list[BatchRequest]) -> None:
        if self._batch_observer is not None:
            observed = self._batch_observer(len(batch))
            if observed is not None:
                await observed

        for request in batch:
            if request.future.cancelled():
                continue
            try:
                transcription = await run_in_threadpool(
                    self._transcriber,
                    input_path=request.input_path,
                    model_path=request.model_path,
                    precision=request.precision,
                    provider=request.provider,
                )
            except Exception as exc:  # pragma: no cover - exercised through API error handling
                request.future.set_exception(exc)
            else:
                request.future.set_result(transcription)
