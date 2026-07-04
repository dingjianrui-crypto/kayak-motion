from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Protocol

from kayak_api.models import JobMessage

JobHandler = Callable[[JobMessage], Awaitable[None]]


class JobQueue(Protocol):
    async def enqueue(self, job: JobMessage) -> None: ...

    async def approximate_depth(self) -> int: ...

    async def start_consumer(self, handler: JobHandler) -> None: ...

    async def stop_consumer(self) -> None: ...


class MemoryJobQueue:
    def __init__(self) -> None:
        self._queue: asyncio.Queue[JobMessage | None] = asyncio.Queue()
        self._consumer_task: asyncio.Task[None] | None = None

    async def enqueue(self, job: JobMessage) -> None:
        await self._queue.put(job)

    async def approximate_depth(self) -> int:
        return self._queue.qsize()

    async def start_consumer(self, handler: JobHandler) -> None:
        if self._consumer_task is not None:
            raise RuntimeError("Queue consumer already started")
        self._consumer_task = asyncio.create_task(
            self._consume(handler),
            name="memory-analysis-consumer",
        )

    async def stop_consumer(self) -> None:
        if self._consumer_task is None:
            return
        await self._queue.put(None)
        await self._consumer_task
        self._consumer_task = None

    async def _consume(self, handler: JobHandler) -> None:
        while True:
            job = await self._queue.get()
            try:
                if job is None:
                    return
                try:
                    await handler(job)
                except Exception:
                    # The handler records the job-level failure. Keep the local
                    # consumer alive so one bad video cannot block later jobs.
                    continue
            finally:
                self._queue.task_done()


class RedisJobQueue:
    def __init__(self) -> None:
        raise NotImplementedError(
            "Redis queue is a production adapter and has not been enabled in this milestone"
        )
