import asyncio

from kayak_api.models import JobMessage
from kayak_api.queue import MemoryJobQueue


async def test_memory_queue_delivers_job() -> None:
    queue = MemoryJobQueue()
    delivered: list[str] = []
    event = asyncio.Event()

    async def handler(job: JobMessage) -> None:
        delivered.append(job.analysis_id)
        event.set()

    await queue.start_consumer(handler)
    await queue.enqueue(
        JobMessage(
            job_id="job_test",
            job_type="ANALYZE_VIDEO",
            analysis_id="an_test",
        )
    )
    await asyncio.wait_for(event.wait(), timeout=1)
    await queue.stop_consumer()

    assert delivered == ["an_test"]

