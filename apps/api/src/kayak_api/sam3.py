from __future__ import annotations

import asyncio
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

from kayak_api.models import SegmentationRequest, SegmentationSummary


class Sam3Error(RuntimeError):
    pass


class Sam3Client:
    def __init__(
        self,
        base_url: str,
        *,
        poll_interval_seconds: float = 1.0,
        timeout_seconds: float = 30.0,
        job_timeout_seconds: float = 0.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_interval_seconds = poll_interval_seconds
        self.timeout_seconds = timeout_seconds
        self.job_timeout_seconds = job_timeout_seconds

    async def segment_video(
        self,
        video_path: Path,
        *,
        filename: str,
        mime_type: str,
        request: SegmentationRequest,
        idempotency_key: str,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
        ) as client:
            video_id = await self._upload_video(client, video_path, filename, mime_type)
            job_id = await self._create_job(client, video_id, request, idempotency_key)
            job = await self._wait_for_job(client, job_id)
            manifest = await self._request_json(client, "GET", f"/api/v1/jobs/{job_id}/results")
            chunks = [
                await self._request_json(client, "GET", chunk["url"])
                for chunk in manifest.get("chunks", [])
                if isinstance(chunk, dict) and chunk.get("url")
            ]

        frames = [
            record
            for chunk in chunks
            for record in chunk.get("frames", [])
            if isinstance(record, dict)
        ]
        summary, angle_frames = summarize_segmentation(job, manifest, frames)
        return {
            "schema_version": 1,
            "job": job,
            "manifest": manifest,
            "summary": summary.model_dump(mode="json"),
            "frames": angle_frames,
        }

    async def _upload_video(
        self,
        client: httpx.AsyncClient,
        video_path: Path,
        filename: str,
        mime_type: str,
    ) -> str:
        stat = await asyncio.to_thread(video_path.stat)
        upload = await self._request_json(
            client,
            "POST",
            "/api/v1/videos",
            json={
                "filename": Path(filename).name,
                "size_bytes": stat.st_size,
                "mime_type": mime_type or "application/octet-stream",
            },
        )
        video_id = str(upload["video_id"])
        chunk_size = int(upload["chunk_size_bytes"])
        part_count = math.ceil(stat.st_size / chunk_size)
        for part in range(part_count):
            body = await asyncio.to_thread(_read_part, video_path, part * chunk_size, chunk_size)
            await self._request_json(
                client,
                "PUT",
                f"/api/v1/videos/{video_id}/parts/{part}",
                content=body,
            )
        await self._request_json(client, "POST", f"/api/v1/videos/{video_id}/complete")
        return video_id

    async def _create_job(
        self,
        client: httpx.AsyncClient,
        video_id: str,
        request: SegmentationRequest,
        idempotency_key: str,
    ) -> str:
        payload = {
            "video_id": video_id,
            "prompts": [{"text": prompt} for prompt in request.prompts],
            "settings": {
                "working_max_dimension": request.working_max_dimension,
                "include_boxes": True,
                "score_threshold": request.score_threshold,
                "redetect_interval_frames": request.redetect_interval_frames,
                "max_detections_per_frame": request.max_detections_per_frame,
                "dedupe_iou_threshold": request.dedupe_iou_threshold,
            },
        }
        job = await self._request_json(
            client,
            "POST",
            "/api/v1/jobs",
            headers={"idempotency-key": idempotency_key},
            json=payload,
        )
        return str(job["job_id"])

    async def _wait_for_job(self, client: httpx.AsyncClient, job_id: str) -> dict[str, Any]:
        deadline = (
            time.monotonic() + self.job_timeout_seconds
            if self.job_timeout_seconds > 0
            else None
        )
        while deadline is None or time.monotonic() < deadline:
            job = await self._request_json(client, "GET", f"/api/v1/jobs/{job_id}")
            state = job.get("state")
            if state == "completed":
                return job
            if state in {"failed", "cancelled"}:
                error = job.get("error")
                message = error.get("message") if isinstance(error, dict) else None
                raise Sam3Error(message or f"SAM3 job {state}")
            await asyncio.sleep(self.poll_interval_seconds)
        raise Sam3Error(
            "SAM3 job timed out locally while the remote job may still be running"
        )

    async def _request_json(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            response = await client.request(method, url, **kwargs)
        except httpx.HTTPError as error:
            raise Sam3Error(str(error)) from error
        if response.is_error:
            message = f"SAM3 request failed ({response.status_code})"
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    error = payload.get("error")
                    if isinstance(error, dict):
                        message = str(error.get("message") or message)
                    elif payload.get("detail"):
                        message = str(payload["detail"])
            except ValueError:
                pass
            raise Sam3Error(message)
        payload = response.json()
        if not isinstance(payload, dict):
            raise Sam3Error("SAM3 returned an invalid JSON payload")
        return payload


def summarize_segmentation(
    job: dict[str, Any],
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
) -> tuple[SegmentationSummary, list[dict[str, Any]]]:
    prompt_text_by_id = {
        str(prompt.get("id")): str(prompt.get("text", ""))
        for prompt in manifest.get("prompts", [])
        if isinstance(prompt, dict) and prompt.get("id")
    }
    boat_prompt_ids = {
        prompt_id
        for prompt_id, text in prompt_text_by_id.items()
        if "boat" in text.lower() or "kayak" in text.lower()
    }
    paddle_prompt_ids = {
        prompt_id
        for prompt_id, text in prompt_text_by_id.items()
        if "paddle" in text.lower() or "oar" in text.lower()
    }
    if not boat_prompt_ids and prompt_text_by_id:
        boat_prompt_ids = {next(iter(prompt_text_by_id))}
    if not paddle_prompt_ids:
        paddle_prompt_ids = set(prompt_text_by_id) - boat_prompt_ids

    records_by_timestamp: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        line = _line(record.get("centerline_line_xyxy"))
        timestamp = record.get("timestamp_ms")
        if line and isinstance(timestamp, int):
            records_by_timestamp[timestamp].append(record)

    angle_frames: list[dict[str, Any]] = []
    for timestamp, frame_records in sorted(records_by_timestamp.items()):
        boats = [
            record
            for record in frame_records
            if str(record.get("prompt_id")) in boat_prompt_ids
            and _line(record.get("centerline_line_xyxy"))
        ]
        paddles = [
            record
            for record in frame_records
            if str(record.get("prompt_id")) in paddle_prompt_ids
            and _line(record.get("centerline_line_xyxy"))
        ]
        for paddle in paddles:
            paddle_line = _line(paddle.get("centerline_line_xyxy"))
            if not paddle_line:
                continue
            boat = _nearest_record(paddle_line, boats)
            boat_line = _line(boat.get("centerline_line_xyxy")) if boat else None
            angle_frames.append(
                {
                    "timestamp_ms": timestamp,
                    "frame_index": paddle.get("frame_index"),
                    "paddle_instance_id": paddle.get("instance_id"),
                    "boat_instance_id": boat.get("instance_id") if boat else None,
                    "paddle_to_boat_degrees": (
                        angle_between_lines(paddle_line, boat_line) if boat_line else None
                    ),
                    "paddle_to_horizontal_degrees": angle_to_horizontal(paddle_line),
                    "paddle_to_vertical_degrees": angle_to_vertical(paddle_line),
                    "boat_to_horizontal_degrees": (
                        angle_to_horizontal(boat_line) if boat_line else None
                    ),
                    "paddle_centerline_xyxy": paddle_line,
                    "boat_centerline_xyxy": boat_line,
                }
            )

    summary = SegmentationSummary(
        model_name=job.get("model_name"),
        job_id=str(job.get("job_id") or manifest.get("job_id")),
        prompts=[text for text in prompt_text_by_id.values() if text],
        frame_count=len(records_by_timestamp),
        angle_count=len(angle_frames),
        mean_paddle_to_boat_degrees=_mean(
            item.get("paddle_to_boat_degrees") for item in angle_frames
        ),
        mean_paddle_to_horizontal_degrees=_mean(
            item.get("paddle_to_horizontal_degrees") for item in angle_frames
        ),
        mean_paddle_to_vertical_degrees=_mean(
            item.get("paddle_to_vertical_degrees") for item in angle_frames
        ),
        mean_boat_to_horizontal_degrees=_mean(
            item.get("boat_to_horizontal_degrees") for item in angle_frames
        ),
    )
    return summary, angle_frames


def angle_between_lines(a: list[float], b: list[float]) -> float | None:
    av = _normalize([a[2] - a[0], a[3] - a[1]])
    bv = _normalize([b[2] - b[0], b[3] - b[1]])
    if not av or not bv:
        return None
    if av[0] * bv[0] + av[1] * bv[1] < 0:
        bv = [-bv[0], -bv[1]]
    dot = max(-1.0, min(1.0, av[0] * bv[0] + av[1] * bv[1]))
    degrees = math.degrees(math.acos(dot))
    return min(degrees, 180 - degrees)


def angle_to_horizontal(line: list[float]) -> float | None:
    degrees = abs(math.degrees(math.atan2(line[3] - line[1], line[2] - line[0])))
    if degrees > 90:
        degrees = 180 - degrees
    return degrees


def angle_to_vertical(line: list[float]) -> float | None:
    horizontal = angle_to_horizontal(line)
    return None if horizontal is None else abs(90 - horizontal)


def _read_part(path: Path, start: int, size: int) -> bytes:
    with path.open("rb") as file:
        file.seek(start)
        return file.read(size)


def _line(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        line = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    return line if all(math.isfinite(item) for item in line) else None


def _nearest_record(line: list[float], records: list[dict[str, Any]]) -> dict[str, Any] | None:
    center = _line_center(line)
    candidates = [
        (
            math.hypot(
                center[0] - _line_center(candidate_line)[0],
                center[1] - _line_center(candidate_line)[1],
            ),
            record,
        )
        for record in records
        if (candidate_line := _line(record.get("centerline_line_xyxy")))
    ]
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def _line_center(line: list[float]) -> tuple[float, float]:
    return ((line[0] + line[2]) / 2, (line[1] + line[3]) / 2)


def _normalize(vector: list[float]) -> list[float] | None:
    length = math.hypot(vector[0], vector[1])
    if length < 1e-6:
        return None
    return [vector[0] / length, vector[1] / length]


def _mean(values: Any) -> float | None:
    numbers = [float(value) for value in values if isinstance(value, int | float)]
    return sum(numbers) / len(numbers) if numbers else None
