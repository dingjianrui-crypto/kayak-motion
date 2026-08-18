import pytest

from kayak_api.models import SegmentationDetectionMode, SegmentationRequest
from kayak_api.sam3 import Sam3Client, Sam3Error, angle_between_lines, summarize_segmentation


def test_segmentation_request_applies_detection_mode_preset() -> None:
    request = SegmentationRequest(
        enabled=True,
        text_prompt="paddle, boat",
        detection_mode=SegmentationDetectionMode.FAST_TRACKING,
        score_threshold=0.1,
        redetect_interval_frames=99,
    )

    assert request.score_threshold == 0.5
    assert request.redetect_interval_frames == 0
    assert request.max_detections_per_frame == 13
    assert request.dedupe_iou_threshold == 0.6


def test_angle_between_lines_uses_acute_orientationless_angle() -> None:
    angle = angle_between_lines([0, 0, 10, 0], [0, 0, -10, -10])

    assert angle == pytest.approx(45)


def test_summarize_segmentation_pairs_paddles_to_nearest_boat() -> None:
    job = {"job_id": "job_1", "model_name": "sam3-test"}
    manifest = {
        "job_id": "job_1",
        "prompts": [
            {"id": "prompt-paddle", "text": "paddle"},
            {"id": "prompt-boat", "text": "boat"},
        ],
    }
    records = [
        {
            "frame_index": 0,
            "timestamp_ms": 0,
            "prompt_id": "prompt-boat",
            "instance_id": "boat:1",
            "centerline_line_xyxy": [0, 10, 100, 10],
        },
        {
            "frame_index": 0,
            "timestamp_ms": 0,
            "prompt_id": "prompt-paddle",
            "instance_id": "paddle:1",
            "centerline_line_xyxy": [50, 10, 50, 80],
        },
    ]

    summary, frames = summarize_segmentation(job, manifest, records)

    assert summary.model_name == "sam3-test"
    assert summary.angle_count == 1
    assert summary.mean_paddle_to_boat_degrees == pytest.approx(90)
    assert summary.mean_paddle_to_horizontal_degrees == pytest.approx(90)
    assert summary.mean_paddle_to_vertical_degrees == pytest.approx(0)
    assert summary.mean_boat_to_horizontal_degrees == pytest.approx(0)
    assert frames[0]["boat_instance_id"] == "boat:1"


async def test_wait_for_job_has_no_local_timeout_when_disabled(monkeypatch) -> None:
    client = Sam3Client(
        "http://sam3.test",
        poll_interval_seconds=0,
        job_timeout_seconds=0,
    )
    states = iter(
        [
            {"job_id": "job_1", "state": "running"},
            {"job_id": "job_1", "state": "in_progress"},
            {"job_id": "job_1", "state": "completed"},
        ]
    )

    async def fake_request_json(*args, **kwargs):
        return next(states)

    monkeypatch.setattr(client, "_request_json", fake_request_json)
    monkeypatch.setattr("kayak_api.sam3.asyncio.sleep", _no_sleep)

    job = await client._wait_for_job(object(), "job_1")

    assert job["state"] == "completed"


async def test_wait_for_job_can_still_use_explicit_timeout(monkeypatch) -> None:
    client = Sam3Client(
        "http://sam3.test",
        poll_interval_seconds=0,
        job_timeout_seconds=0.001,
    )

    async def fake_request_json(*args, **kwargs):
        return {"job_id": "job_1", "state": "running"}

    monkeypatch.setattr(client, "_request_json", fake_request_json)
    monkeypatch.setattr("kayak_api.sam3.asyncio.sleep", _no_sleep)

    with pytest.raises(Sam3Error, match="timed out locally"):
        await client._wait_for_job(object(), "job_1")


async def _no_sleep(_: float) -> None:
    return None
