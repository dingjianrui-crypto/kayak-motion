import math

import pytest

from kayak_api.metrics import compute_back_metrics, compute_front_metrics, compute_side_metrics
from kayak_api.pose import Landmark2D, LandmarkName, PoseFrame, PoseResult


def landmark(name: LandmarkName, x: float, y: float, confidence: float = 0.9) -> Landmark2D:
    return Landmark2D(name=name, x=x, y=y, confidence=confidence)


def test_front_frame_metrics_have_defined_signs() -> None:
    pose = PoseResult(
        model_name="test",
        model_version="1",
        sample_fps=30,
        total_decoded_frames=1,
        frames=(
            PoseFrame(
                frame_index=0,
                timestamp_ms=0,
                person_confidence=0.9,
                landmarks=(
                    landmark(LandmarkName.NOSE, 0.55, 0.18),
                    landmark(LandmarkName.LEFT_SHOULDER, 0.4, 0.3),
                    landmark(LandmarkName.RIGHT_SHOULDER, 0.6, 0.4),
                    landmark(LandmarkName.LEFT_HIP, 0.43, 0.65),
                    landmark(LandmarkName.RIGHT_HIP, 0.57, 0.65),
                ),
            ),
        ),
    )

    metrics = compute_front_metrics(pose)["frames"][0]["metrics"]
    assert metrics["SHOULDER_TILT"]["value"] == pytest.approx(26.5651)
    assert metrics["TORSO_LATERAL_LEAN"]["value"] == pytest.approx(0)
    assert metrics["HEAD_OFFSET"]["value"] == pytest.approx(0.2236)


def test_back_profile_reuses_coronal_metrics_with_distinct_profile() -> None:
    pose = PoseResult(
        model_name="test",
        model_version="1",
        sample_fps=30,
        total_decoded_frames=1,
        frames=(
            PoseFrame(
                frame_index=0,
                timestamp_ms=0,
                person_confidence=0.9,
                landmarks=(
                    landmark(LandmarkName.NOSE, 0.45, 0.18),
                    landmark(LandmarkName.LEFT_SHOULDER, 0.4, 0.3),
                    landmark(LandmarkName.RIGHT_SHOULDER, 0.6, 0.3),
                    landmark(LandmarkName.LEFT_HIP, 0.43, 0.65),
                    landmark(LandmarkName.RIGHT_HIP, 0.57, 0.65),
                ),
            ),
        ),
    )

    payload = compute_back_metrics(pose)

    assert payload["profile"] == "BACK"
    assert payload["frames"][0]["metrics"]["SHOULDER_TILT"]["value"] == pytest.approx(0)


def test_stroke_rate_uses_alternating_wrist_height() -> None:
    frames = []
    fps = 30
    for index in range(fps * 10):
        phase = 2 * math.pi * index / fps
        difference = 0.08 * math.sin(phase)
        frames.append(
            PoseFrame(
                frame_index=index,
                timestamp_ms=round(index * 1000 / fps),
                person_confidence=0.9,
                landmarks=(
                    landmark(LandmarkName.LEFT_SHOULDER, 0.4, 0.3),
                    landmark(LandmarkName.RIGHT_SHOULDER, 0.6, 0.3),
                    landmark(LandmarkName.LEFT_WRIST, 0.35, 0.45 + difference / 2),
                    landmark(LandmarkName.RIGHT_WRIST, 0.65, 0.45 - difference / 2),
                ),
            )
        )
    pose = PoseResult(
        model_name="test",
        model_version="1",
        sample_fps=fps,
        total_decoded_frames=len(frames),
        frames=tuple(frames),
    )

    rate = compute_front_metrics(pose)["summary"]["APPROX_STROKE_RATE"]
    assert rate["value"] == pytest.approx(120, abs=2)
    assert rate["confidence"] > 0.7


def test_low_confidence_metric_is_suppressed() -> None:
    pose = PoseResult(
        model_name="test",
        model_version="1",
        sample_fps=30,
        total_decoded_frames=1,
        frames=(
            PoseFrame(
                frame_index=0,
                timestamp_ms=0,
                person_confidence=0.4,
                landmarks=(
                    landmark(LandmarkName.LEFT_SHOULDER, 0.4, 0.3, 0.4),
                    landmark(LandmarkName.RIGHT_SHOULDER, 0.6, 0.3, 0.4),
                ),
            ),
        ),
    )

    metric = compute_front_metrics(pose)["frames"][0]["metrics"]["SHOULDER_TILT"]
    assert metric["value"] is None
    assert metric["confidence"] == 0.4


def test_shoulder_tilt_normalizes_reversed_image_orientation() -> None:
    pose = PoseResult(
        model_name="test",
        model_version="1",
        sample_fps=30,
        total_decoded_frames=1,
        frames=(
            PoseFrame(
                frame_index=0,
                timestamp_ms=0,
                person_confidence=0.9,
                landmarks=(
                    landmark(LandmarkName.LEFT_SHOULDER, 0.6, 0.3),
                    landmark(LandmarkName.RIGHT_SHOULDER, 0.4, 0.32),
                ),
            ),
        ),
    )

    metric = compute_front_metrics(pose)["frames"][0]["metrics"]["SHOULDER_TILT"]
    assert metric["value"] == pytest.approx(-5.7106)


def test_side_view_elbow_torso_and_hand_metrics() -> None:
    pose = PoseResult(
        model_name="test",
        model_version="1",
        sample_fps=30,
        total_decoded_frames=1,
        frames=(
            PoseFrame(
                frame_index=0,
                timestamp_ms=0,
                person_confidence=0.9,
                landmarks=(
                    landmark(LandmarkName.LEFT_SHOULDER, 0.55, 0.3),
                    landmark(LandmarkName.LEFT_ELBOW, 0.55, 0.4),
                    landmark(LandmarkName.LEFT_WRIST, 0.65, 0.4),
                    landmark(LandmarkName.LEFT_HIP, 0.5, 0.6),
                ),
            ),
        ),
    )

    metrics = compute_side_metrics(pose)["frames"][0]["metrics"]
    assert metrics["LEFT_ELBOW_ANGLE"]["value"] == pytest.approx(90)
    assert metrics["RIGHT_ELBOW_ANGLE"]["value"] is None
    assert metrics["TORSO_LEAN"]["value"] == pytest.approx(9.4623)
    assert metrics["LEFT_HAND_HEIGHT"]["value"] == pytest.approx(-0.3288)

    summary = compute_side_metrics(pose)["summary"]
    assert summary["LEFT_ELBOW_ANGLE_MIN"]["value"] == pytest.approx(90)
    assert summary["LEFT_ELBOW_ANGLE_AVG"]["value"] == pytest.approx(90)
    assert summary["LEFT_ELBOW_ANGLE_MAX"]["value"] == pytest.approx(90)
    assert "RIGHT_ELBOW_ANGLE_AVG" not in summary
