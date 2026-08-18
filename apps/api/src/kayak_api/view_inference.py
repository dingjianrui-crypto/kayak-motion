from __future__ import annotations

import statistics
from dataclasses import dataclass

from kayak_api.models import EffectiveView
from kayak_api.pose import LandmarkName, PoseFrame, PoseResult

MIN_VIEW_LANDMARK_CONFIDENCE = 0.55


@dataclass(frozen=True)
class ViewInference:
    inferred_view: EffectiveView
    confidence: float
    reasons: tuple[str, ...]


def infer_view_from_pose(pose: PoseResult) -> ViewInference:
    samples = [_frame_sample(frame) for frame in pose.frames]
    samples = [sample for sample in samples if sample is not None]
    if len(samples) < max(3, round(pose.sample_fps * 0.5)):
        return ViewInference(
            EffectiveView.UNKNOWN,
            0.0,
            ("Not enough reliable shoulder and hip landmarks to infer camera view.",),
        )

    width_ratios = [sample["width_ratio"] for sample in samples]
    nose_confidences = [sample["nose_confidence"] for sample in samples]
    ear_confidences = [sample["ear_confidence"] for sample in samples]
    median_width_ratio = statistics.median(width_ratios)
    median_nose_confidence = statistics.median(nose_confidences)
    median_ear_confidence = statistics.median(ear_confidences)

    if median_width_ratio <= 0.34:
        confidence = _clamp(0.62 + (0.34 - median_width_ratio) * 1.6)
        return ViewInference(
            EffectiveView.SIDE,
            confidence,
            (
                "Left and right shoulder/hip landmarks overlap strongly.",
                f"Median body-width ratio is {median_width_ratio:.2f}.",
            ),
        )

    if median_width_ratio < 0.48:
        return ViewInference(
            EffectiveView.UNKNOWN,
            0.45,
            (
                "Body-width ratio is between typical side and front/back views.",
                f"Median body-width ratio is {median_width_ratio:.2f}.",
            ),
        )

    if median_nose_confidence >= 0.6:
        confidence = _clamp(
            0.65
            + (median_width_ratio - 0.48) * 0.8
            + (median_nose_confidence - 0.6) * 0.35
        )
        return ViewInference(
            EffectiveView.FRONT,
            confidence,
            (
                "Left and right shoulder/hip landmarks are well separated.",
                "Face landmarks are visible enough for a front-view inference.",
            ),
        )

    if median_nose_confidence <= 0.35 and median_ear_confidence <= 0.55:
        confidence = _clamp(
            0.62
            + (median_width_ratio - 0.48) * 0.6
            + (0.35 - median_nose_confidence) * 0.35
        )
        return ViewInference(
            EffectiveView.BACK,
            confidence,
            (
                "Left and right shoulder/hip landmarks are well separated.",
                "Face landmarks are weak, which is consistent with a back view.",
            ),
        )

    return ViewInference(
        EffectiveView.UNKNOWN,
        0.5,
        (
            "The skeleton is wide enough for front/back, but face landmarks are ambiguous.",
            f"Median nose confidence is {median_nose_confidence:.2f}.",
        ),
    )


def _frame_sample(frame: PoseFrame) -> dict[str, float] | None:
    points = {landmark.name: landmark for landmark in frame.landmarks}
    left_shoulder = points.get(LandmarkName.LEFT_SHOULDER)
    right_shoulder = points.get(LandmarkName.RIGHT_SHOULDER)
    left_hip = points.get(LandmarkName.LEFT_HIP)
    right_hip = points.get(LandmarkName.RIGHT_HIP)
    body_points = (left_shoulder, right_shoulder, left_hip, right_hip)
    if not all(body_points):
        return None
    assert left_shoulder and right_shoulder and left_hip and right_hip
    if min(point.confidence for point in body_points) < MIN_VIEW_LANDMARK_CONFIDENCE:
        return None

    shoulder_width = abs(right_shoulder.x - left_shoulder.x)
    hip_width = abs(right_hip.x - left_hip.x)
    shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2
    shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2
    hip_center_x = (left_hip.x + right_hip.x) / 2
    hip_center_y = (left_hip.y + right_hip.y) / 2
    torso_length = (
        (hip_center_x - shoulder_center_x) ** 2
        + (hip_center_y - shoulder_center_y) ** 2
    ) ** 0.5
    if torso_length < 0.05:
        return None

    nose = points.get(LandmarkName.NOSE)
    left_ear = points.get(LandmarkName.LEFT_EAR)
    right_ear = points.get(LandmarkName.RIGHT_EAR)
    return {
        "width_ratio": ((shoulder_width + hip_width) / 2) / torso_length,
        "nose_confidence": nose.confidence if nose else 0.0,
        "ear_confidence": max(
            left_ear.confidence if left_ear else 0.0,
            right_ear.confidence if right_ear else 0.0,
        ),
    }


def _clamp(value: float) -> float:
    return max(0.0, min(0.99, value))
