from __future__ import annotations

import math
from dataclasses import dataclass

from kayak_api.pose import Landmark2D, LandmarkName, PoseFrame, PoseResult

MIN_METRIC_CONFIDENCE = 0.55


@dataclass(frozen=True)
class Measurement:
    value: float | None
    unit: str
    confidence: float

    def to_dict(self) -> dict[str, float | str | None]:
        return {
            "value": round(self.value, 4) if self.value is not None else None,
            "unit": self.unit,
            "confidence": round(self.confidence, 4),
        }


def compute_front_metrics(pose: PoseResult) -> dict[str, object]:
    return _compute_coronal_metrics(pose, "FRONT")


def compute_back_metrics(pose: PoseResult) -> dict[str, object]:
    return _compute_coronal_metrics(pose, "BACK")


def _compute_coronal_metrics(pose: PoseResult, profile: str) -> dict[str, object]:
    frame_results: list[dict[str, object]] = []
    for frame in pose.frames:
        frame_results.append(
            {
                "timestamp_ms": frame.timestamp_ms,
                "metrics": {
                    "SHOULDER_TILT": _shoulder_tilt(frame).to_dict(),
                    "TORSO_LATERAL_LEAN": _torso_lateral_lean(frame).to_dict(),
                    "HEAD_OFFSET": _head_offset(frame).to_dict(),
                    "POSE_CONFIDENCE": Measurement(
                        value=frame.person_confidence * 100,
                        unit="percent",
                        confidence=frame.person_confidence,
                    ).to_dict(),
                },
            }
        )

    stroke_rate = _approximate_stroke_rate(pose)
    statistics = _metric_statistics(
        frame_results,
        ("SHOULDER_TILT", "TORSO_LATERAL_LEAN", "HEAD_OFFSET"),
    )
    return {
        "profile": profile,
        "metric_version": f"{profile.lower()}-2d-v1",
        "sample_fps": pose.sample_fps,
        "summary": {
            "APPROX_STROKE_RATE": stroke_rate.to_dict(),
            **statistics,
        },
        "frames": frame_results,
    }


def compute_side_metrics(pose: PoseResult) -> dict[str, object]:
    frame_results: list[dict[str, object]] = []
    for frame in pose.frames:
        frame_results.append(
            {
                "timestamp_ms": frame.timestamp_ms,
                "metrics": {
                    "LEFT_ELBOW_ANGLE": _elbow_angle(frame, "LEFT").to_dict(),
                    "RIGHT_ELBOW_ANGLE": _elbow_angle(frame, "RIGHT").to_dict(),
                    "TORSO_LEAN": _side_torso_lean(frame).to_dict(),
                    "LEFT_HAND_HEIGHT": _hand_height(frame, "LEFT").to_dict(),
                    "RIGHT_HAND_HEIGHT": _hand_height(frame, "RIGHT").to_dict(),
                    "POSE_CONFIDENCE": Measurement(
                        value=frame.person_confidence * 100,
                        unit="percent",
                        confidence=frame.person_confidence,
                    ).to_dict(),
                },
            }
        )

    statistics = _metric_statistics(
        frame_results,
        (
            "LEFT_ELBOW_ANGLE",
            "RIGHT_ELBOW_ANGLE",
            "TORSO_LEAN",
            "LEFT_HAND_HEIGHT",
            "RIGHT_HAND_HEIGHT",
        ),
    )
    return {
        "profile": "SIDE",
        "metric_version": "side-2d-v1",
        "sample_fps": pose.sample_fps,
        "summary": {
            "APPROX_STROKE_RATE": _approximate_stroke_rate(pose).to_dict(),
            **statistics,
        },
        "frames": frame_results,
    }


def _shoulder_tilt(frame: PoseFrame) -> Measurement:
    points = _landmarks(frame)
    left = points.get(LandmarkName.LEFT_SHOULDER)
    right = points.get(LandmarkName.RIGHT_SHOULDER)
    confidence = _minimum_confidence(left, right)
    if confidence < MIN_METRIC_CONFIDENCE or not left or not right:
        return Measurement(None, "degrees", confidence)
    angle = math.degrees(math.atan2(right.y - left.y, right.x - left.x))
    if angle > 90:
        angle -= 180
    elif angle < -90:
        angle += 180
    return Measurement(angle, "degrees", confidence)


def _torso_lateral_lean(frame: PoseFrame) -> Measurement:
    points = _landmarks(frame)
    left_shoulder = points.get(LandmarkName.LEFT_SHOULDER)
    right_shoulder = points.get(LandmarkName.RIGHT_SHOULDER)
    left_hip = points.get(LandmarkName.LEFT_HIP)
    right_hip = points.get(LandmarkName.RIGHT_HIP)
    confidence = _minimum_confidence(
        left_shoulder,
        right_shoulder,
        left_hip,
        right_hip,
    )
    if confidence < MIN_METRIC_CONFIDENCE or not all(
        (left_shoulder, right_shoulder, left_hip, right_hip)
    ):
        return Measurement(None, "degrees", confidence)
    assert left_shoulder and right_shoulder and left_hip and right_hip
    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
    hip_x = (left_hip.x + right_hip.x) / 2
    hip_y = (left_hip.y + right_hip.y) / 2
    vertical_component = hip_y - shoulder_y
    lateral_component = shoulder_x - hip_x
    if vertical_component <= 0:
        return Measurement(None, "degrees", confidence * 0.5)
    angle = math.degrees(math.atan2(lateral_component, vertical_component))
    return Measurement(angle, "degrees", confidence)


def _head_offset(frame: PoseFrame) -> Measurement:
    points = _landmarks(frame)
    nose = points.get(LandmarkName.NOSE)
    left = points.get(LandmarkName.LEFT_SHOULDER)
    right = points.get(LandmarkName.RIGHT_SHOULDER)
    confidence = _minimum_confidence(nose, left, right)
    if confidence < MIN_METRIC_CONFIDENCE or not nose or not left or not right:
        return Measurement(None, "shoulder_widths", confidence)
    shoulder_width = math.hypot(right.x - left.x, right.y - left.y)
    if shoulder_width < 0.02:
        return Measurement(None, "shoulder_widths", confidence * 0.5)
    shoulder_center_x = (left.x + right.x) / 2
    return Measurement(
        (nose.x - shoulder_center_x) / shoulder_width,
        "shoulder_widths",
        confidence,
    )


def _elbow_angle(frame: PoseFrame, side: str) -> Measurement:
    points = _landmarks(frame)
    shoulder = points.get(LandmarkName[f"{side}_SHOULDER"])
    elbow = points.get(LandmarkName[f"{side}_ELBOW"])
    wrist = points.get(LandmarkName[f"{side}_WRIST"])
    confidence = _minimum_confidence(shoulder, elbow, wrist)
    if confidence < MIN_METRIC_CONFIDENCE or not shoulder or not elbow or not wrist:
        return Measurement(None, "degrees", confidence)
    upper_x = shoulder.x - elbow.x
    upper_y = shoulder.y - elbow.y
    lower_x = wrist.x - elbow.x
    lower_y = wrist.y - elbow.y
    denominator = math.hypot(upper_x, upper_y) * math.hypot(lower_x, lower_y)
    if denominator < 1e-6:
        return Measurement(None, "degrees", confidence * 0.5)
    cosine = max(-1.0, min(1.0, (upper_x * lower_x + upper_y * lower_y) / denominator))
    return Measurement(math.degrees(math.acos(cosine)), "degrees", confidence)


def _side_torso_lean(frame: PoseFrame) -> Measurement:
    points = _landmarks(frame)
    candidates: list[tuple[Landmark2D, Landmark2D, float]] = []
    for side in ("LEFT", "RIGHT"):
        shoulder = points.get(LandmarkName[f"{side}_SHOULDER"])
        hip = points.get(LandmarkName[f"{side}_HIP"])
        confidence = _minimum_confidence(shoulder, hip)
        if shoulder and hip:
            candidates.append((shoulder, hip, confidence))
    if not candidates:
        return Measurement(None, "degrees", 0)
    shoulder, hip, confidence = max(candidates, key=lambda candidate: candidate[2])
    if confidence < MIN_METRIC_CONFIDENCE:
        return Measurement(None, "degrees", confidence)
    vertical_component = hip.y - shoulder.y
    if vertical_component <= 0:
        return Measurement(None, "degrees", confidence * 0.5)
    lateral_component = shoulder.x - hip.x
    return Measurement(
        math.degrees(math.atan2(lateral_component, vertical_component)),
        "degrees",
        confidence,
    )


def _hand_height(frame: PoseFrame, side: str) -> Measurement:
    points = _landmarks(frame)
    shoulder = points.get(LandmarkName[f"{side}_SHOULDER"])
    wrist = points.get(LandmarkName[f"{side}_WRIST"])
    hip = points.get(LandmarkName[f"{side}_HIP"])
    confidence = _minimum_confidence(shoulder, wrist, hip)
    if confidence < MIN_METRIC_CONFIDENCE or not shoulder or not wrist or not hip:
        return Measurement(None, "torso_lengths", confidence)
    torso_length = math.hypot(hip.x - shoulder.x, hip.y - shoulder.y)
    if torso_length < 0.02:
        return Measurement(None, "torso_lengths", confidence * 0.5)
    return Measurement(
        (shoulder.y - wrist.y) / torso_length,
        "torso_lengths",
        confidence,
    )


def _approximate_stroke_rate(pose: PoseResult) -> Measurement:
    samples: list[tuple[int, float, float]] = []
    for frame in pose.frames:
        points = _landmarks(frame)
        left_wrist = points.get(LandmarkName.LEFT_WRIST)
        right_wrist = points.get(LandmarkName.RIGHT_WRIST)
        left_shoulder = points.get(LandmarkName.LEFT_SHOULDER)
        right_shoulder = points.get(LandmarkName.RIGHT_SHOULDER)
        confidence = _minimum_confidence(
            left_wrist,
            right_wrist,
            left_shoulder,
            right_shoulder,
        )
        if confidence < MIN_METRIC_CONFIDENCE or not all(
            (left_wrist, right_wrist, left_shoulder, right_shoulder)
        ):
            continue
        assert left_wrist and right_wrist and left_shoulder and right_shoulder
        shoulder_width = math.hypot(
            right_shoulder.x - left_shoulder.x,
            right_shoulder.y - left_shoulder.y,
        )
        if shoulder_width < 0.02:
            continue
        signal = (left_wrist.y - right_wrist.y) / shoulder_width
        samples.append((frame.timestamp_ms, signal, confidence))

    if len(samples) < max(12, round(pose.sample_fps * 1.5)):
        return Measurement(None, "spm", 0)

    window = max(3, round(pose.sample_fps * 0.12))
    if window % 2 == 0:
        window += 1
    smoothed = _moving_average([sample[1] for sample in samples], window)
    mean = sum(smoothed) / len(smoothed)
    centered = [value - mean for value in smoothed]
    variance = sum(value * value for value in centered) / len(centered)
    if variance**0.5 < 0.03:
        return Measurement(None, "spm", 0.2)

    crossings: list[int] = []
    minimum_interval_ms = 200
    for index in range(1, len(centered)):
        crossed = (centered[index - 1] <= 0 < centered[index]) or (
            centered[index - 1] >= 0 > centered[index]
        )
        if not crossed:
            continue
        timestamp = samples[index][0]
        if not crossings or timestamp - crossings[-1] >= minimum_interval_ms:
            crossings.append(timestamp)

    if len(crossings) < 4:
        return Measurement(None, "spm", 0.25)
    duration_seconds = (crossings[-1] - crossings[0]) / 1000
    if duration_seconds <= 0:
        return Measurement(None, "spm", 0)
    rate = 60 * (len(crossings) - 1) / duration_seconds
    if not 30 <= rate <= 240:
        return Measurement(None, "spm", 0.25)

    coverage = len(samples) / max(1, pose.total_decoded_frames)
    mean_confidence = sum(sample[2] for sample in samples) / len(samples)
    event_factor = min(1.0, (len(crossings) - 1) / 8)
    confidence = coverage * mean_confidence * event_factor
    return Measurement(rate, "spm", confidence)


def _landmarks(frame: PoseFrame) -> dict[LandmarkName, Landmark2D]:
    return {landmark.name: landmark for landmark in frame.landmarks}


def _minimum_confidence(*landmarks: Landmark2D | None) -> float:
    if any(landmark is None for landmark in landmarks):
        return 0
    return min(landmark.confidence for landmark in landmarks if landmark is not None)


def _moving_average(values: list[float], window: int) -> list[float]:
    radius = window // 2
    result: list[float] = []
    for index in range(len(values)):
        start = max(0, index - radius)
        end = min(len(values), index + radius + 1)
        result.append(sum(values[start:end]) / (end - start))
    return result


def _metric_statistics(
    frames: list[dict[str, object]],
    metric_names: tuple[str, ...],
) -> dict[str, dict[str, float | str | None]]:
    statistics: dict[str, dict[str, float | str | None]] = {}
    for metric_name in metric_names:
        measurements: list[dict[str, object]] = []
        for frame in frames:
            metrics = frame.get("metrics")
            if not isinstance(metrics, dict):
                continue
            measurement = metrics.get(metric_name)
            if (
                isinstance(measurement, dict)
                and measurement.get("value") is not None
                and float(measurement.get("confidence", 0)) >= MIN_METRIC_CONFIDENCE
            ):
                measurements.append(measurement)
        if not measurements:
            continue
        values = [float(measurement["value"]) for measurement in measurements]
        confidence = sum(
            float(measurement.get("confidence", 0)) for measurement in measurements
        ) / len(measurements)
        unit = str(measurements[0].get("unit", ""))
        for suffix, value in (
            ("MIN", min(values)),
            ("AVG", sum(values) / len(values)),
            ("MAX", max(values)),
        ):
            statistics[f"{metric_name}_{suffix}"] = Measurement(
                value=value,
                unit=unit,
                confidence=confidence,
            ).to_dict()
    return statistics
