import json
import subprocess
from pathlib import Path

import kayak_api.exporter as exporter


class RecordingDraw:
    def __init__(self) -> None:
        self.lines: list[tuple[float, ...]] = []
        self.ellipses: list[tuple[float, ...]] = []

    def line(self, coordinates, **_) -> None:
        self.lines.append(tuple(coordinates))

    def ellipse(self, coordinates, **_) -> None:
        self.ellipses.append(tuple(coordinates))


def test_overlay_export_preserves_dimensions_audio_and_front_statistics(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "overlay.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=10",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100",
            "-t",
            "1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    landmarks = [
        {"name": "LEFT_SHOULDER", "x": 0.4, "y": 0.3, "confidence": 0.9},
        {"name": "RIGHT_SHOULDER", "x": 0.6, "y": 0.3, "confidence": 0.9},
        {"name": "LEFT_ELBOW", "x": 0.3, "y": 0.45, "confidence": 0.9},
        {"name": "RIGHT_ELBOW", "x": 0.7, "y": 0.45, "confidence": 0.9},
        {"name": "LEFT_WRIST", "x": 0.25, "y": 0.6, "confidence": 0.9},
        {"name": "RIGHT_WRIST", "x": 0.75, "y": 0.6, "confidence": 0.9},
        {"name": "LEFT_HIP", "x": 0.45, "y": 0.65, "confidence": 0.9},
        {"name": "RIGHT_HIP", "x": 0.55, "y": 0.65, "confidence": 0.9},
    ]
    pose_payload = {
        "frames": [
            {"timestamp_ms": timestamp, "landmarks": landmarks}
            for timestamp in range(0, 1000, 100)
        ]
    }
    def metric(value: float, unit: str) -> dict[str, float | str]:
        return {"value": value, "unit": unit, "confidence": 0.9}

    metric_payload = {
        "summary": {
            "APPROX_STROKE_RATE": metric(84, "spm"),
            "SHOULDER_TILT_MIN": metric(-2.4, "degrees"),
            "SHOULDER_TILT_AVG": metric(0.8, "degrees"),
            "SHOULDER_TILT_MAX": metric(3.1, "degrees"),
            "TORSO_LATERAL_LEAN_MIN": metric(-3.2, "degrees"),
            "TORSO_LATERAL_LEAN_AVG": metric(0.4, "degrees"),
            "TORSO_LATERAL_LEAN_MAX": metric(4.0, "degrees"),
            "HEAD_OFFSET_MIN": metric(-0.1, "shoulder_widths"),
            "HEAD_OFFSET_AVG": metric(0.02, "shoulder_widths"),
            "HEAD_OFFSET_MAX": metric(0.12, "shoulder_widths"),
        },
        "frames": [
            {
                "timestamp_ms": timestamp,
                "metrics": {
                    "SHOULDER_TILT": metric(2.1, "degrees"),
                    "TORSO_LATERAL_LEAN": metric(-1.2, "degrees"),
                    "HEAD_OFFSET": metric(0.04, "shoulder_widths"),
                    "POSE_CONFIDENCE": metric(90, "percent"),
                },
            }
            for timestamp in range(0, 1000, 100)
        ],
    }
    statistics_profiles: list[str] = []
    original_draw_statistics = exporter._draw_final_statistics

    def track_statistics(*args, **kwargs) -> None:
        statistics_profiles.append(args[2])
        original_draw_statistics(*args, **kwargs)

    monkeypatch.setattr(exporter, "_draw_final_statistics", track_statistics)

    exporter.render_overlay_video(
        source,
        output,
        width=320,
        height=240,
        frame_rate=10,
        pose_payload=pose_payload,
        metric_payload=metric_payload,
    )

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(probe.stdout)["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    assert (video["width"], video["height"]) == (320, 240)
    assert any(stream["codec_type"] == "audio" for stream in streams)
    assert statistics_profiles
    assert set(statistics_profiles) == {"FRONT"}

    statistics_profiles.clear()
    exporter.render_overlay_video(
        source,
        tmp_path / "overlay-no-stats.mp4",
        width=320,
        height=240,
        frame_rate=10,
        pose_payload=pose_payload,
        metric_payload=metric_payload,
        include_final_statistics=False,
    )
    assert statistics_profiles == []


def test_metric_strip_positions_are_symmetric_around_video_center() -> None:
    width = 1280
    height = 720
    item_height = 54

    top_y = exporter._metric_strip_y(width, height, item_height, "TOP")
    bottom_y = exporter._metric_strip_y(width, height, item_height, "BOTTOM")

    top_center = top_y + item_height / 2
    bottom_center = bottom_y + item_height / 2
    video_center = height / 2
    assert video_center - top_center == bottom_center - video_center


def test_skeleton_export_can_hide_head_landmarks() -> None:
    frame = {
        "landmarks": [
            {"name": "NOSE", "x": 0.5, "y": 0.1, "confidence": 0.9},
            {"name": "LEFT_EAR", "x": 0.45, "y": 0.12, "confidence": 0.9},
            {"name": "RIGHT_EAR", "x": 0.55, "y": 0.12, "confidence": 0.9},
            {"name": "LEFT_SHOULDER", "x": 0.4, "y": 0.3, "confidence": 0.9},
            {"name": "RIGHT_SHOULDER", "x": 0.6, "y": 0.3, "confidence": 0.9},
            {"name": "LEFT_HIP", "x": 0.45, "y": 0.6, "confidence": 0.9},
            {"name": "RIGHT_HIP", "x": 0.55, "y": 0.6, "confidence": 0.9},
        ]
    }
    draw = RecordingDraw()

    exporter._draw_skeleton(
        draw,
        frame,
        width=100,
        height=100,
        include_head_landmarks=False,
    )

    assert len(draw.ellipses) == 4
    assert len(draw.lines) == 4


def test_portrait_metric_strip_positions_move_closer_to_center() -> None:
    width = 720
    height = 1280
    item_height = 54

    top_y = exporter._metric_strip_y(width, height, item_height, "TOP")
    bottom_y = exporter._metric_strip_y(width, height, item_height, "BOTTOM")

    top_center = top_y + item_height / 2
    bottom_center = bottom_y + item_height / 2
    video_center = height / 2
    old_margin = max(18, round(height * 0.06))
    old_top_center = old_margin + item_height / 2
    old_bottom_center = height - item_height - old_margin + item_height / 2

    assert video_center - top_center < video_center - old_top_center
    assert bottom_center - video_center < old_bottom_center - video_center
    assert video_center - top_center >= height * 0.24
    assert bottom_center - video_center >= height * 0.24


def test_portrait_metric_strip_distance_is_configurable() -> None:
    width = 720
    height = 1280
    item_height = 54

    near_top_y = exporter._metric_strip_y(width, height, item_height, "TOP", 0.20)
    far_top_y = exporter._metric_strip_y(width, height, item_height, "TOP", 0.30)
    near_bottom_y = exporter._metric_strip_y(width, height, item_height, "BOTTOM", 0.20)
    far_bottom_y = exporter._metric_strip_y(width, height, item_height, "BOTTOM", 0.30)

    assert far_top_y < near_top_y
    assert far_bottom_y > near_bottom_y


def test_paddle_angle_cadence_estimates_spm_from_angle_peaks() -> None:
    angles = [0, 10, 20, 10, 0, 10, 20, 10, 0]
    frames = [
        {
            "timestamp_ms": index * 250,
            "paddle_to_horizontal_degrees": angle,
        }
        for index, angle in enumerate(angles)
    ]

    cadence = exporter._estimate_spm_by_timestamp(frames, "HORIZONTAL")

    assert cadence[1500]["instant_spm"] == 60
    assert cadence[1500]["average_spm"] == 60
