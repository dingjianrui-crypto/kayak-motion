from __future__ import annotations

import math
import subprocess
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SKELETON_CONNECTIONS = (
    ("LEFT_EAR", "LEFT_SHOULDER"),
    ("RIGHT_EAR", "RIGHT_SHOULDER"),
    ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
    ("LEFT_SHOULDER", "LEFT_ELBOW"),
    ("LEFT_ELBOW", "LEFT_WRIST"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW"),
    ("RIGHT_ELBOW", "RIGHT_WRIST"),
    ("LEFT_SHOULDER", "LEFT_HIP"),
    ("RIGHT_SHOULDER", "RIGHT_HIP"),
    ("LEFT_HIP", "RIGHT_HIP"),
    ("LEFT_HIP", "LEFT_KNEE"),
    ("RIGHT_HIP", "RIGHT_KNEE"),
)
HEAD_LANDMARKS = {"NOSE", "LEFT_EAR", "RIGHT_EAR"}


class OverlayExportError(RuntimeError):
    pass


def render_overlay_video(
    source_path: Path,
    output_path: Path,
    width: int,
    height: int,
    frame_rate: float,
    pose_payload: dict[str, Any],
    metric_payload: dict[str, Any] | None,
    metric_strip_position: str = "BOTTOM",
    *,
    portrait_center_gap_ratio: float = 0.24,
    include_final_statistics: bool = True,
    include_head_landmarks: bool = True,
    segmentation_payload: dict[str, Any] | None = None,
    paddle_angle_reference: str = "BOAT",
    paddle_angle_label_position: str | None = None,
) -> None:
    silent_path = output_path.with_name(f"{output_path.stem}.silent.mp4")
    muxing_path = output_path.with_name(f"{output_path.stem}.muxing.mp4")
    silent_path.unlink(missing_ok=True)
    muxing_path.unlink(missing_ok=True)
    output_path.unlink(missing_ok=True)

    decoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-noautorotate",
            "-i",
            str(source_path),
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if decoder.stdout is None:
        raise OverlayExportError("Video decoder did not expose output frames")

    pixel_format = "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p"
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{frame_rate:.8f}",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            pixel_format,
            "-movflags",
            "+faststart",
            str(silent_path),
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if encoder.stdin is None:
        decoder.kill()
        raise OverlayExportError("Video encoder did not accept input frames")

    pose_frames = _frames(pose_payload)
    metric_frames = _frames(metric_payload or {})
    segmentation_frames = _segmentation_frame_groups(segmentation_payload or {})
    summary = (metric_payload or {}).get("summary", {})
    pose_cursor = 0
    metric_cursor = 0
    segmentation_cursor = 0
    frame_size = width * height * 3
    frame_index = 0
    closing_frame_count = max(1, round(frame_rate * 2))
    pending_images: deque[Image.Image] = deque()
    profile = str((metric_payload or {}).get("profile", "FRONT"))

    try:
        while True:
            raw = decoder.stdout.read(frame_size)
            if not raw:
                break
            if len(raw) != frame_size:
                raise OverlayExportError("Decoder produced an incomplete frame")
            timestamp_ms = round(frame_index * 1000 / frame_rate)
            pose_cursor, pose_frame = _nearest_frame(pose_frames, pose_cursor, timestamp_ms)
            metric_cursor, metric_frame = _nearest_frame(
                metric_frames,
                metric_cursor,
                timestamp_ms,
            )
            segmentation_cursor, segmentation_frame = _nearest_frame(
                segmentation_frames,
                segmentation_cursor,
                timestamp_ms,
            )
            array = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
            image = Image.fromarray(array).copy()
            draw = ImageDraw.Draw(image, "RGBA")
            if pose_frame:
                _draw_skeleton(
                    draw,
                    pose_frame,
                    width,
                    height,
                    include_head_landmarks=include_head_landmarks,
                )
                if metric_frame and metric_payload:
                    _draw_angle_annotations(
                        draw,
                        pose_frame,
                        metric_frame,
                        profile,
                        width,
                        height,
                    )
            if metric_payload:
                _draw_metric_strip(
                    draw,
                    metric_frame,
                    summary,
                    profile,
                    width,
                    height,
                    metric_strip_position,
                    portrait_center_gap_ratio,
                )
            if segmentation_frame and paddle_angle_label_position:
                _draw_paddle_angle_annotations(
                    draw,
                    segmentation_frame,
                    paddle_angle_reference,
                    paddle_angle_label_position,
                    width,
                    height,
                    portrait_center_gap_ratio,
                )
            pending_images.append(image)
            if len(pending_images) > closing_frame_count:
                completed_image = pending_images.popleft()
                encoder.stdin.write(
                    np.asarray(completed_image, dtype=np.uint8).tobytes()
                )
            frame_index += 1
        while pending_images:
            completed_image = pending_images.popleft()
            if include_final_statistics and metric_payload and isinstance(summary, dict):
                _draw_final_statistics(
                    ImageDraw.Draw(completed_image, "RGBA"),
                    summary,
                    profile,
                    width,
                    height,
                )
            encoder.stdin.write(np.asarray(completed_image, dtype=np.uint8).tobytes())
    finally:
        decoder.stdout.close()
        encoder.stdin.close()

    decoder_error = decoder.stderr.read().decode(errors="replace") if decoder.stderr else ""
    encoder_error = encoder.stderr.read().decode(errors="replace") if encoder.stderr else ""
    decoder_code = decoder.wait()
    encoder_code = encoder.wait()
    if decoder.stderr:
        decoder.stderr.close()
    if encoder.stderr:
        encoder.stderr.close()
    if decoder_code != 0:
        silent_path.unlink(missing_ok=True)
        raise OverlayExportError(decoder_error.strip() or "Video decoding failed")
    if encoder_code != 0:
        silent_path.unlink(missing_ok=True)
        raise OverlayExportError(encoder_error.strip() or "Video encoding failed")

    mux = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(silent_path),
            "-i",
            str(source_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(muxing_path),
        ],
        capture_output=True,
        text=True,
    )
    silent_path.unlink(missing_ok=True)
    if mux.returncode != 0:
        muxing_path.unlink(missing_ok=True)
        raise OverlayExportError(mux.stderr.strip() or "Audio muxing failed")
    muxing_path.replace(output_path)


def _draw_skeleton(
    draw: ImageDraw.ImageDraw,
    frame: dict[str, Any],
    width: int,
    height: int,
    *,
    include_head_landmarks: bool = True,
) -> None:
    landmarks = {
        landmark["name"]: landmark
        for landmark in frame.get("landmarks", [])
        if isinstance(landmark, dict) and "name" in landmark
    }
    line_width = max(2, round(min(width, height) / 240))
    radius = max(3, round(min(width, height) / 180))
    for start_name, end_name in SKELETON_CONNECTIONS:
        if not include_head_landmarks and (
            start_name in HEAD_LANDMARKS or end_name in HEAD_LANDMARKS
        ):
            continue
        start = landmarks.get(start_name)
        end = landmarks.get(end_name)
        if not start or not end:
            continue
        confidence = min(
            float(start.get("confidence", 0)),
            float(end.get("confidence", 0)),
        )
        if confidence < 0.55:
            continue
        color = (75, 226, 190, 235) if confidence >= 0.75 else (223, 166, 93, 235)
        draw.line(
            (
                float(start["x"]) * width,
                float(start["y"]) * height,
                float(end["x"]) * width,
                float(end["y"]) * height,
            ),
            fill=color,
            width=line_width,
        )
    for landmark in landmarks.values():
        if not include_head_landmarks and landmark.get("name") in HEAD_LANDMARKS:
            continue
        confidence = float(landmark.get("confidence", 0))
        if confidence < 0.55:
            continue
        x = float(landmark["x"]) * width
        y = float(landmark["y"]) * height
        color = (101, 242, 208, 255) if confidence >= 0.75 else (240, 185, 109, 255)
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=color,
            outline=(4, 15, 13, 220),
            width=max(1, line_width // 2),
        )


def _draw_metric_strip(
    draw: ImageDraw.ImageDraw,
    frame: dict[str, Any] | None,
    summary: dict[str, Any],
    profile: str,
    width: int,
    height: int,
    position: str = "BOTTOM",
    portrait_center_gap_ratio: float = 0.24,
) -> None:
    padding = max(8, round(width * 0.009))
    metrics = (frame or {}).get("metrics", {})
    if profile == "SIDE":
        items = (
            (
                "近似桨频",
                "APPROX. STROKE",
                summary.get("APPROX_STROKE_RATE"),
                "spm",
                False,
                1,
            ),
            ("左肘角度", "LEFT ELBOW", metrics.get("LEFT_ELBOW_ANGLE"), "°", False, 1),
            (
                "右肘角度",
                "RIGHT ELBOW",
                metrics.get("RIGHT_ELBOW_ANGLE"),
                "°",
                False,
                1,
            ),
            ("躯干倾斜", "TORSO LEAN", metrics.get("TORSO_LEAN"), "°", True, 1),
            ("置信度", "CONFIDENCE", metrics.get("POSE_CONFIDENCE"), "%", False, 0),
        )
    else:
        items = (
            (
                "近似桨频",
                "APPROX. STROKE",
                summary.get("APPROX_STROKE_RATE"),
                "spm",
                False,
                1,
            ),
            (
                "肩部倾斜",
                "SHOULDER TILT",
                metrics.get("SHOULDER_TILT"),
                "°",
                True,
                1,
            ),
            (
                "躯干倾斜",
                "TORSO LEAN",
                metrics.get("TORSO_LATERAL_LEAN"),
                "°",
                True,
                1,
            ),
            ("头部偏移", "HEAD OFFSET", metrics.get("HEAD_OFFSET"), " SW", True, 2),
            ("置信度", "CONFIDENCE", metrics.get("POSE_CONFIDENCE"), "%", False, 0),
        )
    chinese_font = _load_cjk_font(max(8, round(height / 88)), bold=True)
    label_font = _load_font(max(7, round(height / 100)), bold=True)
    value_font = _load_font(max(10, round(height / 62)), bold=True)
    gap = max(3, round(width * 0.004))
    rendered_items: list[
        tuple[str, str, str, tuple[int, int, int, int], int]
    ] = []
    for chinese_label, label, metric, suffix, signed, digits in items:
        confidence = float((metric or {}).get("confidence", 0))
        value = (metric or {}).get("value")
        text = _format_value(value, suffix, confidence, signed, digits)
        color = (
            (102, 236, 203, 255)
            if confidence >= 0.75
            else (229, 179, 110, 255)
            if confidence >= 0.55
            else (96, 120, 115, 255)
        )
        chinese_box = draw.textbbox((0, 0), chinese_label, font=chinese_font)
        label_box = draw.textbbox((0, 0), label, font=label_font)
        value_box = draw.textbbox((0, 0), text, font=value_font)
        item_width = max(
            chinese_box[2] - chinese_box[0],
            label_box[2] - label_box[0],
            value_box[2] - value_box[0],
        ) + padding * 2
        rendered_items.append((chinese_label, label, text, color, item_width))
    total_width = sum(item[4] for item in rendered_items) + gap * (
        len(rendered_items) - 1
    )
    if total_width > width - padding * 2:
        scale = (width - padding * 2) / total_width
        rendered_items = [
            (
                chinese_label,
                label,
                text,
                color,
                max(1, round(item_width * scale)),
            )
            for chinese_label, label, text, color, item_width in rendered_items
        ]
        total_width = sum(item[4] for item in rendered_items) + gap * (
            len(rendered_items) - 1
        )
    item_height = max(43, round(height * 0.075))
    x = (width - total_width) / 2
    y = _metric_strip_y(
        width,
        height,
        item_height,
        position,
        portrait_center_gap_ratio,
    )
    for chinese_label, label, text, color, item_width in rendered_items:
        chinese_box = draw.textbbox((0, 0), chinese_label, font=chinese_font)
        label_box = draw.textbbox((0, 0), label, font=label_font)
        value_box = draw.textbbox((0, 0), text, font=value_font)
        chinese_x = x + (item_width - (chinese_box[2] - chinese_box[0])) / 2
        label_x = x + (item_width - (label_box[2] - label_box[0])) / 2
        value_x = x + (item_width - (value_box[2] - value_box[0])) / 2
        draw.text(
            (chinese_x, y),
            chinese_label,
            font=chinese_font,
            fill=(164, 190, 184, 255),
            stroke_width=1,
            stroke_fill=(0, 14, 12, 220),
        )
        draw.text(
            (label_x, y + max(12, round(height / 65))),
            label,
            font=label_font,
            fill=(132, 158, 152, 255),
            stroke_width=1,
            stroke_fill=(0, 14, 12, 220),
        )
        draw.text(
            (value_x, y + max(25, round(height / 34))),
            text,
            font=value_font,
            fill=color,
            stroke_width=1,
            stroke_fill=(0, 14, 12, 235),
        )
        x += item_width + gap


def _metric_strip_y(
    width: int,
    height: int,
    item_height: int,
    position: str,
    portrait_center_gap_ratio: float = 0.24,
) -> int:
    if height > width:
        gap_ratio = min(0.36, max(0.18, portrait_center_gap_ratio))
        gap = max(48, round(height * gap_ratio))
        center_y = height / 2
        if position.upper() == "TOP":
            return max(0, round(center_y - item_height - gap))
        return min(height - item_height, round(center_y + gap))
    margin = max(18, round(height * 0.06))
    if position.upper() == "TOP":
        return margin
    return height - item_height - margin


def _draw_paddle_angle_annotations(
    draw: ImageDraw.ImageDraw,
    frame: dict[str, Any],
    reference: str,
    label_position: str,
    width: int,
    height: int,
    portrait_center_gap_ratio: float = 0.24,
) -> None:
    angles = frame.get("angles", [])
    if not isinstance(angles, list):
        return
    reference_name = reference.upper()
    line_width = max(2, round(min(width, height) / 260))
    valid_items: list[tuple[dict[str, Any], tuple[float, float, float, float], float]] = []
    for item in angles:
        if not isinstance(item, dict):
            continue
        paddle_line = _valid_line(item.get("paddle_centerline_xyxy"))
        if not paddle_line:
            continue
        value = _angle_value_for_reference(item, reference_name)
        if value is None:
            continue
        valid_items.append((item, paddle_line, value))
    labels: list[str] = []
    show_index = len(valid_items) > 1
    for index, (item, paddle_line, value) in enumerate(valid_items, start=1):
        boat_line = _valid_line(item.get("boat_centerline_xyxy"))
        if reference_name == "BOAT" and boat_line:
            draw.line(
                tuple(boat_line),
                fill=(96, 190, 255, 225),
                width=max(3, line_width + 1),
            )
        draw.line(tuple(paddle_line), fill=(255, 190, 74, 235), width=line_width)
        center = _line_center(paddle_line)
        labels.append(f"{index}: {value:.1f}°" if show_index else f"{value:.1f}°")
        _draw_export_badge(
            draw,
            (center[0], center[1] - max(16, round(height * 0.03))),
            labels[-1],
            width,
            height,
        )
    if labels:
        cadence = _cadence_for_reference(frame, reference_name)
        _draw_paddle_angle_strip(
            draw,
            labels,
            reference_name,
            cadence,
            label_position,
            width,
            height,
            portrait_center_gap_ratio,
        )


def _draw_paddle_angle_strip(
    draw: ImageDraw.ImageDraw,
    labels: list[str],
    reference: str,
    cadence: dict[str, float | None],
    position: str,
    width: int,
    height: int,
    portrait_center_gap_ratio: float = 0.24,
) -> None:
    value_font = _load_font(max(12, round(height / 58)), bold=True)
    label_font = _load_font(max(8, round(height / 88)), bold=True)
    chinese_font = _load_cjk_font(max(9, round(height / 82)), bold=True)
    chinese_title, english_title = _paddle_reference_labels(reference)
    chinese_line = f"{chinese_title}    瞬时桨频    平均桨频"
    english_line = f"{english_title}    INST SPM    AVG SPM"
    value_line = (
        f"{'   '.join(labels)}    "
        f"{_format_spm(cadence.get('instant_spm'))}    "
        f"{_format_spm(cadence.get('average_spm'))}"
    )
    chinese_box = draw.textbbox((0, 0), chinese_line, font=chinese_font)
    english_box = draw.textbbox((0, 0), english_line, font=label_font)
    value_box = draw.textbbox((0, 0), value_line, font=value_font)
    padding_y = max(5, round(height * 0.008))
    panel_height = (
        chinese_box[3]
        - chinese_box[1]
        + english_box[3]
        - english_box[1]
        + value_box[3]
        - value_box[1]
        + padding_y * 4
    )
    y = _metric_strip_y(
        width,
        height,
        panel_height,
        position,
        portrait_center_gap_ratio,
    )
    _draw_centered_text(
        draw,
        chinese_line,
        chinese_font,
        width / 2,
        y + padding_y,
        (255, 211, 128, 255),
    )
    english_y = y + padding_y * 2 + chinese_box[3] - chinese_box[1]
    _draw_centered_text(
        draw,
        english_line,
        label_font,
        width / 2,
        english_y,
        (255, 211, 128, 255),
    )
    _draw_centered_text(
        draw,
        value_line,
        value_font,
        width / 2,
        english_y + padding_y + english_box[3] - english_box[1],
        (255, 238, 202, 255),
    )


def _draw_final_statistics(
    draw: ImageDraw.ImageDraw,
    summary: dict[str, Any],
    profile: str,
    width: int,
    height: int,
) -> None:
    definitions = (
        (
            ("LEFT_ELBOW_ANGLE", "左肘角度", "LEFT ELBOW", "°", "°", 1),
            ("RIGHT_ELBOW_ANGLE", "右肘角度", "RIGHT ELBOW", "°", "°", 1),
            ("TORSO_LEAN", "躯干倾斜", "TORSO LEAN", "°", "°", 1),
        )
        if profile == "SIDE"
        else (
            ("SHOULDER_TILT", "肩部倾斜", "SHOULDER TILT", "°", "°", 1),
            ("TORSO_LATERAL_LEAN", "躯干倾斜", "TORSO LEAN", "°", "°", 1),
            ("HEAD_OFFSET", "头部偏移", "HEAD OFFSET", " 肩宽", " SW", 2),
        )
    )
    lines: list[tuple[str, str]] = []
    for key, chinese_label, label, chinese_suffix, suffix, digits in definitions:
        minimum = summary.get(f"{key}_MIN")
        average = summary.get(f"{key}_AVG")
        maximum = summary.get(f"{key}_MAX")
        if not all(_metric_visible(metric) for metric in (minimum, average, maximum)):
            continue
        assert isinstance(minimum, dict)
        assert isinstance(average, dict)
        assert isinstance(maximum, dict)
        lines.append(
            (
                f"{chinese_label}   最低 {float(minimum['value']):.{digits}f}"
                f"{chinese_suffix}   平均 {float(average['value']):.{digits}f}"
                f"{chinese_suffix}   最高 {float(maximum['value']):.{digits}f}"
                f"{chinese_suffix}",
                f"{label}   LOW {float(minimum['value']):.{digits}f}{suffix}   "
                f"AVG {float(average['value']):.{digits}f}{suffix}   "
                f"HIGH {float(maximum['value']):.{digits}f}{suffix}",
            )
        )
    if not lines:
        return
    title_font = _load_font(max(13, round(height / 42)), bold=True)
    value_font = _load_font(max(10, round(height / 58)), bold=True)
    chinese_title_font = _load_cjk_font(max(15, round(height / 38)), bold=True)
    chinese_value_font = _load_cjk_font(max(11, round(height / 54)), bold=True)
    line_gap = max(7, round(height * 0.012))
    title = "CLIP STATISTICS"
    chinese_title = "视频统计"
    chinese_title_box = draw.textbbox((0, 0), chinese_title, font=chinese_title_font)
    title_box = draw.textbbox((0, 0), title, font=title_font)
    line_boxes = [
        (
            draw.textbbox((0, 0), chinese_line, font=chinese_value_font),
            draw.textbbox((0, 0), english_line, font=value_font),
        )
        for chinese_line, english_line in lines
    ]
    total_height = (
        chinese_title_box[3]
        - chinese_title_box[1]
        + title_box[3]
        - title_box[1]
        + line_gap * 2
        + sum(
            chinese_box[3]
            - chinese_box[1]
            + english_box[3]
            - english_box[1]
            + line_gap * 2
            for chinese_box, english_box in line_boxes
        )
    )
    y = (height - total_height) / 2
    _draw_centered_text(
        draw,
        chinese_title,
        chinese_title_font,
        width / 2,
        y,
        (255, 255, 255, 255),
    )
    y += chinese_title_box[3] - chinese_title_box[1] + max(3, line_gap // 2)
    _draw_centered_text(draw, title, title_font, width / 2, y, (255, 255, 255, 255))
    y += title_box[3] - title_box[1] + line_gap * 2
    for (chinese_line, english_line), (
        chinese_box,
        english_box,
    ) in zip(lines, line_boxes, strict=True):
        _draw_centered_text(
            draw,
            chinese_line,
            chinese_value_font,
            width / 2,
            y,
            (239, 252, 249, 255),
        )
        y += chinese_box[3] - chinese_box[1] + max(3, line_gap // 2)
        _draw_centered_text(
            draw,
            english_line,
            value_font,
            width / 2,
            y,
            (229, 248, 243, 255),
        )
        y += english_box[3] - english_box[1] + line_gap * 2


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    center_x: float,
    y: float,
    fill: tuple[int, int, int, int],
) -> None:
    box = draw.textbbox((0, 0), text, font=font, stroke_width=1)
    x = center_x - (box[2] - box[0]) / 2
    draw.text(
        (x, y),
        text,
        font=font,
        fill=fill,
        stroke_width=2,
        stroke_fill=(0, 12, 10, 230),
    )


def _load_font(
    size: int,
    *,
    bold: bool = False,
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(filename, size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def _load_cjk_font(
    size: int,
    *,
    bold: bool = False,
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return _load_font(size, bold=bold)


def _draw_angle_annotations(
    draw: ImageDraw.ImageDraw,
    pose_frame: dict[str, Any],
    metric_frame: dict[str, Any],
    profile: str,
    width: int,
    height: int,
) -> None:
    landmarks = {
        landmark["name"]: landmark
        for landmark in pose_frame.get("landmarks", [])
        if isinstance(landmark, dict) and "name" in landmark
    }
    metrics = metric_frame.get("metrics", {})
    if not isinstance(metrics, dict):
        return
    if profile == "SIDE":
        _draw_joint_angle(
            draw,
            landmarks,
            metrics.get("LEFT_ELBOW_ANGLE"),
            "LEFT_SHOULDER",
            "LEFT_ELBOW",
            "LEFT_WRIST",
            "L elbow",
            width,
            height,
        )
        _draw_joint_angle(
            draw,
            landmarks,
            metrics.get("RIGHT_ELBOW_ANGLE"),
            "RIGHT_SHOULDER",
            "RIGHT_ELBOW",
            "RIGHT_WRIST",
            "R elbow",
            width,
            height,
        )
        _draw_torso_angle(
            draw,
            landmarks,
            metrics.get("TORSO_LEAN"),
            False,
            width,
            height,
        )
        return
    _draw_shoulder_angle(
        draw,
        landmarks,
        metrics.get("SHOULDER_TILT"),
        width,
        height,
    )
    _draw_torso_angle(
        draw,
        landmarks,
        metrics.get("TORSO_LATERAL_LEAN"),
        True,
        width,
        height,
    )


def _draw_joint_angle(
    draw: ImageDraw.ImageDraw,
    landmarks: dict[str, dict[str, Any]],
    metric: object,
    first_name: str,
    vertex_name: str,
    third_name: str,
    label: str,
    width: int,
    height: int,
) -> None:
    first = landmarks.get(first_name)
    vertex = landmarks.get(vertex_name)
    third = landmarks.get(third_name)
    if not first or not vertex or not third or not _metric_visible(metric):
        return
    assert isinstance(metric, dict)
    p1 = _pixel_point(first, width, height)
    center = _pixel_point(vertex, width, height)
    p3 = _pixel_point(third, width, height)
    start = math.atan2(p1[1] - center[1], p1[0] - center[0])
    end = math.atan2(p3[1] - center[1], p3[0] - center[0])
    _draw_export_arc_label(
        draw,
        center,
        start,
        end,
        f"{label} {float(metric['value']):.1f}°",
        width,
        height,
    )


def _draw_shoulder_angle(
    draw: ImageDraw.ImageDraw,
    landmarks: dict[str, dict[str, Any]],
    metric: object,
    width: int,
    height: int,
) -> None:
    left = landmarks.get("LEFT_SHOULDER")
    right = landmarks.get("RIGHT_SHOULDER")
    if not left or not right or not _metric_visible(metric):
        return
    assert isinstance(metric, dict)
    p1 = _pixel_point(left, width, height)
    p2 = _pixel_point(right, width, height)
    center = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
    direction = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    _draw_export_reference(draw, center, 0, height)
    value = float(metric["value"])
    _draw_export_arc_label(
        draw,
        center,
        0,
        direction,
        f"Shoulder {'+' if value > 0 else ''}{value:.1f}°",
        width,
        height,
        radius=max(14, round(height * 0.03)),
    )


def _draw_torso_angle(
    draw: ImageDraw.ImageDraw,
    landmarks: dict[str, dict[str, Any]],
    metric: object,
    use_centers: bool,
    width: int,
    height: int,
) -> None:
    if not _metric_visible(metric):
        return
    assert isinstance(metric, dict)
    if use_centers:
        required = [
            landmarks.get("LEFT_SHOULDER"),
            landmarks.get("RIGHT_SHOULDER"),
            landmarks.get("LEFT_HIP"),
            landmarks.get("RIGHT_HIP"),
        ]
        if not all(required):
            return
        left_shoulder, right_shoulder, left_hip, right_hip = required
        assert left_shoulder and right_shoulder and left_hip and right_hip
        shoulder = (
            (float(left_shoulder["x"]) + float(right_shoulder["x"])) * width / 2,
            (float(left_shoulder["y"]) + float(right_shoulder["y"])) * height / 2,
        )
        hip = (
            (float(left_hip["x"]) + float(right_hip["x"])) * width / 2,
            (float(left_hip["y"]) + float(right_hip["y"])) * height / 2,
        )
    else:
        candidates = []
        for side in ("LEFT", "RIGHT"):
            shoulder_point = landmarks.get(f"{side}_SHOULDER")
            hip_point = landmarks.get(f"{side}_HIP")
            if shoulder_point and hip_point:
                confidence = min(
                    float(shoulder_point.get("confidence", 0)),
                    float(hip_point.get("confidence", 0)),
                )
                candidates.append((confidence, shoulder_point, hip_point))
        if not candidates:
            return
        _, shoulder_point, hip_point = max(candidates, key=lambda item: item[0])
        shoulder = _pixel_point(shoulder_point, width, height)
        hip = _pixel_point(hip_point, width, height)
    vertical = -math.pi / 2
    direction = math.atan2(shoulder[1] - hip[1], shoulder[0] - hip[0])
    _draw_export_reference(draw, hip, vertical, height)
    value = float(metric["value"])
    _draw_export_arc_label(
        draw,
        hip,
        vertical,
        direction,
        f"Torso {'+' if value > 0 else ''}{value:.1f}°",
        width,
        height,
        radius=max(16, round(height * 0.035)),
    )


def _draw_export_arc_label(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    start: float,
    end: float,
    text: str,
    width: int,
    height: int,
    radius: int | None = None,
) -> None:
    arc_radius = radius or max(16, round(height * 0.035))
    delta = end - start
    while delta > math.pi:
        delta -= math.pi * 2
    while delta < -math.pi:
        delta += math.pi * 2
    steps = max(8, round(abs(delta) * 12))
    points = [
        (
            center[0] + math.cos(start + delta * index / steps) * arc_radius,
            center[1] + math.sin(start + delta * index / steps) * arc_radius,
        )
        for index in range(steps + 1)
    ]
    line_width = max(2, round(min(width, height) / 300))
    draw.line(points, fill=(142, 220, 255, 245), width=line_width, joint="curve")
    middle = start + delta / 2
    label_center = (
        center[0] + math.cos(middle) * (arc_radius + max(13, round(height * 0.025))),
        center[1] + math.sin(middle) * (arc_radius + max(13, round(height * 0.025))),
    )
    _draw_export_badge(draw, label_center, text, width, height)


def _draw_export_reference(
    draw: ImageDraw.ImageDraw,
    origin: tuple[float, float],
    angle: float,
    height: int,
) -> None:
    length = max(28, round(height * 0.07))
    end = (
        origin[0] + math.cos(angle) * length,
        origin[1] + math.sin(angle) * length,
    )
    draw.line((origin, end), fill=(142, 220, 255, 170), width=1)


def _draw_export_badge(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    text: str,
    width: int,
    height: int,
) -> None:
    font = ImageFont.load_default(size=max(8, round(height / 75)))
    box = draw.textbbox((0, 0), text, font=font)
    padding = max(4, round(width / 320))
    badge_width = box[2] - box[0] + padding * 2
    badge_height = box[3] - box[1] + padding * 2
    x = min(max(0, center[0] - badge_width / 2), width - badge_width)
    y = min(max(0, center[1] - badge_height / 2), height - badge_height)
    draw.rectangle(
        (x, y, x + badge_width, y + badge_height),
        fill=(4, 18, 21, 225),
        outline=(142, 220, 255, 165),
        width=1,
    )
    draw.text(
        (x + padding, y + padding),
        text,
        font=font,
        fill=(188, 236, 255, 255),
    )


def _metric_visible(metric: object) -> bool:
    return (
        isinstance(metric, dict)
        and metric.get("value") is not None
        and float(metric.get("confidence", 0)) >= 0.55
    )


def _pixel_point(
    landmark: dict[str, Any],
    width: int,
    height: int,
) -> tuple[float, float]:
    return float(landmark["x"]) * width, float(landmark["y"]) * height


def _format_value(
    value: object,
    suffix: str,
    confidence: float,
    signed: bool,
    digits: int,
) -> str:
    if value is None or confidence < 0.55:
        return "-"
    numeric = float(value)
    sign = "+" if signed and numeric > 0 else ""
    return f"{sign}{numeric:.{digits}f}{suffix}"


def _format_spm(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


def _segmentation_frame_groups(payload: dict[str, Any]) -> list[dict[str, Any]]:
    frames = _frames(payload)
    groups: dict[int, list[dict[str, Any]]] = {}
    for frame in frames:
        try:
            timestamp_ms = int(frame.get("timestamp_ms", -1))
        except (TypeError, ValueError):
            continue
        if timestamp_ms < 0:
            continue
        groups.setdefault(timestamp_ms, []).append(frame)
    cadence_by_reference = {
        reference: _estimate_spm_by_timestamp(frames, reference)
        for reference in ("BOAT", "HORIZONTAL", "VERTICAL")
    }
    return [
        {
            "timestamp_ms": timestamp_ms,
            "angles": angles,
            "cadence": {
                reference: cadence.get(timestamp_ms, {})
                for reference, cadence in cadence_by_reference.items()
            },
        }
        for timestamp_ms, angles in sorted(groups.items())
    ]


def _estimate_spm_by_timestamp(
    frames: list[dict[str, Any]],
    reference: str,
) -> dict[int, dict[str, float | None]]:
    values_by_timestamp: dict[int, list[float]] = {}
    for frame in frames:
        try:
            timestamp_ms = int(frame.get("timestamp_ms", -1))
        except (TypeError, ValueError):
            continue
        value = _angle_value_for_reference(frame, reference)
        if timestamp_ms >= 0 and value is not None:
            values_by_timestamp.setdefault(timestamp_ms, []).append(value)
    series = [
        (timestamp_ms, sum(values) / len(values))
        for timestamp_ms, values in sorted(values_by_timestamp.items())
        if values
    ]
    if len(series) < 5:
        return {
            timestamp_ms: {"instant_spm": None, "average_spm": None}
            for timestamp_ms in values_by_timestamp
        }

    smoothed = _smooth_angle_series(series)
    peaks: list[int] = []
    for index in range(1, len(smoothed) - 1):
        previous_value = smoothed[index - 1][1]
        timestamp_ms, value = smoothed[index]
        next_value = smoothed[index + 1][1]
        if value < previous_value or value < next_value:
            continue
        local_floor = min(previous_value, next_value)
        if value - local_floor < 2.0:
            continue
        if peaks and timestamp_ms - peaks[-1] < 300:
            if value > dict(smoothed).get(peaks[-1], value):
                peaks[-1] = timestamp_ms
            continue
        peaks.append(timestamp_ms)

    cadence: dict[int, dict[str, float | None]] = {}
    intervals: list[int] = []
    peak_index = 0
    for timestamp_ms, _ in series:
        while peak_index + 1 < len(peaks) and peaks[peak_index + 1] <= timestamp_ms:
            interval = peaks[peak_index + 1] - peaks[peak_index]
            if 300 <= interval <= 3000:
                intervals.append(interval)
            peak_index += 1
        instant = 60000 / intervals[-1] if intervals else None
        average = 60000 / (sum(intervals) / len(intervals)) if intervals else None
        cadence[timestamp_ms] = {"instant_spm": instant, "average_spm": average}
    return cadence


def _smooth_angle_series(series: list[tuple[int, float]]) -> list[tuple[int, float]]:
    smoothed: list[tuple[int, float]] = []
    for index, (timestamp_ms, _) in enumerate(series):
        window = series[max(0, index - 1) : min(len(series), index + 2)]
        smoothed.append(
            (timestamp_ms, sum(value for _, value in window) / len(window))
        )
    return smoothed


def _cadence_for_reference(
    frame: dict[str, Any],
    reference: str,
) -> dict[str, float | None]:
    cadence = frame.get("cadence", {})
    if not isinstance(cadence, dict):
        return {"instant_spm": None, "average_spm": None}
    reference_cadence = cadence.get(reference, {})
    if not isinstance(reference_cadence, dict):
        return {"instant_spm": None, "average_spm": None}
    return {
        "instant_spm": _finite_float(reference_cadence.get("instant_spm")),
        "average_spm": _finite_float(reference_cadence.get("average_spm")),
    }


def _finite_float(value: object) -> float | None:
    if not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _paddle_reference_labels(reference: str) -> tuple[str, str]:
    return ("桨角度", "PADDLE ANGLE")


def _angle_value_for_reference(item: dict[str, Any], reference: str) -> float | None:
    key = {
        "BOAT": "paddle_to_boat_degrees",
        "HORIZONTAL": "paddle_to_horizontal_degrees",
        "VERTICAL": "paddle_to_vertical_degrees",
    }.get(reference)
    if not key:
        return None
    value = item.get(key)
    if not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _valid_line(value: object) -> tuple[float, float, float, float] | None:
    if not isinstance(value, list | tuple) or len(value) != 4:
        return None
    try:
        line = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None
    return line if all(math.isfinite(item) for item in line) else None


def _line_center(line: tuple[float, float, float, float]) -> tuple[float, float]:
    return (line[0] + line[2]) / 2, (line[1] + line[3]) / 2


def _frames(payload: dict[str, Any]) -> list[dict[str, Any]]:
    frames = payload.get("frames", [])
    if not isinstance(frames, list):
        return []
    return [frame for frame in frames if isinstance(frame, dict)]


def _nearest_frame(
    frames: list[dict[str, Any]],
    cursor: int,
    timestamp_ms: int,
) -> tuple[int, dict[str, Any] | None]:
    if not frames:
        return 0, None
    cursor = min(cursor, len(frames) - 1)
    while (
        cursor + 1 < len(frames)
        and int(frames[cursor + 1].get("timestamp_ms", 0)) <= timestamp_ms
    ):
        cursor += 1
    candidates = [frames[cursor]]
    if cursor + 1 < len(frames):
        candidates.append(frames[cursor + 1])
    nearest = min(
        candidates,
        key=lambda frame: abs(int(frame.get("timestamp_ms", 0)) - timestamp_ms),
    )
    if math.fabs(int(nearest.get("timestamp_ms", 0)) - timestamp_ms) > 100:
        return cursor, None
    return cursor, nearest
