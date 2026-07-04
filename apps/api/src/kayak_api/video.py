from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kayak_api.config import Settings
from kayak_api.models import (
    ValidationIssue,
    ValidationOutcome,
    VideoMetadata,
)


class VideoProbeError(RuntimeError):
    pass


@dataclass(frozen=True)
class ValidationResult:
    outcome: ValidationOutcome
    metadata: VideoMetadata | None
    issues: list[ValidationIssue]


async def probe_video(path: Path) -> VideoMetadata:
    process = await asyncio.create_subprocess_exec(
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    if process.returncode != 0:
        detail = stderr.decode(errors="replace").strip() or "ffprobe failed"
        raise VideoProbeError(detail)

    try:
        payload = json.loads(stdout)
        return _parse_probe(payload)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise VideoProbeError("Unable to parse video metadata") from error


def validate_metadata(metadata: VideoMetadata, settings: Settings) -> ValidationResult:
    rejecting: list[ValidationIssue] = []
    limitations: list[ValidationIssue] = []

    if metadata.duration_seconds < settings.min_video_seconds:
        rejecting.append(
            ValidationIssue(
                code="VIDEO_TOO_SHORT",
                message=(
                    f"Video is {metadata.duration_seconds:.1f}s; "
                    f"at least {settings.min_video_seconds:.0f}s is required."
                ),
                guidance="Record enough continuous paddling to include at least eight strokes.",
            )
        )
    if metadata.duration_seconds > settings.max_video_seconds:
        rejecting.append(
            ValidationIssue(
                code="VIDEO_TOO_LONG",
                message=(
                    f"Video is {metadata.duration_seconds:.1f}s; "
                    f"the current limit is {settings.max_video_seconds:.0f}s."
                ),
                guidance="Trim the video to the clearest continuous paddling segment.",
            )
        )
    if metadata.frame_rate + 0.01 < settings.min_frame_rate:
        rejecting.append(
            ValidationIssue(
                code="FRAME_RATE_TOO_LOW",
                message=(
                    f"Video frame rate is {metadata.frame_rate:.1f} fps; "
                    f"at least {settings.min_frame_rate:.0f} fps is required."
                ),
                guidance="Record at 60 fps when possible, or at least 30 fps.",
            )
        )
    short_side = min(metadata.width, metadata.height)
    if short_side < settings.min_short_side_pixels:
        limitations.append(
            ValidationIssue(
                code="RESOLUTION_BELOW_TARGET",
                message=(
                    f"The short side is {short_side}px; "
                    f"{settings.min_short_side_pixels}px is preferred."
                ),
                guidance="Upload the original recording rather than a compressed copy.",
            )
        )

    if rejecting:
        return ValidationResult(
            outcome=ValidationOutcome.REJECTED,
            metadata=metadata,
            issues=[*rejecting, *limitations],
        )
    if limitations:
        return ValidationResult(
            outcome=ValidationOutcome.ACCEPTED_WITH_LIMITATIONS,
            metadata=metadata,
            issues=limitations,
        )
    return ValidationResult(
        outcome=ValidationOutcome.ACCEPTED,
        metadata=metadata,
        issues=[],
    )


def _parse_probe(payload: dict[str, Any]) -> VideoMetadata:
    streams = payload.get("streams", [])
    video_stream = next(stream for stream in streams if stream.get("codec_type") == "video")
    format_data = payload.get("format", {})
    duration = float(video_stream.get("duration") or format_data["duration"])
    frame_rate = _parse_rate(
        video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
    )
    format_name = format_data.get("format_name")
    return VideoMetadata(
        duration_seconds=duration,
        width=int(video_stream["width"]),
        height=int(video_stream["height"]),
        frame_rate=frame_rate,
        codec=video_stream.get("codec_name"),
        container=format_name,
        has_audio=any(stream.get("codec_type") == "audio" for stream in streams),
    )


def _parse_rate(value: str) -> float:
    numerator_raw, denominator_raw = value.split("/", 1)
    numerator = float(numerator_raw)
    denominator = float(denominator_raw)
    return numerator / denominator if denominator else 0.0
