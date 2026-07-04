from kayak_api.config import Settings
from kayak_api.models import ValidationOutcome, VideoMetadata
from kayak_api.video import validate_metadata


def test_accepts_supported_video() -> None:
    result = validate_metadata(
        VideoMetadata(
            duration_seconds=20,
            width=1920,
            height=1080,
            frame_rate=60,
            codec="h264",
            container="mov,mp4",
        ),
        Settings(),
    )

    assert result.outcome == ValidationOutcome.ACCEPTED
    assert result.issues == []


def test_rejects_low_frame_rate() -> None:
    result = validate_metadata(
        VideoMetadata(
            duration_seconds=20,
            width=1920,
            height=1080,
            frame_rate=24,
        ),
        Settings(),
    )

    assert result.outcome == ValidationOutcome.REJECTED
    assert "FRAME_RATE_TOO_LOW" in {issue.code for issue in result.issues}
