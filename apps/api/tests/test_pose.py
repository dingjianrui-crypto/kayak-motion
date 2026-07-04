import pytest

from kayak_api.pose import (
    Landmark2D,
    LandmarkName,
    PoseFrame,
    PoseResult,
)


def test_landmark_requires_normalized_coordinates() -> None:
    with pytest.raises(ValueError, match="normalized"):
        Landmark2D(
            name=LandmarkName.LEFT_ELBOW,
            x=1.2,
            y=0.5,
            confidence=0.9,
        )


def test_landmark_requires_normalized_confidence() -> None:
    with pytest.raises(ValueError, match="confidence"):
        Landmark2D(
            name=LandmarkName.LEFT_ELBOW,
            x=0.2,
            y=0.5,
            confidence=-0.1,
        )


def test_pose_result_serializes_landmark_names() -> None:
    result = PoseResult(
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
                    Landmark2D(
                        name=LandmarkName.LEFT_ELBOW,
                        x=0.2,
                        y=0.5,
                        confidence=0.9,
                    ),
                ),
            ),
        ),
    )

    assert result.to_dict()["frames"][0]["landmarks"][0]["name"] == "LEFT_ELBOW"
