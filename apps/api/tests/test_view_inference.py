from kayak_api.models import EffectiveView
from kayak_api.pose import Landmark2D, LandmarkName, PoseFrame, PoseResult
from kayak_api.view_inference import infer_view_from_pose


def landmark(name: LandmarkName, x: float, y: float, confidence: float = 0.9) -> Landmark2D:
    return Landmark2D(name=name, x=x, y=y, confidence=confidence)


def pose_with_repeated_frame(*landmarks: Landmark2D) -> PoseResult:
    return PoseResult(
        model_name="test",
        model_version="1",
        sample_fps=30,
        total_decoded_frames=18,
        frames=tuple(
            PoseFrame(
                frame_index=index,
                timestamp_ms=index * 33,
                person_confidence=0.9,
                landmarks=landmarks,
            )
            for index in range(18)
        ),
    )


def test_infers_side_view_from_overlapping_body_width() -> None:
    result = infer_view_from_pose(
        pose_with_repeated_frame(
            landmark(LandmarkName.NOSE, 0.5, 0.2),
            landmark(LandmarkName.LEFT_SHOULDER, 0.49, 0.32),
            landmark(LandmarkName.RIGHT_SHOULDER, 0.54, 0.31),
            landmark(LandmarkName.LEFT_HIP, 0.48, 0.62),
            landmark(LandmarkName.RIGHT_HIP, 0.53, 0.61),
        )
    )

    assert result.inferred_view == EffectiveView.SIDE
    assert result.confidence > 0.6


def test_infers_front_view_from_wide_body_and_visible_face() -> None:
    result = infer_view_from_pose(
        pose_with_repeated_frame(
            landmark(LandmarkName.NOSE, 0.5, 0.2, 0.9),
            landmark(LandmarkName.LEFT_EAR, 0.45, 0.22, 0.8),
            landmark(LandmarkName.RIGHT_EAR, 0.55, 0.22, 0.8),
            landmark(LandmarkName.LEFT_SHOULDER, 0.35, 0.32),
            landmark(LandmarkName.RIGHT_SHOULDER, 0.65, 0.32),
            landmark(LandmarkName.LEFT_HIP, 0.4, 0.62),
            landmark(LandmarkName.RIGHT_HIP, 0.6, 0.62),
        )
    )

    assert result.inferred_view == EffectiveView.FRONT
    assert result.confidence > 0.65


def test_infers_back_view_from_wide_body_and_weak_face() -> None:
    result = infer_view_from_pose(
        pose_with_repeated_frame(
            landmark(LandmarkName.NOSE, 0.5, 0.2, 0.1),
            landmark(LandmarkName.LEFT_EAR, 0.45, 0.22, 0.2),
            landmark(LandmarkName.RIGHT_EAR, 0.55, 0.22, 0.2),
            landmark(LandmarkName.LEFT_SHOULDER, 0.35, 0.32),
            landmark(LandmarkName.RIGHT_SHOULDER, 0.65, 0.32),
            landmark(LandmarkName.LEFT_HIP, 0.4, 0.62),
            landmark(LandmarkName.RIGHT_HIP, 0.6, 0.62),
        )
    )

    assert result.inferred_view == EffectiveView.BACK
    assert result.confidence > 0.6


def test_returns_unknown_when_geometry_is_ambiguous() -> None:
    result = infer_view_from_pose(
        pose_with_repeated_frame(
            landmark(LandmarkName.NOSE, 0.5, 0.2, 0.4),
            landmark(LandmarkName.LEFT_SHOULDER, 0.42, 0.32),
            landmark(LandmarkName.RIGHT_SHOULDER, 0.57, 0.32),
            landmark(LandmarkName.LEFT_HIP, 0.43, 0.62),
            landmark(LandmarkName.RIGHT_HIP, 0.56, 0.62),
        )
    )

    assert result.inferred_view == EffectiveView.UNKNOWN
