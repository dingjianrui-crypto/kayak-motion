from pathlib import Path

from kayak_api.config import Settings
from kayak_api.models import (
    AnalysisStatus,
    CreateAnalysisRequest,
    JobMessage,
    VideoMetadata,
    ViewType,
)
from kayak_api.pose import (
    Landmark2D,
    LandmarkName,
    PoseFrame,
    PoseResult,
)
from kayak_api.repository import SQLiteAnalysisRepository
from kayak_api.storage import LocalBlobStore
from kayak_api.worker import AnalysisWorker


class FakePoseEstimator:
    name = "fake"

    def __init__(self, pose_result: PoseResult | None = None) -> None:
        self.pose_result = pose_result

    async def infer_video(
        self,
        video_path: Path,
        width: int,
        height: int,
    ) -> PoseResult:
        if self.pose_result:
            return self.pose_result
        return PoseResult(
            model_name=self.name,
            model_version="test",
            sample_fps=30,
            total_decoded_frames=1,
            frames=(
                PoseFrame(
                    frame_index=0,
                    timestamp_ms=0,
                    person_confidence=0.9,
                    landmarks=(
                        Landmark2D(
                            name=LandmarkName.LEFT_SHOULDER,
                            x=0.4,
                            y=0.3,
                            confidence=0.9,
                        ),
                    ),
                ),
            ),
        )


def landmark(name: LandmarkName, x: float, y: float, confidence: float = 0.9) -> Landmark2D:
    return Landmark2D(name=name, x=x, y=y, confidence=confidence)


def repeated_pose(*landmarks: Landmark2D) -> PoseResult:
    return PoseResult(
        model_name="fake",
        model_version="test",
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


async def test_worker_persists_pose_result(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(
        database_path=tmp_path / "kayak.db",
        storage_root=tmp_path / "objects",
    )
    repository = SQLiteAnalysisRepository(settings.database_path)
    storage = LocalBlobStore(settings.storage_root, "test-secret")
    await repository.initialize()
    await storage.initialize()

    analysis_id = "an_1234567890"
    object_key = "local/12/an_1234567890/original/video.mp4"
    await repository.create(
        analysis_id,
        CreateAnalysisRequest(
            filename="video.mp4",
            content_type="video/mp4",
            size_bytes=1,
            declared_view=ViewType.FRONT,
        ),
        object_key,
    )
    source_path = settings.storage_root / object_key
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(b"x")
    await repository.mark_uploaded(analysis_id, 1)
    await repository.update_status(
        analysis_id,
        AnalysisStatus.QUEUED,
        10,
        "Queued",
    )

    async def fake_probe(_: Path) -> VideoMetadata:
        return VideoMetadata(
            duration_seconds=10,
            width=1280,
            height=720,
            frame_rate=30,
        )

    monkeypatch.setattr("kayak_api.worker.probe_video", fake_probe)
    worker = AnalysisWorker(repository, storage, settings, FakePoseEstimator())
    await worker.handle(
        JobMessage(
            job_id="job_test",
            job_type="ANALYZE_VIDEO",
            analysis_id=analysis_id,
        )
    )

    completed = await repository.get(analysis_id)
    assert completed.status == AnalysisStatus.COMPLETED
    assert completed.pose_summary is not None
    assert completed.pose_summary.pose_coverage == 1
    assert "POSE_LANDMARKS" in completed.capabilities
    assert "FRONT_METRICS" in completed.capabilities
    pose_key = await repository.get_pose_object_key(analysis_id)
    assert pose_key is not None
    pose_payload = await storage.read_json(pose_key)
    assert pose_payload["frames"][0]["landmarks"][0]["name"] == "LEFT_SHOULDER"
    metric_key = await repository.get_metric_object_key(analysis_id)
    assert metric_key is not None
    metric_payload = await storage.read_json(metric_key)
    assert metric_payload["profile"] == "FRONT"


async def test_worker_auto_mode_uses_inferred_side_profile(
    tmp_path: Path,
    monkeypatch,
) -> None:
    settings = Settings(
        database_path=tmp_path / "kayak.db",
        storage_root=tmp_path / "objects",
    )
    repository = SQLiteAnalysisRepository(settings.database_path)
    storage = LocalBlobStore(settings.storage_root, "test-secret")
    await repository.initialize()
    await storage.initialize()

    analysis_id = "an_auto_side"
    object_key = "local/au/an_auto_side/original/video.mp4"
    await repository.create(
        analysis_id,
        CreateAnalysisRequest(
            filename="video.mp4",
            content_type="video/mp4",
            size_bytes=1,
            declared_view=ViewType.AUTO,
        ),
        object_key,
    )
    source_path = settings.storage_root / object_key
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(b"x")
    await repository.mark_uploaded(analysis_id, 1)
    await repository.update_status(analysis_id, AnalysisStatus.QUEUED, 10, "Queued")

    async def fake_probe(_: Path) -> VideoMetadata:
        return VideoMetadata(
            duration_seconds=10,
            width=1280,
            height=720,
            frame_rate=30,
        )

    monkeypatch.setattr("kayak_api.worker.probe_video", fake_probe)
    pose = repeated_pose(
        landmark(LandmarkName.NOSE, 0.5, 0.2),
        landmark(LandmarkName.LEFT_SHOULDER, 0.49, 0.32),
        landmark(LandmarkName.RIGHT_SHOULDER, 0.54, 0.31),
        landmark(LandmarkName.LEFT_ELBOW, 0.56, 0.42),
        landmark(LandmarkName.RIGHT_ELBOW, 0.52, 0.42),
        landmark(LandmarkName.LEFT_WRIST, 0.62, 0.45),
        landmark(LandmarkName.RIGHT_WRIST, 0.46, 0.45),
        landmark(LandmarkName.LEFT_HIP, 0.48, 0.62),
        landmark(LandmarkName.RIGHT_HIP, 0.53, 0.61),
    )
    worker = AnalysisWorker(repository, storage, settings, FakePoseEstimator(pose))
    await worker.handle(
        JobMessage(
            job_id="job_test",
            job_type="ANALYZE_VIDEO",
            analysis_id=analysis_id,
        )
    )

    completed = await repository.get(analysis_id)
    assert completed.status == AnalysisStatus.COMPLETED
    assert completed.declared_view == ViewType.AUTO
    assert completed.inferred_view == "SIDE"
    assert completed.effective_view == "SIDE"
    assert "SIDE_METRICS" in completed.capabilities
    metric_key = await repository.get_metric_object_key(analysis_id)
    assert metric_key is not None
    metric_payload = await storage.read_json(metric_key)
    assert metric_payload["profile"] == "SIDE"
