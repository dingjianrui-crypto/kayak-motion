from __future__ import annotations

import asyncio
import os
import subprocess
import urllib.request
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol


class LandmarkName(StrEnum):
    NOSE = "NOSE"
    LEFT_EAR = "LEFT_EAR"
    RIGHT_EAR = "RIGHT_EAR"
    LEFT_SHOULDER = "LEFT_SHOULDER"
    RIGHT_SHOULDER = "RIGHT_SHOULDER"
    LEFT_ELBOW = "LEFT_ELBOW"
    RIGHT_ELBOW = "RIGHT_ELBOW"
    LEFT_WRIST = "LEFT_WRIST"
    RIGHT_WRIST = "RIGHT_WRIST"
    LEFT_HIP = "LEFT_HIP"
    RIGHT_HIP = "RIGHT_HIP"
    LEFT_KNEE = "LEFT_KNEE"
    RIGHT_KNEE = "RIGHT_KNEE"


MEDIAPIPE_LANDMARKS: dict[int, LandmarkName] = {
    0: LandmarkName.NOSE,
    7: LandmarkName.LEFT_EAR,
    8: LandmarkName.RIGHT_EAR,
    11: LandmarkName.LEFT_SHOULDER,
    12: LandmarkName.RIGHT_SHOULDER,
    13: LandmarkName.LEFT_ELBOW,
    14: LandmarkName.RIGHT_ELBOW,
    15: LandmarkName.LEFT_WRIST,
    16: LandmarkName.RIGHT_WRIST,
    23: LandmarkName.LEFT_HIP,
    24: LandmarkName.RIGHT_HIP,
    25: LandmarkName.LEFT_KNEE,
    26: LandmarkName.RIGHT_KNEE,
}


@dataclass(frozen=True)
class Landmark2D:
    name: LandmarkName
    x: float
    y: float
    confidence: float

    def __post_init__(self) -> None:
        if not 0 <= self.x <= 1 or not 0 <= self.y <= 1:
            raise ValueError("Landmark coordinates must be normalized to [0, 1]")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Landmark confidence must be in [0, 1]")


@dataclass(frozen=True)
class PoseFrame:
    frame_index: int
    timestamp_ms: int
    landmarks: tuple[Landmark2D, ...]
    person_confidence: float


@dataclass(frozen=True)
class PoseResult:
    model_name: str
    model_version: str
    sample_fps: float
    frames: tuple[PoseFrame, ...]
    total_decoded_frames: int

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "sample_fps": self.sample_fps,
            "total_decoded_frames": self.total_decoded_frames,
            "frames": [
                {
                    "frame_index": frame.frame_index,
                    "timestamp_ms": frame.timestamp_ms,
                    "person_confidence": frame.person_confidence,
                    "landmarks": [
                        {
                            **asdict(landmark),
                            "name": landmark.name.value,
                        }
                        for landmark in frame.landmarks
                    ],
                }
                for frame in self.frames
            ],
        }


class PoseEstimator(Protocol):
    @property
    def name(self) -> str: ...

    async def infer_video(
        self,
        video_path: Path,
        width: int,
        height: int,
    ) -> PoseResult: ...


class PoseNotConfiguredError(RuntimeError):
    pass


class MediaPipePoseEstimator:
    name = "mediapipe-pose-landmarker"

    def __init__(
        self,
        model_path: Path,
        model_url: str,
        auto_download: bool,
        sample_fps: float,
    ) -> None:
        self.model_path = model_path
        self.model_url = model_url
        self.auto_download = auto_download
        self.sample_fps = sample_fps
        self._model_lock = asyncio.Lock()

    async def ensure_model(self) -> None:
        if self.model_path.is_file():
            return
        if not self.auto_download:
            raise PoseNotConfiguredError(
                f"Pose model is missing at {self.model_path}. "
                "Enable KAYAK_POSE_AUTO_DOWNLOAD or place the model there."
            )
        async with self._model_lock:
            if self.model_path.is_file():
                return
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.model_path.with_suffix(".downloading")
            try:
                await asyncio.to_thread(
                    urllib.request.urlretrieve,
                    self.model_url,
                    temporary,
                )
                if temporary.stat().st_size < 1_000_000:
                    raise PoseNotConfiguredError("Downloaded pose model is unexpectedly small")
                temporary.replace(self.model_path)
            except Exception as error:
                temporary.unlink(missing_ok=True)
                raise PoseNotConfiguredError(
                    "Unable to download the MediaPipe pose model. "
                    f"Download it manually to {self.model_path}."
                ) from error

    async def infer_video(
        self,
        video_path: Path,
        width: int,
        height: int,
    ) -> PoseResult:
        await self.ensure_model()
        return await asyncio.to_thread(self._infer_sync, video_path, width, height)

    def _infer_sync(self, video_path: Path, width: int, height: int) -> PoseResult:
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/kayak-matplotlib")
        import mediapipe as mp
        import numpy as np

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-noautorotate",
            "-i",
            str(video_path),
            "-vf",
            f"fps={self.sample_fps}",
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if process.stdout is None:
            raise RuntimeError("FFmpeg frame decoder did not expose stdout")

        frame_size = width * height * 3
        frames: list[PoseFrame] = []
        decoded = 0
        try:
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
                while True:
                    raw = process.stdout.read(frame_size)
                    if not raw:
                        break
                    if len(raw) != frame_size:
                        raise RuntimeError("FFmpeg produced an incomplete video frame")

                    image_array = np.frombuffer(raw, dtype=np.uint8).reshape(
                        (height, width, 3)
                    )
                    timestamp_ms = round(decoded * 1000 / self.sample_fps)
                    image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=image_array,
                    )
                    detection = landmarker.detect_for_video(image, timestamp_ms)
                    decoded += 1
                    if not detection.pose_landmarks:
                        continue

                    detected = detection.pose_landmarks[0]
                    landmarks: list[Landmark2D] = []
                    for index, name in MEDIAPIPE_LANDMARKS.items():
                        item = detected[index]
                        visibility = float(item.visibility or 0)
                        presence = float(item.presence or 0)
                        landmarks.append(
                            Landmark2D(
                                name=name,
                                x=min(1.0, max(0.0, float(item.x))),
                                y=min(1.0, max(0.0, float(item.y))),
                                confidence=min(visibility, presence),
                            )
                        )
                    person_confidence = sum(
                        landmark.confidence for landmark in landmarks
                    ) / len(landmarks)
                    frames.append(
                        PoseFrame(
                            frame_index=decoded - 1,
                            timestamp_ms=timestamp_ms,
                            landmarks=tuple(landmarks),
                            person_confidence=person_confidence,
                        )
                    )
        finally:
            process.stdout.close()
            stderr = process.stderr.read().decode(errors="replace") if process.stderr else ""
            return_code = process.wait()
            if process.stderr:
                process.stderr.close()
            if return_code != 0:
                raise RuntimeError(stderr.strip() or "FFmpeg frame decoding failed")

        return PoseResult(
            model_name=self.name,
            model_version="0.10.35",
            sample_fps=self.sample_fps,
            frames=tuple(frames),
            total_decoded_frames=decoded,
        )


class DisabledPoseEstimator:
    name = "disabled"

    async def infer_video(
        self,
        video_path: Path,
        width: int,
        height: int,
    ) -> PoseResult:
        raise PoseNotConfiguredError(
            f"Pose extraction is not configured for {video_path.name}; "
            "complete the model benchmark first"
        )
