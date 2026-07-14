from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KAYAK_",
        env_file=(".env", "../../.env"),
        extra="ignore",
    )

    env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    database_path: Path = Path(".local-data/kayak.db")
    storage_root: Path = Path(".local-data/objects")
    queue_backend: str = "memory"
    upload_secret: str = "local-development-secret"
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
            "http://localhost:5175",
            "http://127.0.0.1:5175",
            "http://localhost:5176",
            "http://127.0.0.1:5176",
            "http://localhost:5177",
            "http://127.0.0.1:5177",
            "http://localhost:5178",
            "http://127.0.0.1:5178",
            "http://localhost:5179",
            "http://127.0.0.1:5179",
        ]
    )
    pose_model_path: Path = Path(".local-data/models/pose_landmarker_full.task")
    pose_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    )
    pose_auto_download: bool = True
    pose_sample_fps: float = 30.0
    sam3_base_url: str | None = None
    sam3_poll_interval_seconds: float = 1.0
    sam3_timeout_seconds: float = 30.0
    sam3_job_timeout_seconds: float = 1800.0

    max_upload_bytes: int = 500 * 1024 * 1024
    max_video_seconds: float = 60.0
    min_video_seconds: float = 5.0
    min_frame_rate: float = 30.0
    min_short_side_pixels: int = 720

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def parse_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("queue_backend")
    @classmethod
    def validate_queue_backend(cls, value: str) -> str:
        normalized = value.lower()
        if normalized not in {"memory", "redis"}:
            raise ValueError("queue_backend must be 'memory' or 'redis'")
        return normalized


@lru_cache
def get_settings() -> Settings:
    return Settings()
