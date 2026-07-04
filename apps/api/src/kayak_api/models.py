from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class ViewType(StrEnum):
    FRONT = "FRONT"
    SIDE = "SIDE"


class AnalysisStatus(StrEnum):
    CREATED = "CREATED"
    UPLOADING = "UPLOADING"
    UPLOADED = "UPLOADED"
    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    EXTRACTING_POSE = "EXTRACTING_POSE"
    COMPUTING_METRICS = "COMPUTING_METRICS"
    GENERATING_ARTIFACTS = "GENERATING_ARTIFACTS"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"


class ValidationOutcome(StrEnum):
    ACCEPTED = "ACCEPTED"
    ACCEPTED_WITH_LIMITATIONS = "ACCEPTED_WITH_LIMITATIONS"
    REJECTED = "REJECTED"


class UploadMode(StrEnum):
    LOCAL = "LOCAL"
    SINGLE = "SINGLE"
    MULTIPART = "MULTIPART"


class ExportStatus(StrEnum):
    QUEUED = "QUEUED"
    RENDERING = "RENDERING"
    MUXING_AUDIO = "MUXING_AUDIO"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class CreateAnalysisRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(min_length=1, max_length=100)
    size_bytes: int = Field(gt=0)
    declared_view: ViewType


class UploadPlan(BaseModel):
    mode: UploadMode
    method: str
    url: str
    required_headers: dict[str, str] = Field(default_factory=dict)
    expires_at: datetime


class CreateAnalysisResponse(BaseModel):
    analysis_id: str
    status: AnalysisStatus
    upload_plan: UploadPlan


class ValidationIssue(BaseModel):
    code: str
    message: str
    guidance: str | None = None


class VideoMetadata(BaseModel):
    duration_seconds: float
    width: int
    height: int
    frame_rate: float
    codec: str | None = None
    container: str | None = None
    has_audio: bool = False


class PoseSummary(BaseModel):
    model_name: str
    model_version: str
    frame_count: int
    frames_with_pose: int
    pose_coverage: float = Field(ge=0, le=1)
    mean_confidence: float = Field(ge=0, le=1)
    sample_fps: float
    landmark_names: list[str]


class MetricValue(BaseModel):
    value: float | None
    unit: str
    confidence: float = Field(ge=0, le=1)


class AnalysisResponse(BaseModel):
    id: str
    filename: str
    content_type: str
    expected_size_bytes: int
    actual_size_bytes: int | None = None
    declared_view: ViewType
    status: AnalysisStatus
    progress_percent: int
    status_message: str
    validation_outcome: ValidationOutcome | None = None
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    video_metadata: VideoMetadata | None = None
    pose_summary: PoseSummary | None = None
    metric_summary: dict[str, MetricValue] | None = None
    capabilities: list[str] = Field(default_factory=list)
    processing_version: str
    error_code: str | None = None
    created_at: datetime
    updated_at: datetime


class JobMessage(BaseModel):
    job_id: str
    job_type: str
    analysis_id: str
    export_id: str | None = None
    attempt: int = 1
    configuration_version: str = "local-v1"
    created_at: datetime = Field(default_factory=utc_now)


class OverlayExportResponse(BaseModel):
    id: str
    analysis_id: str
    status: ExportStatus
    progress_percent: int
    status_message: str
    width: int | None = None
    height: int | None = None
    download_url: str | None = None
    error_code: str | None = None
    created_at: datetime
    updated_at: datetime


class HealthResponse(BaseModel):
    status: str
    version: str
    queue_backend: str
    queue_depth: int
    details: dict[str, Any] = Field(default_factory=dict)
