from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(UTC)


class ViewType(StrEnum):
    FRONT = "FRONT"
    SIDE = "SIDE"
    BACK = "BACK"
    AUTO = "AUTO"


class EffectiveView(StrEnum):
    FRONT = "FRONT"
    SIDE = "SIDE"
    BACK = "BACK"
    UNKNOWN = "UNKNOWN"


class AnalysisStatus(StrEnum):
    CREATED = "CREATED"
    UPLOADING = "UPLOADING"
    UPLOADED = "UPLOADED"
    QUEUED = "QUEUED"
    VALIDATING = "VALIDATING"
    EXTRACTING_POSE = "EXTRACTING_POSE"
    COMPUTING_METRICS = "COMPUTING_METRICS"
    SEGMENTING_OBJECTS = "SEGMENTING_OBJECTS"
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


class MetricStripPosition(StrEnum):
    TOP = "TOP"
    BOTTOM = "BOTTOM"


class PaddleAngleReference(StrEnum):
    BOAT = "BOAT"
    HORIZONTAL = "HORIZONTAL"
    VERTICAL = "VERTICAL"


class SegmentationDetectionMode(StrEnum):
    RECALL_FIRST = "RECALL_FIRST"
    BALANCED = "BALANCED"
    FAST_TRACKING = "FAST_TRACKING"
    CUSTOM = "CUSTOM"


SEGMENTATION_PRESETS: dict[SegmentationDetectionMode, dict[str, float | int]] = {
    SegmentationDetectionMode.RECALL_FIRST: {
        "score_threshold": 0.3,
        "redetect_interval_frames": 1,
        "max_detections_per_frame": 13,
        "dedupe_iou_threshold": 0.6,
    },
    SegmentationDetectionMode.BALANCED: {
        "score_threshold": 0.35,
        "redetect_interval_frames": 10,
        "max_detections_per_frame": 13,
        "dedupe_iou_threshold": 0.6,
    },
    SegmentationDetectionMode.FAST_TRACKING: {
        "score_threshold": 0.5,
        "redetect_interval_frames": 0,
        "max_detections_per_frame": 13,
        "dedupe_iou_threshold": 0.6,
    },
}


class SegmentationRequest(BaseModel):
    enabled: bool = False
    text_prompt: str = Field(default="paddle, boat", max_length=240)
    detection_mode: SegmentationDetectionMode = SegmentationDetectionMode.RECALL_FIRST
    redetect_interval_frames: int = Field(default=1, ge=0)
    max_detections_per_frame: int = Field(default=13, ge=1)
    score_threshold: float = Field(default=0.3, ge=0, le=1)
    dedupe_iou_threshold: float = Field(default=0.6, ge=0, le=1)
    working_max_dimension: int = Field(default=1280, ge=320, le=1920)

    @model_validator(mode="after")
    def apply_detection_preset(self) -> SegmentationRequest:
        prompts = [item.strip() for item in self.text_prompt.split(",") if item.strip()]
        if self.enabled:
            if not prompts:
                raise ValueError("At least one segmentation prompt is required")
            if len(prompts) > 3:
                raise ValueError("Use no more than three segmentation prompts")
            if any(len(prompt) > 80 for prompt in prompts):
                raise ValueError("Each segmentation prompt must be 80 characters or fewer")
        self.text_prompt = ", ".join(prompts) if prompts else "paddle, boat"
        if self.detection_mode == SegmentationDetectionMode.CUSTOM:
            return self
        preset = SEGMENTATION_PRESETS[self.detection_mode]
        self.score_threshold = float(preset["score_threshold"])
        self.redetect_interval_frames = int(preset["redetect_interval_frames"])
        self.max_detections_per_frame = int(preset["max_detections_per_frame"])
        self.dedupe_iou_threshold = float(preset["dedupe_iou_threshold"])
        return self

    @property
    def prompts(self) -> list[str]:
        return [item.strip() for item in self.text_prompt.split(",") if item.strip()]


class SegmentationSummary(BaseModel):
    model_name: str | None = None
    job_id: str
    prompts: list[str]
    frame_count: int
    angle_count: int
    mean_paddle_to_boat_degrees: float | None = None
    mean_paddle_to_horizontal_degrees: float | None = None
    mean_paddle_to_vertical_degrees: float | None = None
    mean_boat_to_horizontal_degrees: float | None = None


class CreateAnalysisRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(min_length=1, max_length=100)
    size_bytes: int = Field(gt=0)
    declared_view: ViewType
    segmentation: SegmentationRequest = Field(default_factory=SegmentationRequest)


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


class CreateOverlayExportRequest(BaseModel):
    metric_strip_position: MetricStripPosition = MetricStripPosition.BOTTOM
    paddle_angle_label_position: MetricStripPosition | None = None
    portrait_center_gap_ratio: float = Field(default=0.24, ge=0.18, le=0.36)
    include_final_statistics: bool = True
    include_head_landmarks: bool = True
    export_paddle_angles: bool = False
    paddle_angle_reference: PaddleAngleReference = PaddleAngleReference.BOAT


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
    inferred_view: EffectiveView | None = None
    effective_view: EffectiveView | None = None
    view_confidence: float | None = Field(default=None, ge=0, le=1)
    status: AnalysisStatus
    progress_percent: int
    status_message: str
    validation_outcome: ValidationOutcome | None = None
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    video_metadata: VideoMetadata | None = None
    pose_summary: PoseSummary | None = None
    metric_summary: dict[str, MetricValue] | None = None
    segmentation_enabled: bool = False
    segmentation_summary: SegmentationSummary | None = None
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
    metric_strip_position: MetricStripPosition = MetricStripPosition.BOTTOM
    paddle_angle_label_position: MetricStripPosition | None = None
    portrait_center_gap_ratio: float = Field(default=0.24, ge=0.18, le=0.36)
    include_final_statistics: bool = True
    include_head_landmarks: bool = True
    export_paddle_angles: bool = False
    paddle_angle_reference: PaddleAngleReference = PaddleAngleReference.BOAT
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
