from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from kayak_api import __version__
from kayak_api.config import Settings, get_settings
from kayak_api.models import (
    AnalysisResponse,
    AnalysisStatus,
    CreateAnalysisRequest,
    CreateAnalysisResponse,
    CreateOverlayExportRequest,
    ExportStatus,
    HealthResponse,
    JobMessage,
    MetricStripPosition,
    OverlayExportResponse,
    PaddleAngleReference,
    UploadMode,
    UploadPlan,
)
from kayak_api.pose import MediaPipePoseEstimator
from kayak_api.queue import JobQueue, MemoryJobQueue, RedisJobQueue
from kayak_api.repository import (
    AnalysisDeleteConflictError,
    AnalysisNotFoundError,
    SQLiteAnalysisRepository,
)
from kayak_api.storage import LocalBlobStore, StorageError
from kayak_api.worker import AnalysisWorker


class AppServices:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.repository = SQLiteAnalysisRepository(settings.database_path)
        self.storage = LocalBlobStore(settings.storage_root, settings.upload_secret)
        self.queue: JobQueue = (
            MemoryJobQueue() if settings.queue_backend == "memory" else RedisJobQueue()
        )
        self.pose_estimator = MediaPipePoseEstimator(
            model_path=settings.pose_model_path,
            model_url=settings.pose_model_url,
            auto_download=settings.pose_auto_download,
            sample_fps=settings.pose_sample_fps,
        )
        self.worker = AnalysisWorker(
            self.repository,
            self.storage,
            settings,
            self.pose_estimator,
        )

    async def start(self) -> None:
        await self.repository.initialize()
        await self.storage.initialize()
        await self.repository.recover_interrupted()
        await self.queue.start_consumer(self.worker.handle)

    async def stop(self) -> None:
        await self.queue.stop_consumer()


settings = get_settings()
services = AppServices(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await services.start()
    yield
    await services.stop()


app = FastAPI(
    title="Sprint Kayak Analyzer API",
    version=__version__,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_origin_regex=(
        r"^http://(localhost|127\.0\.0\.1):517[3-9]$"
        if settings.env == "development"
        else None
    ),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def get_services() -> AppServices:
    return services


Services = Annotated[AppServices, Depends(get_services)]


@app.get("/api/v1/health", response_model=HealthResponse)
async def health(service: Services) -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        queue_backend=service.settings.queue_backend,
        queue_depth=await service.queue.approximate_depth(),
        details={"pipeline": "validation-spike-v1"},
    )


@app.post(
    "/api/v1/analyses",
    response_model=CreateAnalysisResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_analysis(
    payload: CreateAnalysisRequest,
    request: Request,
    service: Services,
) -> CreateAnalysisResponse:
    if payload.size_bytes > service.settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Upload exceeds the configured 500 MB limit",
        )
    if Path(payload.filename).suffix.lower() not in {".mp4", ".mov"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only MP4 and MOV files are supported",
        )

    analysis_id = f"an_{uuid.uuid4().hex}"
    extension = Path(payload.filename).suffix.lower()
    shard = analysis_id[3:5]
    object_key = f"local/{shard}/{analysis_id}/original/video{extension}"
    analysis = await service.repository.create(analysis_id, payload, object_key)
    expires_at_epoch = int(time.time()) + 15 * 60
    token = service.storage.create_upload_token(analysis_id, expires_at_epoch)
    upload_url = str(
        request.url_for("upload_analysis_video", analysis_id=analysis_id)
    ) + f"?token={token}"

    return CreateAnalysisResponse(
        analysis_id=analysis_id,
        status=analysis.status,
        upload_plan=UploadPlan(
            mode=UploadMode.LOCAL,
            method="PUT",
            url=upload_url,
            required_headers={"Content-Type": payload.content_type},
            expires_at=datetime.fromtimestamp(expires_at_epoch, tz=UTC),
        ),
    )


@app.get("/api/v1/analyses", response_model=list[AnalysisResponse])
async def list_analyses(
    service: Services,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[AnalysisResponse]:
    return await service.repository.list_analyses(limit=limit, offset=offset)


@app.put(
    "/api/v1/analyses/{analysis_id}/upload",
    name="upload_analysis_video",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def upload_analysis_video(
    analysis_id: str,
    request: Request,
    service: Services,
    token: Annotated[str, Query(min_length=10)],
) -> None:
    try:
        service.storage.verify_upload_token(analysis_id, token)
        analysis = await service.repository.get(analysis_id)
        if analysis.status != AnalysisStatus.UPLOADING:
            raise HTTPException(status_code=409, detail="Analysis is not awaiting an upload")
        object_key = await service.repository.get_object_key(analysis_id)
        metadata = await service.storage.write_request(
            object_key,
            request,
            service.settings.max_upload_bytes,
        )
        if metadata.size_bytes != analysis.expected_size_bytes:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Uploaded size {metadata.size_bytes} does not match "
                    f"expected size {analysis.expected_size_bytes}"
                ),
            )
        await service.repository.mark_uploaded(analysis_id, metadata.size_bytes)
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error
    except StorageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post(
    "/api/v1/analyses/{analysis_id}/complete-upload",
    response_model=AnalysisResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def complete_upload(analysis_id: str, service: Services) -> AnalysisResponse:
    try:
        analysis = await service.repository.get(analysis_id)
        if analysis.status == AnalysisStatus.QUEUED:
            return analysis
        if analysis.status != AnalysisStatus.UPLOADED:
            raise HTTPException(status_code=409, detail="Upload is not complete")
        object_key = await service.repository.get_object_key(analysis_id)
        metadata = await service.storage.head(object_key)
        if metadata.size_bytes != analysis.expected_size_bytes:
            raise HTTPException(status_code=400, detail="Stored object size mismatch")

        queued = await service.repository.update_status(
            analysis_id,
            AnalysisStatus.QUEUED,
            10,
            "Waiting for local analysis worker",
        )
        await service.queue.enqueue(
            JobMessage(
                job_id=f"job_{uuid.uuid4().hex}",
                job_type="ANALYZE_VIDEO",
                analysis_id=analysis_id,
            )
        )
        return queued
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error
    except StorageError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get("/api/v1/analyses/{analysis_id}", response_model=AnalysisResponse)
async def get_analysis(analysis_id: str, service: Services) -> AnalysisResponse:
    try:
        return await service.repository.get(analysis_id)
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error


@app.delete("/api/v1/analyses/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_analysis(analysis_id: str, service: Services) -> Response:
    try:
        object_key = await service.repository.delete_analysis(analysis_id)
        prefix = "/".join(object_key.split("/")[:3])
        await service.storage.delete_prefix(prefix)
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except AnalysisDeleteConflictError as error:
        raise HTTPException(
            status_code=409,
            detail="Active analyses cannot be deleted until processing finishes",
        ) from error
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error
    except StorageError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get(
    "/api/v1/analyses/{analysis_id}/source",
    response_class=FileResponse,
)
async def download_source_video(
    analysis_id: str,
    service: Services,
) -> FileResponse:
    try:
        analysis = await service.repository.get(analysis_id)
        object_key = await service.repository.get_object_key(analysis_id)
        path = service.storage.local_path(object_key)
        return FileResponse(
            path,
            media_type=analysis.content_type,
            filename=analysis.filename,
        )
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error
    except StorageError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/api/v1/analyses/{analysis_id}/pose", response_model=None)
async def get_pose_result(
    analysis_id: str,
    service: Services,
    from_ms: Annotated[int, Query(ge=0)] = 0,
    to_ms: Annotated[int | None, Query(ge=0)] = None,
) -> JSONResponse:
    try:
        analysis = await service.repository.get(analysis_id)
        if "POSE_LANDMARKS" not in analysis.capabilities:
            raise HTTPException(status_code=409, detail="Pose landmarks are not available")
        pose_key = await service.repository.get_pose_object_key(analysis_id)
        if not pose_key:
            raise HTTPException(status_code=404, detail="Pose artifact not found")
        payload = await service.storage.read_json(pose_key)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=500, detail="Pose artifact is invalid")
        frames = payload.get("frames", [])
        if not isinstance(frames, list):
            raise HTTPException(status_code=500, detail="Pose frame data is invalid")
        upper = to_ms if to_ms is not None else 2**63 - 1
        payload["frames"] = [
            frame
            for frame in frames
            if isinstance(frame, dict)
            and from_ms <= int(frame.get("timestamp_ms", -1)) <= upper
        ]
        return JSONResponse(payload)
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error
    except StorageError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/api/v1/analyses/{analysis_id}/metrics", response_model=None)
async def get_metric_result(
    analysis_id: str,
    service: Services,
    from_ms: Annotated[int, Query(ge=0)] = 0,
    to_ms: Annotated[int | None, Query(ge=0)] = None,
) -> JSONResponse:
    try:
        analysis = await service.repository.get(analysis_id)
        if not {
            "FRONT_METRICS",
            "SIDE_METRICS",
            "BACK_METRICS",
        }.intersection(analysis.capabilities):
            raise HTTPException(
                status_code=409,
                detail="View-specific measurements are not available",
            )
        metric_key = await service.repository.get_metric_object_key(analysis_id)
        if not metric_key:
            raise HTTPException(status_code=404, detail="Metric artifact not found")
        payload = await service.storage.read_json(metric_key)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=500, detail="Metric artifact is invalid")
        frames = payload.get("frames", [])
        if not isinstance(frames, list):
            raise HTTPException(status_code=500, detail="Metric frame data is invalid")
        upper = to_ms if to_ms is not None else 2**63 - 1
        payload["frames"] = [
            frame
            for frame in frames
            if isinstance(frame, dict)
            and from_ms <= int(frame.get("timestamp_ms", -1)) <= upper
        ]
        return JSONResponse(payload)
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error
    except StorageError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/api/v1/analyses/{analysis_id}/segmentation", response_model=None)
async def get_segmentation_result(
    analysis_id: str,
    service: Services,
    from_ms: Annotated[int, Query(ge=0)] = 0,
    to_ms: Annotated[int | None, Query(ge=0)] = None,
) -> JSONResponse:
    try:
        analysis = await service.repository.get(analysis_id)
        if "PADDLE_BOAT_ANGLES" not in analysis.capabilities:
            raise HTTPException(status_code=409, detail="Segmentation angles are not available")
        segmentation_key = await service.repository.get_segmentation_object_key(analysis_id)
        if not segmentation_key:
            raise HTTPException(status_code=404, detail="Segmentation artifact not found")
        payload = await service.storage.read_json(segmentation_key)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=500, detail="Segmentation artifact is invalid")
        frames = payload.get("frames", [])
        if not isinstance(frames, list):
            raise HTTPException(status_code=500, detail="Segmentation frame data is invalid")
        upper = to_ms if to_ms is not None else 2**63 - 1
        payload["frames"] = [
            frame
            for frame in frames
            if isinstance(frame, dict)
            and from_ms <= int(frame.get("timestamp_ms", -1)) <= upper
        ]
        return JSONResponse(payload)
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error
    except StorageError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post(
    "/api/v1/analyses/{analysis_id}/overlay-exports",
    response_model=OverlayExportResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_overlay_export(
    analysis_id: str,
    service: Services,
    payload: CreateOverlayExportRequest | None = None,
) -> OverlayExportResponse:
    try:
        metric_strip_position = (
            payload.metric_strip_position if payload else MetricStripPosition.BOTTOM
        )
        paddle_angle_label_position = (
            payload.paddle_angle_label_position if payload else None
        )
        export_paddle_angles = payload.export_paddle_angles if payload else False
        paddle_angle_reference = (
            payload.paddle_angle_reference if payload else PaddleAngleReference.BOAT
        )
        portrait_center_gap_ratio = (
            payload.portrait_center_gap_ratio if payload else 0.24
        )
        include_final_statistics = payload.include_final_statistics if payload else True
        include_head_landmarks = payload.include_head_landmarks if payload else True
        analysis = await service.repository.get(analysis_id)
        if analysis.status != AnalysisStatus.COMPLETED:
            raise HTTPException(status_code=409, detail="Analysis is not complete")
        if "POSE_LANDMARKS" not in analysis.capabilities:
            raise HTTPException(status_code=409, detail="Pose landmarks are unavailable")
        if export_paddle_angles and "PADDLE_BOAT_ANGLES" not in analysis.capabilities:
            raise HTTPException(status_code=409, detail="Paddle angles are unavailable")
        if export_paddle_angles:
            paddle_angle_label_position = (
                MetricStripPosition.TOP
                if metric_strip_position == MetricStripPosition.BOTTOM
                else MetricStripPosition.BOTTOM
            )
            if (
                paddle_angle_reference == PaddleAngleReference.BOAT
                and (
                    not analysis.segmentation_summary
                    or len(analysis.segmentation_summary.prompts) <= 1
                )
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Boat reference requires multiple segmentation prompts",
                )
        export_id = f"exp_{uuid.uuid4().hex}"
        output_key = (
            f"local/{analysis_id[3:5]}/{analysis_id}/exports/"
            f"overlay-{export_id}.mp4"
        )
        created = await service.repository.create_export(
            export_id,
            analysis_id,
            output_key,
        )
        await service.queue.enqueue(
            JobMessage(
                job_id=f"job_{uuid.uuid4().hex}",
                job_type="RENDER_OVERLAY",
                analysis_id=analysis_id,
                export_id=export_id,
                metric_strip_position=metric_strip_position,
                paddle_angle_label_position=paddle_angle_label_position,
                portrait_center_gap_ratio=portrait_center_gap_ratio,
                include_final_statistics=include_final_statistics,
                include_head_landmarks=include_head_landmarks,
                export_paddle_angles=export_paddle_angles,
                paddle_angle_reference=paddle_angle_reference,
            )
        )
        return created
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error


@app.get(
    "/api/v1/analyses/{analysis_id}/overlay-exports/{export_id}",
    response_model=OverlayExportResponse,
)
async def get_overlay_export(
    analysis_id: str,
    export_id: str,
    request: Request,
    service: Services,
) -> OverlayExportResponse:
    try:
        export = await service.repository.get_export(export_id)
        if export.analysis_id != analysis_id:
            raise HTTPException(status_code=404, detail="Export not found")
        if export.status == ExportStatus.COMPLETED:
            download_url = str(
                request.url_for(
                    "download_overlay_export",
                    analysis_id=analysis_id,
                    export_id=export_id,
                )
            )
            return export.model_copy(update={"download_url": download_url})
        return export
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Export not found") from error


@app.get(
    "/api/v1/analyses/{analysis_id}/overlay-exports",
    response_model=list[OverlayExportResponse],
)
async def list_overlay_exports(
    analysis_id: str,
    request: Request,
    service: Services,
) -> list[OverlayExportResponse]:
    try:
        exports = await service.repository.list_exports(analysis_id)
        return [
            _export_with_download_url(export, analysis_id, request)
            for export in exports
        ]
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Analysis not found") from error


@app.get(
    "/api/v1/analyses/{analysis_id}/overlay-exports/{export_id}/download",
    name="download_overlay_export",
    response_class=FileResponse,
)
async def download_overlay_export(
    analysis_id: str,
    export_id: str,
    service: Services,
) -> FileResponse:
    try:
        analysis = await service.repository.get(analysis_id)
        export = await service.repository.get_export(export_id)
        if export.analysis_id != analysis_id or export.status != ExportStatus.COMPLETED:
            raise HTTPException(status_code=404, detail="Completed export not found")
        object_key = await service.repository.get_export_object_key(export_id)
        path = service.storage.local_path(object_key)
        filename = f"{Path(analysis.filename).stem}-overlay.mp4"
        return FileResponse(
            path,
            media_type="video/mp4",
            filename=filename,
        )
    except AnalysisNotFoundError as error:
        raise HTTPException(status_code=404, detail="Export not found") from error
    except StorageError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


def _export_with_download_url(
    export: OverlayExportResponse,
    analysis_id: str,
    request: Request,
) -> OverlayExportResponse:
    if export.status != ExportStatus.COMPLETED:
        return export
    download_url = str(
        request.url_for(
            "download_overlay_export",
            analysis_id=analysis_id,
            export_id=export.id,
        )
    )
    return export.model_copy(update={"download_url": download_url})
