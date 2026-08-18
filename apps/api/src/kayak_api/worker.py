from __future__ import annotations

import asyncio
import json

from kayak_api.config import Settings
from kayak_api.exporter import OverlayExportError, render_overlay_video
from kayak_api.metrics import compute_back_metrics, compute_front_metrics, compute_side_metrics
from kayak_api.models import (
    AnalysisStatus,
    EffectiveView,
    ExportStatus,
    JobMessage,
    PoseSummary,
    ValidationIssue,
    ValidationOutcome,
    ViewType,
)
from kayak_api.pose import PoseEstimator, PoseNotConfiguredError
from kayak_api.repository import SQLiteAnalysisRepository
from kayak_api.sam3 import Sam3Client, Sam3Error
from kayak_api.storage import LocalBlobStore
from kayak_api.video import VideoProbeError, probe_video, validate_metadata
from kayak_api.view_inference import ViewInference, infer_view_from_pose


def _effective_view(declared_view: ViewType, inferred_view: EffectiveView) -> EffectiveView:
    if declared_view == ViewType.AUTO:
        return inferred_view
    return EffectiveView(declared_view.value)


def _view_validation_issues(
    declared_view: ViewType,
    view_inference: ViewInference,
) -> list[ValidationIssue]:
    if declared_view == ViewType.AUTO:
        return []
    if view_inference.inferred_view == EffectiveView.UNKNOWN:
        return []
    if view_inference.confidence < 0.72:
        return []
    if view_inference.inferred_view.value == declared_view.value:
        return []
    return [
        ValidationIssue(
            code="DECLARED_VIEW_MISMATCH",
            message=(
                f"The selected {declared_view.value.lower()} view does not match "
                f"the detected {view_inference.inferred_view.value.lower()} view."
            ),
            guidance=(
                "Measurements use the selected view, but review the camera setting "
                "before comparing results."
            ),
        )
    ]


class AnalysisWorker:
    def __init__(
        self,
        repository: SQLiteAnalysisRepository,
        storage: LocalBlobStore,
        settings: Settings,
        pose_estimator: PoseEstimator,
    ) -> None:
        self.repository = repository
        self.storage = storage
        self.settings = settings
        self.pose_estimator = pose_estimator

    async def handle(self, job: JobMessage) -> None:
        if job.job_type == "RENDER_OVERLAY":
            await self._handle_export(job)
            return
        if job.job_type != "ANALYZE_VIDEO":
            return

        analysis = await self.repository.get(job.analysis_id)
        if analysis.status not in {AnalysisStatus.QUEUED, AnalysisStatus.UPLOADED}:
            return

        await self.repository.update_status(
            job.analysis_id,
            AnalysisStatus.VALIDATING,
            15,
            "Inspecting video metadata",
            error_code=None,
        )

        try:
            object_key = await self.repository.get_object_key(job.analysis_id)
            path = self.storage.local_path(object_key)
            metadata = await probe_video(path)
            result = validate_metadata(metadata, self.settings)

            serialized_issues = json.dumps(
                [issue.model_dump(mode="json") for issue in result.issues]
            )
            serialized_metadata = json.dumps(metadata.model_dump(mode="json"))

            if result.outcome == ValidationOutcome.REJECTED:
                await self.repository.update_status(
                    job.analysis_id,
                    AnalysisStatus.REJECTED,
                    100,
                    "Video does not meet the current input requirements",
                    validation_outcome=result.outcome,
                    validation_issues_json=serialized_issues,
                    video_metadata_json=serialized_metadata,
                    capabilities_json="[]",
                )
                return

            await self.repository.update_status(
                job.analysis_id,
                AnalysisStatus.EXTRACTING_POSE,
                35,
                "Detecting body landmarks frame by frame",
                validation_outcome=result.outcome,
                validation_issues_json=serialized_issues,
                video_metadata_json=serialized_metadata,
            )
            pose_result = await self.pose_estimator.infer_video(
                path,
                metadata.width,
                metadata.height,
            )
            pose_payload = pose_result.to_dict()
            pose_key = f"local/{job.analysis_id[3:5]}/{job.analysis_id}/results/pose.json"
            await self.storage.put_json(pose_key, pose_payload)

            frames_with_pose = len(pose_result.frames)
            total_frames = pose_result.total_decoded_frames
            coverage = frames_with_pose / total_frames if total_frames else 0.0
            mean_confidence = (
                sum(frame.person_confidence for frame in pose_result.frames)
                / frames_with_pose
                if frames_with_pose
                else 0.0
            )
            pose_summary = PoseSummary(
                model_name=pose_result.model_name,
                model_version=pose_result.model_version,
                frame_count=total_frames,
                frames_with_pose=frames_with_pose,
                pose_coverage=coverage,
                mean_confidence=mean_confidence,
                sample_fps=pose_result.sample_fps,
                landmark_names=[
                    landmark.name.value
                    for landmark in (
                        pose_result.frames[0].landmarks if pose_result.frames else ()
                    )
                ],
            )
            pose_issues = list(result.issues)
            if coverage < 0.3:
                pose_issues.append(
                    ValidationIssue(
                        code="POSE_COVERAGE_TOO_LOW",
                        message=(
                            f"Body landmarks were detected in only {coverage:.0%} "
                            "of analyzed frames."
                        ),
                        guidance=(
                            "Keep the athlete larger in frame and reduce glare, blur, "
                            "and occlusion."
                        ),
                    )
                )
                await self.repository.update_status(
                    job.analysis_id,
                    AnalysisStatus.REJECTED,
                    100,
                    "Body landmarks could not be tracked reliably",
                    validation_outcome=ValidationOutcome.REJECTED,
                    validation_issues_json=json.dumps(
                        [issue.model_dump(mode="json") for issue in pose_issues]
                    ),
                    video_metadata_json=serialized_metadata,
                    pose_summary_json=json.dumps(pose_summary.model_dump(mode="json")),
                    pose_object_key=pose_key,
                    capabilities_json=json.dumps(["VIDEO_METADATA", "POSE_DIAGNOSTICS"]),
                )
                return

            metric_summary_json: str | None = None
            metric_object_key: str | None = None
            segmentation_summary_json: str | None = None
            segmentation_object_key: str | None = None
            capabilities = ["VIDEO_METADATA", "POSE_LANDMARKS", "SKELETON_OVERLAY"]
            view_inference = infer_view_from_pose(pose_result)
            effective_view = _effective_view(analysis.declared_view, view_inference.inferred_view)
            view_issues = _view_validation_issues(analysis.declared_view, view_inference)
            pose_issues.extend(view_issues)
            if effective_view == EffectiveView.UNKNOWN:
                pose_issues.append(
                    ValidationIssue(
                        code="VIEW_INFERENCE_UNCERTAIN",
                        message="The camera view could not be inferred confidently.",
                        guidance=(
                            "Choose Front, Side, or Back manually, or upload a clearer "
                            "single-view clip."
                        ),
                    )
                )
                await self.repository.update_status(
                    job.analysis_id,
                    AnalysisStatus.REJECTED,
                    100,
                    "Camera view could not be inferred automatically",
                    validation_outcome=ValidationOutcome.REJECTED,
                    validation_issues_json=json.dumps(
                        [issue.model_dump(mode="json") for issue in pose_issues]
                    ),
                    video_metadata_json=serialized_metadata,
                    pose_summary_json=json.dumps(pose_summary.model_dump(mode="json")),
                    pose_object_key=pose_key,
                    inferred_view=view_inference.inferred_view.value,
                    effective_view=EffectiveView.UNKNOWN.value,
                    view_confidence=view_inference.confidence,
                    capabilities_json=json.dumps(
                        ["VIDEO_METADATA", "POSE_LANDMARKS", "POSE_DIAGNOSTICS"]
                    ),
                )
                return

            await self.repository.update_status(
                job.analysis_id,
                AnalysisStatus.COMPUTING_METRICS,
                80,
                f"Calculating {effective_view.value.lower()}-view measurements",
                inferred_view=view_inference.inferred_view.value,
                effective_view=effective_view.value,
                view_confidence=view_inference.confidence,
            )
            if effective_view == EffectiveView.FRONT:
                metric_payload = compute_front_metrics(pose_result)
                metric_filename = "front-metrics.json"
                capabilities.append("FRONT_METRICS")
            elif effective_view == EffectiveView.BACK:
                metric_payload = compute_back_metrics(pose_result)
                metric_filename = "back-metrics.json"
                capabilities.append("BACK_METRICS")
            else:
                metric_payload = compute_side_metrics(pose_result)
                metric_filename = "side-metrics.json"
                capabilities.append("SIDE_METRICS")
            metric_object_key = (
                f"local/{job.analysis_id[3:5]}/{job.analysis_id}/results/"
                f"{metric_filename}"
            )
            await self.storage.put_json(metric_object_key, metric_payload)
            metric_summary_json = json.dumps(metric_payload["summary"])

            outcome = result.outcome
            if view_issues:
                outcome = ValidationOutcome.ACCEPTED_WITH_LIMITATIONS
            if coverage < 0.7:
                outcome = ValidationOutcome.ACCEPTED_WITH_LIMITATIONS
                pose_issues.append(
                    ValidationIssue(
                        code="POSE_TRACKING_INTERMITTENT",
                        message=(
                            f"Body landmarks were available in {coverage:.0%} "
                            "of analyzed frames."
                        ),
                        guidance="Measurements will show gaps where tracking was uncertain.",
                    )
                )

            if analysis.segmentation_enabled:
                segmentation_request = await self.repository.get_segmentation_request(
                    job.analysis_id
                )
                if self.settings.sam3_base_url:
                    await self.repository.update_status(
                        job.analysis_id,
                        AnalysisStatus.SEGMENTING_OBJECTS,
                        90,
                        "Segmenting paddle and boat centerlines with SAM3",
                    )
                    try:
                        client = Sam3Client(
                            self.settings.sam3_base_url,
                            poll_interval_seconds=self.settings.sam3_poll_interval_seconds,
                            timeout_seconds=self.settings.sam3_timeout_seconds,
                            job_timeout_seconds=self.settings.sam3_job_timeout_seconds,
                        )
                        segmentation_payload = await client.segment_video(
                            path,
                            filename=analysis.filename,
                            mime_type=analysis.content_type,
                            request=segmentation_request,
                            idempotency_key=f"{job.analysis_id}-segmentation",
                        )
                        segmentation_object_key = (
                            f"local/{job.analysis_id[3:5]}/{job.analysis_id}/results/"
                            "segmentation.json"
                        )
                        await self.storage.put_json(
                            segmentation_object_key,
                            segmentation_payload,
                        )
                        segmentation_summary_json = json.dumps(
                            segmentation_payload["summary"]
                        )
                        capabilities.extend(["OBJECT_SEGMENTATION", "PADDLE_BOAT_ANGLES"])
                    except Sam3Error as error:
                        outcome = ValidationOutcome.ACCEPTED_WITH_LIMITATIONS
                        pose_issues.append(
                            ValidationIssue(
                                code="SEGMENTATION_FAILED",
                                message="SAM3 segmentation could not complete for this video.",
                                guidance=str(error),
                            )
                        )
                else:
                    outcome = ValidationOutcome.ACCEPTED_WITH_LIMITATIONS
                    pose_issues.append(
                        ValidationIssue(
                            code="SEGMENTATION_UNCONFIGURED",
                            message="Object segmentation was requested but SAM3 is not configured.",
                            guidance="Set KAYAK_SAM3_BASE_URL to the SAM3 service base URL.",
                        )
                    )

            await self.repository.update_status(
                job.analysis_id,
                AnalysisStatus.COMPLETED,
                100,
                (
                    "Body-landmark and object-angle extraction complete"
                    if segmentation_summary_json
                    else "Body-landmark extraction complete"
                ),
                validation_outcome=outcome,
                validation_issues_json=json.dumps(
                    [issue.model_dump(mode="json") for issue in pose_issues]
                ),
                video_metadata_json=serialized_metadata,
                pose_summary_json=json.dumps(pose_summary.model_dump(mode="json")),
                pose_object_key=pose_key,
                metric_summary_json=metric_summary_json,
                metric_object_key=metric_object_key,
                inferred_view=view_inference.inferred_view.value,
                effective_view=effective_view.value,
                view_confidence=view_inference.confidence,
                segmentation_summary_json=segmentation_summary_json,
                segmentation_object_key=segmentation_object_key,
                capabilities_json=json.dumps(capabilities),
            )
        except PoseNotConfiguredError as error:
            await self.repository.update_status(
                job.analysis_id,
                AnalysisStatus.FAILED,
                100,
                str(error),
                error_code="POSE_MODEL_UNAVAILABLE",
            )
        except VideoProbeError:
            await self.repository.update_status(
                job.analysis_id,
                AnalysisStatus.REJECTED,
                100,
                "The uploaded file is not a readable video",
                validation_outcome=ValidationOutcome.REJECTED,
                validation_issues_json=json.dumps(
                    [
                        {
                            "code": "VIDEO_UNREADABLE",
                            "message": "FFmpeg could not read the uploaded video.",
                            "guidance": "Upload an original MP4 or MOV video.",
                        }
                    ]
                ),
                capabilities_json="[]",
            )
        except Exception:
            await self.repository.update_status(
                job.analysis_id,
                AnalysisStatus.FAILED,
                100,
                "Analysis failed unexpectedly",
                error_code="ANALYSIS_INTERNAL_ERROR",
            )
            raise

    async def _handle_export(self, job: JobMessage) -> None:
        if not job.export_id:
            return
        export_id = job.export_id
        try:
            analysis = await self.repository.get(job.analysis_id)
            if not analysis.video_metadata:
                raise OverlayExportError("Video metadata is unavailable")
            pose_key = await self.repository.get_pose_object_key(job.analysis_id)
            if not pose_key:
                raise OverlayExportError("Pose landmarks are unavailable")
            metric_key = await self.repository.get_metric_object_key(job.analysis_id)
            segmentation_key = (
                await self.repository.get_segmentation_object_key(job.analysis_id)
                if job.export_paddle_angles
                else None
            )
            source_key = await self.repository.get_object_key(job.analysis_id)
            output_key = await self.repository.get_export_object_key(export_id)

            pose_payload = await self.storage.read_json(pose_key)
            metric_payload = await self.storage.read_json(metric_key) if metric_key else None
            segmentation_payload = (
                await self.storage.read_json(segmentation_key) if segmentation_key else None
            )
            if not isinstance(pose_payload, dict):
                raise OverlayExportError("Pose artifact is invalid")
            if metric_payload is not None and not isinstance(metric_payload, dict):
                raise OverlayExportError("Metric artifact is invalid")
            if job.export_paddle_angles and not isinstance(segmentation_payload, dict):
                raise OverlayExportError("Segmentation angle artifact is invalid")

            await self.repository.update_export(
                export_id,
                ExportStatus.RENDERING,
                10,
                "Rendering skeleton and measurements at source resolution",
                width=analysis.video_metadata.width,
                height=analysis.video_metadata.height,
            )
            source_path = self.storage.local_path(source_key)
            output_path = self.storage.path_for_output(output_key)
            await asyncio.to_thread(
                render_overlay_video,
                source_path,
                output_path,
                analysis.video_metadata.width,
                analysis.video_metadata.height,
                analysis.video_metadata.frame_rate,
                pose_payload,
                metric_payload,
                job.metric_strip_position.value,
                portrait_center_gap_ratio=job.portrait_center_gap_ratio,
                include_final_statistics=job.include_final_statistics,
                include_head_landmarks=job.include_head_landmarks,
                segmentation_payload=segmentation_payload,
                paddle_angle_reference=job.paddle_angle_reference.value,
                paddle_angle_label_position=(
                    job.paddle_angle_label_position.value
                    if job.paddle_angle_label_position
                    else None
                ),
            )
            await self.repository.update_export(
                export_id,
                ExportStatus.COMPLETED,
                100,
                "Overlay video ready",
                width=analysis.video_metadata.width,
                height=analysis.video_metadata.height,
            )
        except Exception:
            await self.repository.update_export(
                export_id,
                ExportStatus.FAILED,
                100,
                "Overlay export failed",
                error_code="OVERLAY_EXPORT_FAILED",
            )
            raise
