from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from kayak_api.models import (
    AnalysisResponse,
    AnalysisStatus,
    CreateAnalysisRequest,
    ExportStatus,
    MetricValue,
    OverlayExportResponse,
    PoseSummary,
    SegmentationRequest,
    SegmentationSummary,
    ValidationIssue,
    ValidationOutcome,
    VideoMetadata,
    utc_now,
)

T = TypeVar("T")


class AnalysisNotFoundError(KeyError):
    pass


class AnalysisDeleteConflictError(RuntimeError):
    pass


class SQLiteAnalysisRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        await self._run(self._initialize_sync)

    def _initialize_sync(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    expected_size_bytes INTEGER NOT NULL,
                    actual_size_bytes INTEGER,
                    declared_view TEXT NOT NULL,
                    inferred_view TEXT,
                    effective_view TEXT,
                    view_confidence REAL,
                    status TEXT NOT NULL,
                    progress_percent INTEGER NOT NULL,
                    status_message TEXT NOT NULL,
                    validation_outcome TEXT,
                    validation_issues_json TEXT NOT NULL DEFAULT '[]',
                    video_metadata_json TEXT,
                    pose_summary_json TEXT,
                    pose_object_key TEXT,
                    metric_summary_json TEXT,
                    metric_object_key TEXT,
                    segmentation_request_json TEXT NOT NULL DEFAULT '{"enabled": false}',
                    segmentation_summary_json TEXT,
                    segmentation_object_key TEXT,
                    capabilities_json TEXT NOT NULL DEFAULT '[]',
                    object_key TEXT NOT NULL,
                    processing_version TEXT NOT NULL,
                    error_code TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    analysis_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_percent INTEGER NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES analyses(id)
                );

                CREATE TABLE IF NOT EXISTS overlay_exports (
                    id TEXT PRIMARY KEY,
                    analysis_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_percent INTEGER NOT NULL,
                    status_message TEXT NOT NULL,
                    object_key TEXT NOT NULL,
                    width INTEGER,
                    height INTEGER,
                    error_code TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (analysis_id) REFERENCES analyses(id)
                );
                """
            )
            self._ensure_column(connection, "analyses", "pose_summary_json", "TEXT")
            self._ensure_column(connection, "analyses", "pose_object_key", "TEXT")
            self._ensure_column(connection, "analyses", "metric_summary_json", "TEXT")
            self._ensure_column(connection, "analyses", "metric_object_key", "TEXT")
            self._ensure_column(connection, "analyses", "inferred_view", "TEXT")
            self._ensure_column(connection, "analyses", "effective_view", "TEXT")
            self._ensure_column(connection, "analyses", "view_confidence", "REAL")
            self._ensure_column(
                connection,
                "analyses",
                "segmentation_request_json",
                "TEXT NOT NULL DEFAULT '{\"enabled\": false}'",
            )
            self._ensure_column(connection, "analyses", "segmentation_summary_json", "TEXT")
            self._ensure_column(connection, "analyses", "segmentation_object_key", "TEXT")

    async def create(
        self,
        analysis_id: str,
        request: CreateAnalysisRequest,
        object_key: str,
    ) -> AnalysisResponse:
        now = utc_now()

        def operation(connection: sqlite3.Connection) -> None:
            connection.execute(
                """
                INSERT INTO analyses (
                    id, filename, content_type, expected_size_bytes, declared_view,
                    status, progress_percent, status_message, object_key,
                    segmentation_request_json,
                    processing_version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    request.filename,
                    request.content_type,
                    request.size_bytes,
                    request.declared_view.value,
                    AnalysisStatus.UPLOADING.value,
                    0,
                    "Waiting for video upload",
                    object_key,
                    request.segmentation.model_dump_json(),
                    "validation-spike-v1",
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
            self._insert_event(
                connection,
                analysis_id,
                AnalysisStatus.UPLOADING,
                0,
                "Waiting for video upload",
                now,
            )

        await self._transaction(operation)
        return await self.get(analysis_id)

    async def get(self, analysis_id: str) -> AnalysisResponse:
        row = await self._run(self._get_row_sync, analysis_id)
        if row is None:
            raise AnalysisNotFoundError(analysis_id)
        return self._to_response(row)

    async def list_analyses(self, limit: int = 50, offset: int = 0) -> list[AnalysisResponse]:
        rows = await self._run(self._list_rows_sync, limit, offset)
        return [self._to_response(row) for row in rows]

    async def delete_analysis(self, analysis_id: str) -> str:
        active = {
            AnalysisStatus.UPLOADING.value,
            AnalysisStatus.QUEUED.value,
            AnalysisStatus.VALIDATING.value,
            AnalysisStatus.EXTRACTING_POSE.value,
            AnalysisStatus.COMPUTING_METRICS.value,
            AnalysisStatus.SEGMENTING_OBJECTS.value,
            AnalysisStatus.GENERATING_ARTIFACTS.value,
        }

        def operation(connection: sqlite3.Connection) -> str:
            row = connection.execute(
                "SELECT object_key, status FROM analyses WHERE id = ?",
                (analysis_id,),
            ).fetchone()
            if row is None:
                raise AnalysisNotFoundError(analysis_id)
            if row["status"] in active:
                raise AnalysisDeleteConflictError(analysis_id)
            connection.execute("DELETE FROM overlay_exports WHERE analysis_id = ?", (analysis_id,))
            connection.execute("DELETE FROM analysis_events WHERE analysis_id = ?", (analysis_id,))
            connection.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
            return str(row["object_key"])

        return await self._transaction(operation)

    async def get_object_key(self, analysis_id: str) -> str:
        row = await self._run(self._get_row_sync, analysis_id)
        if row is None:
            raise AnalysisNotFoundError(analysis_id)
        return str(row["object_key"])

    async def mark_uploaded(self, analysis_id: str, actual_size_bytes: int) -> AnalysisResponse:
        return await self.update_status(
            analysis_id,
            AnalysisStatus.UPLOADED,
            5,
            "Upload complete",
            actual_size_bytes=actual_size_bytes,
        )

    async def update_status(
        self,
        analysis_id: str,
        status: AnalysisStatus,
        progress_percent: int,
        message: str,
        **fields: Any,
    ) -> AnalysisResponse:
        allowed_fields = {
            "actual_size_bytes",
            "validation_outcome",
            "validation_issues_json",
            "video_metadata_json",
            "pose_summary_json",
            "pose_object_key",
            "metric_summary_json",
            "metric_object_key",
            "inferred_view",
            "effective_view",
            "view_confidence",
            "segmentation_summary_json",
            "segmentation_object_key",
            "capabilities_json",
            "error_code",
        }
        unknown = set(fields) - allowed_fields
        if unknown:
            raise ValueError(f"Unsupported fields: {sorted(unknown)}")

        now = utc_now()

        def operation(connection: sqlite3.Connection) -> None:
            assignments = [
                "status = ?",
                "progress_percent = ?",
                "status_message = ?",
                "updated_at = ?",
            ]
            values: list[Any] = [status.value, progress_percent, message, now.isoformat()]
            for name, value in fields.items():
                assignments.append(f"{name} = ?")
                if isinstance(value, (ValidationOutcome, AnalysisStatus)):
                    value = value.value
                values.append(value)
            values.append(analysis_id)
            cursor = connection.execute(
                f"UPDATE analyses SET {', '.join(assignments)} WHERE id = ?",
                values,
            )
            if cursor.rowcount == 0:
                raise AnalysisNotFoundError(analysis_id)
            self._insert_event(
                connection,
                analysis_id,
                status,
                progress_percent,
                message,
                now,
            )

        await self._transaction(operation)
        return await self.get(analysis_id)

    async def recover_interrupted(self) -> int:
        active = {
            AnalysisStatus.QUEUED.value,
            AnalysisStatus.VALIDATING.value,
            AnalysisStatus.EXTRACTING_POSE.value,
            AnalysisStatus.COMPUTING_METRICS.value,
            AnalysisStatus.SEGMENTING_OBJECTS.value,
            AnalysisStatus.GENERATING_ARTIFACTS.value,
        }
        now = utc_now()

        def operation(connection: sqlite3.Connection) -> int:
            placeholders = ",".join("?" for _ in active)
            cursor = connection.execute(
                f"""
                UPDATE analyses
                SET status = ?, progress_percent = 0, status_message = ?,
                    error_code = ?, updated_at = ?
                WHERE status IN ({placeholders})
                """,
                (
                    AnalysisStatus.INTERRUPTED.value,
                    "Local process restarted; retry the analysis",
                    "LOCAL_QUEUE_INTERRUPTED",
                    now.isoformat(),
                    *active,
                ),
            )
            return int(cursor.rowcount)

        return await self._transaction(operation)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    async def _transaction(self, operation: Callable[[sqlite3.Connection], T]) -> T:
        async with self._lock:
            return await asyncio.to_thread(self._transaction_sync, operation)

    def _transaction_sync(self, operation: Callable[[sqlite3.Connection], T]) -> T:
        with self._connect() as connection:
            result = operation(connection)
            connection.commit()
            return result

    async def _run(self, operation: Callable[..., T], *args: Any) -> T:
        async with self._lock:
            return await asyncio.to_thread(operation, *args)

    def _get_row_sync(self, analysis_id: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM analyses WHERE id = ?",
                (analysis_id,),
            ).fetchone()

    def _list_rows_sync(self, limit: int, offset: int) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return list(
                connection.execute(
                    """
                    SELECT * FROM analyses
                    ORDER BY created_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
            )

    @staticmethod
    def _insert_event(
        connection: sqlite3.Connection,
        analysis_id: str,
        status: AnalysisStatus,
        progress_percent: int,
        message: str,
        created_at: datetime,
    ) -> None:
        connection.execute(
            """
            INSERT INTO analysis_events (
                analysis_id, status, progress_percent, message, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (analysis_id, status.value, progress_percent, message, created_at.isoformat()),
        )

    @staticmethod
    def _to_response(row: sqlite3.Row) -> AnalysisResponse:
        validation_issues = [
            ValidationIssue.model_validate(item)
            for item in json.loads(row["validation_issues_json"] or "[]")
        ]
        metadata = (
            VideoMetadata.model_validate(json.loads(row["video_metadata_json"]))
            if row["video_metadata_json"]
            else None
        )
        return AnalysisResponse(
            id=row["id"],
            filename=row["filename"],
            content_type=row["content_type"],
            expected_size_bytes=row["expected_size_bytes"],
            actual_size_bytes=row["actual_size_bytes"],
            declared_view=row["declared_view"],
            inferred_view=row["inferred_view"],
            effective_view=row["effective_view"],
            view_confidence=row["view_confidence"],
            status=row["status"],
            progress_percent=row["progress_percent"],
            status_message=row["status_message"],
            validation_outcome=row["validation_outcome"],
            validation_issues=validation_issues,
            video_metadata=metadata,
            pose_summary=(
                PoseSummary.model_validate(json.loads(row["pose_summary_json"]))
                if row["pose_summary_json"]
                else None
            ),
            metric_summary=(
                {
                    key: MetricValue.model_validate(value)
                    for key, value in json.loads(row["metric_summary_json"]).items()
                }
                if row["metric_summary_json"]
                else None
            ),
            segmentation_enabled=SegmentationRequest.model_validate(
                json.loads(row["segmentation_request_json"] or '{"enabled": false}')
            ).enabled,
            segmentation_summary=(
                SegmentationSummary.model_validate(json.loads(row["segmentation_summary_json"]))
                if row["segmentation_summary_json"]
                else None
            ),
            capabilities=json.loads(row["capabilities_json"] or "[]"),
            processing_version=row["processing_version"],
            error_code=row["error_code"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection,
        table: str,
        column: str,
        declaration: str,
    ) -> None:
        columns = {
            row["name"]
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")

    async def get_pose_object_key(self, analysis_id: str) -> str | None:
        row = await self._run(self._get_row_sync, analysis_id)
        if row is None:
            raise AnalysisNotFoundError(analysis_id)
        return row["pose_object_key"]

    async def get_metric_object_key(self, analysis_id: str) -> str | None:
        row = await self._run(self._get_row_sync, analysis_id)
        if row is None:
            raise AnalysisNotFoundError(analysis_id)
        return row["metric_object_key"]

    async def get_segmentation_request(self, analysis_id: str) -> SegmentationRequest:
        row = await self._run(self._get_row_sync, analysis_id)
        if row is None:
            raise AnalysisNotFoundError(analysis_id)
        return SegmentationRequest.model_validate(
            json.loads(row["segmentation_request_json"] or '{"enabled": false}')
        )

    async def get_segmentation_object_key(self, analysis_id: str) -> str | None:
        row = await self._run(self._get_row_sync, analysis_id)
        if row is None:
            raise AnalysisNotFoundError(analysis_id)
        return row["segmentation_object_key"]

    async def create_export(
        self,
        export_id: str,
        analysis_id: str,
        object_key: str,
    ) -> OverlayExportResponse:
        now = utc_now()

        def operation(connection: sqlite3.Connection) -> None:
            connection.execute(
                """
                INSERT INTO overlay_exports (
                    id, analysis_id, status, progress_percent, status_message,
                    object_key, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    export_id,
                    analysis_id,
                    ExportStatus.QUEUED.value,
                    0,
                    "Waiting for export worker",
                    object_key,
                    now.isoformat(),
                    now.isoformat(),
                ),
            )

        await self._transaction(operation)
        return await self.get_export(export_id)

    async def get_export(self, export_id: str) -> OverlayExportResponse:
        row = await self._run(self._get_export_row_sync, export_id)
        if row is None:
            raise AnalysisNotFoundError(export_id)
        return self._to_export_response(row)

    async def list_exports(self, analysis_id: str) -> list[OverlayExportResponse]:
        await self.get(analysis_id)
        rows = await self._run(self._list_export_rows_sync, analysis_id)
        return [self._to_export_response(row) for row in rows]

    async def get_export_object_key(self, export_id: str) -> str:
        row = await self._run(self._get_export_row_sync, export_id)
        if row is None:
            raise AnalysisNotFoundError(export_id)
        return str(row["object_key"])

    async def update_export(
        self,
        export_id: str,
        status: ExportStatus,
        progress_percent: int,
        message: str,
        *,
        width: int | None = None,
        height: int | None = None,
        error_code: str | None = None,
    ) -> OverlayExportResponse:
        now = utc_now()

        def operation(connection: sqlite3.Connection) -> None:
            cursor = connection.execute(
                """
                UPDATE overlay_exports
                SET status = ?, progress_percent = ?, status_message = ?,
                    width = COALESCE(?, width), height = COALESCE(?, height),
                    error_code = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status.value,
                    progress_percent,
                    message,
                    width,
                    height,
                    error_code,
                    now.isoformat(),
                    export_id,
                ),
            )
            if cursor.rowcount == 0:
                raise AnalysisNotFoundError(export_id)

        await self._transaction(operation)
        return await self.get_export(export_id)

    def _get_export_row_sync(self, export_id: str) -> sqlite3.Row | None:
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM overlay_exports WHERE id = ?",
                (export_id,),
            ).fetchone()

    def _list_export_rows_sync(self, analysis_id: str) -> list[sqlite3.Row]:
        with self._connect() as connection:
            return list(
                connection.execute(
                    """
                    SELECT * FROM overlay_exports
                    WHERE analysis_id = ?
                    ORDER BY created_at DESC
                    """,
                    (analysis_id,),
                ).fetchall()
            )

    @staticmethod
    def _to_export_response(row: sqlite3.Row) -> OverlayExportResponse:
        return OverlayExportResponse(
            id=row["id"],
            analysis_id=row["analysis_id"],
            status=row["status"],
            progress_percent=row["progress_percent"],
            status_message=row["status_message"],
            width=row["width"],
            height=row["height"],
            error_code=row["error_code"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )
