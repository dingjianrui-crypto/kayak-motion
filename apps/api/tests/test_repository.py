from pathlib import Path

import pytest

from kayak_api.models import AnalysisStatus, CreateAnalysisRequest, ViewType
from kayak_api.repository import (
    AnalysisDeleteConflictError,
    AnalysisNotFoundError,
    SQLiteAnalysisRepository,
)


async def test_repository_lists_analyses_and_overlay_exports(tmp_path: Path) -> None:
    repository = SQLiteAnalysisRepository(tmp_path / "kayak.db")
    await repository.initialize()

    await repository.create(
        "an_first",
        CreateAnalysisRequest(
            filename="first.mp4",
            content_type="video/mp4",
            size_bytes=1,
            declared_view=ViewType.FRONT,
        ),
        "local/fi/an_first/original/video.mp4",
    )
    await repository.create(
        "an_second",
        CreateAnalysisRequest(
            filename="second.mp4",
            content_type="video/mp4",
            size_bytes=1,
            declared_view=ViewType.AUTO,
        ),
        "local/se/an_second/original/video.mp4",
    )
    await repository.create_export(
        "exp_second",
        "an_second",
        "local/se/an_second/exports/overlay-exp_second.mp4",
    )
    await repository.update_status(
        "an_second",
        AnalysisStatus.COMPLETED,
        100,
        "Complete",
    )

    analyses = await repository.list_analyses()
    exports = await repository.list_exports("an_second")

    assert [item.id for item in analyses] == ["an_second", "an_first"]
    assert len(exports) == 1
    assert exports[0].id == "exp_second"
    assert exports[0].analysis_id == "an_second"

    object_key = await repository.delete_analysis("an_second")
    remaining = await repository.list_analyses()

    assert object_key == "local/se/an_second/original/video.mp4"
    assert [item.id for item in remaining] == ["an_first"]
    with pytest.raises(AnalysisNotFoundError):
        await repository.list_exports("an_second")


async def test_repository_refuses_to_delete_active_analysis(tmp_path: Path) -> None:
    repository = SQLiteAnalysisRepository(tmp_path / "kayak.db")
    await repository.initialize()
    await repository.create(
        "an_active",
        CreateAnalysisRequest(
            filename="active.mp4",
            content_type="video/mp4",
            size_bytes=1,
            declared_view=ViewType.FRONT,
        ),
        "local/ac/an_active/original/video.mp4",
    )
    await repository.update_status(
        "an_active",
        AnalysisStatus.QUEUED,
        10,
        "Queued",
    )

    with pytest.raises(AnalysisDeleteConflictError):
        await repository.delete_analysis("an_active")
