from __future__ import annotations

import asyncio

from kayak_api.config import get_settings
from kayak_api.pose import MediaPipePoseEstimator


async def main() -> None:
    settings = get_settings()
    estimator = MediaPipePoseEstimator(
        model_path=settings.pose_model_path,
        model_url=settings.pose_model_url,
        auto_download=True,
        sample_fps=settings.pose_sample_fps,
    )
    await estimator.ensure_model()
    print(f"Pose model ready: {settings.pose_model_path}")


if __name__ == "__main__":
    asyncio.run(main())
