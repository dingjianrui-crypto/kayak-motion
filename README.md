# Sprint Kayak Analyzer

Phase 1 prototype for extracting and visualizing measurable body motion from
front-view, side-view, or back-view sprint kayak videos, with an automatic
view-selection mode.

The current implementation provides:

- create an analysis;
- upload a local video;
- validate video metadata with `ffprobe`;
- process jobs through an in-memory queue;
- report accepted, limited, or rejected input;
- extract selected 2D body landmarks with MediaPipe;
- calculate pose coverage and mean confidence;
- persist frame-level pose results;
- draw a synchronized, toggleable skeleton overlay; and
- calculate front-view shoulder tilt, torso lateral lean, head offset, and
  approximate stroke rate;
- infer front, side, or back view from tracked skeleton geometry when Auto mode
  is selected;
- calculate back-view shoulder tilt, torso lateral lean, head offset, and
  approximate stroke rate using the coronal-view metric profile;
- calculate side-view left/right elbow angle, torso lean, hand height, and
  approximate stroke rate;
- show synchronized measurements in compact top-of-video badges;
- draw confidence-gated angle arcs and labels on the relevant joints or
  reference lines;
- report lowest, average, and highest clip values for supported measurements;
- optionally run SAM3 object segmentation for paddle and boat prompts, then
  calculate paddle-to-boat, paddle-to-horizontal, paddle-to-vertical, and
  boat-to-horizontal centerline angles;
- export an MP4 with the skeleton and available metrics burned into the video
  while preserving the source width, height, frame rate, and audio; and
- expose explicit processing status without fabricating unavailable metrics.

## Local development

Requirements:

- Python 3.11+
- Node.js 20+
- FFmpeg/ffprobe
- `uv`

Install and run the API:

```bash
cd apps/api
uv sync --dev
uv run python -m kayak_api.download_model
uv run uvicorn kayak_api.main:app --reload
```

The model command downloads Google's official
`pose_landmarker_full.task` bundle once into `.local-data/models`. The API also
attempts this download automatically on the first accepted analysis. If the
machine cannot reach Google Storage, download the model manually:

```text
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

Place it at:

```text
apps/api/.local-data/models/pose_landmarker_full.task
```

Install and run the web app in another terminal:

```bash
cd apps/web
npm install
npm run dev
```

Open `http://127.0.0.1:5173` or `http://localhost:5173`.

Local mode uses SQLite, filesystem object storage, and an in-memory queue. The
service interfaces are designed for later PostgreSQL, Volcengine TOS, and Redis
adapters.

Object segmentation is optional. To enable it, run a compatible SAM3 service and
set `KAYAK_SAM3_BASE_URL` to its base URL, for example:

```bash
KAYAK_SAM3_BASE_URL=http://127.0.0.1:8010
```

When selected in the upload form, the API uploads the stored source video to
SAM3, creates a segmentation job with the configured text prompts and detection
settings, stores the result manifest plus frame-level angle records, and exposes
them through `/api/v1/analyses/{analysis_id}/segmentation`. If SAM3 is not
configured or the segmentation job fails, the body-motion analysis can still
complete with a validation issue explaining what happened.

By default, the local worker keeps polling an active SAM3 job until SAM3 reaches
a terminal state. Set `KAYAK_SAM3_JOB_TIMEOUT_SECONDS` to a positive value only
if you want the local worker to stop waiting after that many seconds; `0` means
no local SAM3 job timeout.

The pose overlay currently assumes landscape video without rotation metadata.
Video normalization, trajectory charts, and side-view measurements remain
subsequent milestones.

Front-view values use cyan for high confidence, amber for limited confidence,
and an em dash when unavailable. Positive shoulder tilt means the image-right
shoulder is lower. Positive torso lean and head offset mean movement toward
image-right. Stroke rate is explicitly approximate until the stroke-counting
convention is validated with coaches.

Back-view values currently reuse the front-view/coronal measurement profile with
a distinct `BACK` metric profile so sign conventions can be refined separately.
Auto mode stores the inferred view, effective view, and confidence; uncertain
auto inference is rejected instead of fabricating view-specific measurements.

Side-view overlays show approximate stroke rate, left elbow angle, right elbow
angle, torso lean, and pose confidence. Hand-height measurements are retained in
the metric artifact for later trajectory charts. When one arm is occluded, its
elbow value is suppressed independently.

Overlay export re-encodes the video using H.264 so the pixel dimensions remain
unchanged, but compression, quality, and byte size will not be identical to the
source file.

Exported metric labels and closing statistics are bilingual Chinese and
English. The statistics remain visible over the final two seconds. Production
Linux images should install Noto Sans CJK; macOS uses the available system
Unicode font automatically.

## Documents

- [Product requirements](kayak_analyzer_prd.md)
- [Technical design](technical_design.md)
