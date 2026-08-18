# Sprint Kayak Technique Analyzer — Technical Design

## 1. Purpose

This document translates the Phase 1 product requirements into an implementable
system design.

The system accepts a front-view, side-view, or back-view video of one sprint
kayak athlete on real water. It can also infer the view from detected skeleton
geometry in Auto mode, extracts two-dimensional body motion, rejects or
suppresses unreliable measurements, and presents synchronized overlays, charts,
and data exports.

Phase 1 is a measurement and visualization system. It does not score technique,
diagnose injuries, or generate coaching advice.

## 2. Design Principles

1. **Never invent a value.** Missing or unreliable measurements remain missing.
2. **Every displayed metric is traceable.** Its landmarks, formula, confidence,
   view requirements, and processing version are recorded.
3. **Camera views are separate analysis profiles.** Auto mode chooses an
   effective profile only when view inference is confident.
4. **The original video is preserved.** Derived video and data are separate
   artifacts.
5. **Pose models are replaceable.** The product must not depend permanently on
   one pose-estimation vendor or model.
6. **Processing is asynchronous.** Upload requests do not wait for video
   inference and rendering.
7. **The browser draws interactive overlays.** A rendered overlay video is an
   export, not the only visualization.

## 3. Phase 1 Scope

### Included

- MP4 and MOV uploads
- One athlete in a sprint kayak
- User-declared front, side, back, or auto view mode
- Video suitability validation
- 2D pose extraction
- Temporal tracking and smoothing
- View-specific metrics
- Approximate stroke-cycle detection
- Three confidence levels: landmark, measurement, and clip
- Interactive annotated playback
- Synchronized charts and stroke comparisons
- CSV and JSON export
- Optional rendered MP4 with selected overlays

### Excluded

- Paddle or blade detection
- Exact catch, drive, exit, and recovery classification
- Exact torso axial-rotation angle
- Boat speed
- Heart rate
- Power output
- Sensor cadence
- Overall technique score
- Automated coaching feedback
- Multi-athlete analysis
- Live processing

## 4. Proposed Technology Stack

The stack is intentionally conventional so the computer-vision work remains the
main technical risk.

| Layer | Choice | Reason |
|---|---|---|
| Web application | React with TypeScript | Good video/canvas and chart ecosystem |
| API | Python with FastAPI | Fits Python CV libraries and typed HTTP contracts |
| Job queue | Queue adapter: in-memory locally, Redis-backed in production | Simple local setup with production-safe scaling |
| Analysis worker | Python execution component; local process executor or production container | Isolates CPU/GPU and model dependencies |
| Video tools | FFmpeg and ffprobe | Video metadata, decoding, normalization, and export |
| Pose adapter | MediaPipe Pose Landmarker baseline | Fast first benchmark; replaceable behind an adapter |
| Numeric processing | NumPy and SciPy | Geometry, filtering, peak detection, statistics |
| Database | PostgreSQL | Job metadata, artifact references, configuration versions |
| Object storage | Volcengine TOS; MinIO locally through an adapter | Original video and generated artifacts |
| Charts | A canvas/SVG chart library | Synchronized time-series and comparison charts |
| Local environment | Docker Compose | Repeatable web, API, DB, and object store; Redis profile optional |

Production uses a real Redis-backed worker queue rather than FastAPI in-process
background tasks because pose inference and video rendering are heavy,
retryable jobs. Local deployment may use the in-memory queue described below,
with one API instance and one local worker runner.

MediaPipe is only the initial adapter. It must be benchmarked against
representative sprint-kayak footage before it is accepted. The adapter contract
allows another 2D model to replace it without changing metric calculation or
the frontend.

## 5. High-Level Architecture

```mermaid
flowchart LR
    U["Browser"] -->|"Create upload"| API["API service"]
    API -->|"Signed upload URL"| U
    U -->|"Upload original"| OBJ["Object storage"]
    U -->|"Start analysis"| API
    API --> DB["PostgreSQL"]
    API --> Q["Job queue adapter"]
    Q --> W["Analysis worker"]
    W --> OBJ
    W --> DB
    W -->|"Progress events"| API
    API -->|"Status / results"| U
    U -->|"Video stream"| OBJ
    U -->|"Frame data / metrics"| API
```

### Main components

#### Web application

- Guides video capture and upload.
- Requires the user to select front or side view.
- Shows validation and processing progress.
- Synchronizes video, canvas overlays, metrics, and charts.
- Exports data and requests a rendered overlay video.

#### API service

- Creates analyses and short-lived TOS upload/download instructions.
- Validates request-level metadata and permissions.
- Enqueues processing jobs.
- Returns status, results, configuration versions, and artifact URLs.
- Does not decode video or run pose inference.

#### Analysis worker

- Runs through the API's bounded local process executor when
  `QUEUE_BACKEND=memory`.
- Runs as one or more separate worker containers when `QUEUE_BACKEND=redis`.
- Probes and decodes the video.
- Validates technical and visual suitability.
- Runs pose estimation.
- Repairs left/right identity where defensible.
- Smooths valid pose tracks.
- Computes view-specific measurements.
- Detects approximate stroke cycles.
- Calculates confidence and rejection reasons.
- Writes result artifacts and job state.

#### Object storage

Stores:

- original upload;
- normalized preview video;
- frame-level pose result;
- metric result;
- thumbnail;
- CSV/JSON exports; and
- optional rendered overlay video.

The hosted implementation uses Volcengine Torch Object Storage (TOS). Buckets
remain private. The browser receives narrowly scoped, short-lived pre-signed
upload or download instructions from the API; permanent TOS access keys never
reach the browser.

Storage access is isolated behind a `BlobStore` interface so local development
can use MinIO without leaking provider-specific calls into analysis code.

```python
class BlobStore:
    def create_upload(self, key, content_type, size_bytes) -> UploadPlan: ...
    def complete_upload(self, upload: UploadCompletion) -> ObjectMetadata: ...
    def head(self, key) -> ObjectMetadata: ...
    def open_reader(self, key, byte_range=None) -> BinaryIO: ...
    def put_file(self, key, path, content_type, metadata=None) -> ObjectMetadata: ...
    def create_download_url(self, key, expires_seconds) -> str: ...
    def delete(self, key) -> None: ...
```

## 6. Analysis State Machine

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> UPLOADING
    UPLOADING --> UPLOADED
    UPLOADED --> QUEUED
    QUEUED --> VALIDATING
    VALIDATING --> REJECTED
    VALIDATING --> EXTRACTING_POSE
    EXTRACTING_POSE --> COMPUTING_METRICS
    COMPUTING_METRICS --> GENERATING_ARTIFACTS
    GENERATING_ARTIFACTS --> COMPLETED
    VALIDATING --> FAILED
    EXTRACTING_POSE --> FAILED
    COMPUTING_METRICS --> FAILED
    GENERATING_ARTIFACTS --> FAILED
    FAILED --> QUEUED: retryable
```

`REJECTED` means processing worked but the clip is unsuitable. `FAILED` means a
technical error occurred.

Every state transition records:

- timestamp;
- processing version;
- progress percentage;
- user-facing message;
- internal diagnostic code; and
- retry count.

### 6.1 Queue abstraction

Application code depends on a small queue contract rather than Redis directly:

```python
class JobQueue:
    async def enqueue(self, job: JobMessage) -> None: ...
    async def cancel(self, job_id: str) -> bool: ...
    async def approximate_depth(self) -> int: ...
    async def start_consumer(self, handler: JobHandler) -> None: ...
    async def stop_consumer(self) -> None: ...
```

`JobMessage` contains identifiers and versions, not video bytes:

```text
job_id
job_type
analysis_id
analysis_revision
attempt
configuration_version
created_at
```

The database remains the authoritative source of job and analysis state. Queue
messages are delivery signals and may be duplicated, delayed, or lost. Every
handler must therefore be idempotent and acquire a database-backed execution
lease before starting work.

#### Local in-memory backend

Use an `asyncio.Queue` inside the API process and a local consumer that dispatches
heavy work to a bounded process executor. Default concurrency is one analysis
job. FFmpeg continues to run as a subprocess.

Local constraints:

- one application instance only;
- API and queue consumer must run in the same service/process;
- queued messages are lost when the process stops;
- no cross-machine workers;
- no durable delayed retry;
- intended for development and demonstrations, not shared environments.

On startup, the local runner searches the database for analyses left in
`QUEUED` or active processing states. In development it may re-enqueue them when
their execution lease has expired; otherwise it marks them `INTERRUPTED` with a
retry action. This prevents a job from appearing to process forever after a
restart.

#### Production Redis backend

The Redis implementation uses the same `JobMessage` and handler contract and
adds:

- durable queue delivery;
- multiple worker processes and machines;
- visibility/lease timeout;
- bounded retries with exponential backoff;
- dead-letter handling;
- queue priority for analysis versus overlay export; and
- operational queue-depth and age metrics.

Switching backend is configuration-only:

```text
QUEUE_BACKEND=memory
QUEUE_BACKEND=redis
REDIS_URL=redis://...
```

Do not branch analysis behavior by backend. The same idempotency, leasing,
progress updates, cancellation checks, and artifact publication rules apply to
both.

## 7. Video Ingestion

### 7.1 Initial upload constraints

Configurable defaults:

| Constraint | MVP default |
|---|---:|
| Maximum duration | 60 seconds |
| Minimum duration | 5 seconds |
| Maximum upload size | 500 MB |
| Minimum frame rate | 30 fps |
| Preferred frame rate | 60 fps |
| Minimum short-side resolution | 720 pixels |
| Supported containers | MP4, MOV |

These are product defaults, not biological requirements, and can be revised
after testing.

### 7.2 Technical validation

Use `ffprobe` to extract:

- container and codec;
- duration;
- width and height;
- average and nominal frame rate;
- rotation metadata;
- pixel format;
- time base;
- frame timestamps when needed; and
- audio presence.

Reject corrupted, unreadable, truncated, zero-duration, or unsupported files.
Do not trust the browser-provided MIME type.

### 7.3 Normalization

Create a preview proxy while preserving the original:

- apply rotation metadata;
- maintain the original aspect ratio;
- retain source frame timestamps;
- encode to browser-compatible H.264 MP4;
- cap preview resolution without upscaling;
- preserve audio when possible; and
- assign a stable analysis time origin of zero.

Inference uses decoded frames associated with original presentation timestamps.
It must not assume perfectly constant frame intervals.

### 7.4 Volcengine TOS upload design

The browser uploads directly to TOS so large video bodies do not pass through
the API service.

The API selects one of two upload modes:

| File size | Upload mode | MVP default |
|---|---|---:|
| Below multipart threshold | Pre-signed single-object upload | `< 64 MB` |
| At or above threshold | Pre-signed multipart upload | `>= 64 MB` |

The 64 MB threshold is an application setting, not a TOS limit. Use 16 MB parts
initially. TOS requires every multipart part except the last to be at least 5 MB
and supports part numbers from 1 through 10,000.

#### Single-object flow

1. API allocates an immutable object key.
2. API generates a short-lived pre-signed upload instruction for that exact
   bucket, key, method, and required content type.
3. Browser uploads directly to TOS and displays byte progress.
4. Browser calls `complete-upload`.
5. API calls `HeadObject` and checks object existence, expected size, content
   type, and stored upload metadata.
6. API enqueues analysis only after verification succeeds.

TOS also supports browser POST-form signing. The storage adapter may use that
mechanism instead of a pre-signed PUT if browser compatibility tests favor it;
the API contract returns a generic `UploadPlan` so the frontend supports either
without changing analysis logic.

#### Multipart flow

1. API initiates `CreateMultipartUpload` for the immutable key.
2. API returns `upload_id`, part size, and short-lived signed instructions for
   the required `UploadPart` calls.
3. Browser uploads a small bounded number of parts concurrently.
4. Browser records each successful part number and returned `ETag`.
5. Failed parts are retried with exponential backoff and jitter.
6. Browser submits the ordered part-number/ETag list to `complete-upload`.
7. API calls `CompleteMultipartUpload`.
8. API verifies the completed object with `HeadObject`, then enqueues analysis.

The browser may resume an interrupted upload while the multipart session and
signatures remain valid. If signatures expire, the API issues new part
instructions for the same authorized analysis and upload id.

Abort abandoned multipart uploads through both:

- a scheduled application cleanup job; and
- a TOS lifecycle rule where the selected bucket configuration supports it.

#### Upload security

- Store the bucket as private.
- Keep TOS AK/SK credentials only in the API/worker secret store.
- Prefer a restricted service identity with only the required object-prefix
  actions.
- Never return permanent credentials to the browser.
- Scope each signed instruction to one operation and immutable object key.
- Use a 15-minute default upload-signature lifetime and refresh when needed.
- Use a 5-minute default download-signature lifetime for playback and export.
- Return signed URLs only over HTTPS.
- Redact query strings from application logs because signatures are carried in
  the URL.
- Do not accept a bucket or object key supplied by the browser.

#### Object-key layout

Avoid user filenames and timestamp-only sequential keys. Allocate random
prefixes to reduce hot key patterns and prevent path guessing:

```text
{environment}/{random_shard}/{analysis_id}/original/{object_uuid}.{extension}
{environment}/{random_shard}/{analysis_id}/preview/preview.mp4
{environment}/{random_shard}/{analysis_id}/results/pose.parquet
{environment}/{random_shard}/{analysis_id}/results/metrics.parquet
{environment}/{random_shard}/{analysis_id}/exports/data.json
{environment}/{random_shard}/{analysis_id}/exports/data.csv
{environment}/{random_shard}/{analysis_id}/exports/overlay-{export_id}.mp4
{environment}/{random_shard}/{analysis_id}/temporary/{stage}/{artifact}
```

Store the original filename as sanitized database metadata, not as the object
key.

#### Bucket configuration

Production TOS configuration:

- private ACL and deny anonymous access;
- HTTPS-only application access;
- CORS restricted to the production web origins;
- allowed CORS methods: `PUT`, `POST`, `GET`, and `HEAD`;
- expose headers needed by multipart upload, including `ETag`;
- allow only required request headers;
- default server-side encryption enabled;
- lifecycle cleanup for temporary artifacts and abandoned multipart uploads;
- access logging/monitoring enabled without logging signed query strings in the
  application; and
- versioning disabled initially for immutable analysis keys unless recovery
  requirements justify its extra cost.

Retention periods for originals and completed results remain deployment
configuration until the product specifies a retention policy. Temporary stage
artifacts should expire automatically after seven days.

#### Worker access

Workers use the official TOS Python SDK through `BlobStore`. Prefer streaming an
object to an ephemeral local file because FFmpeg requires efficient seeking.
Delete the local file at job completion. Generated artifacts are uploaded with
the SDK, checked with `HeadObject`, and only then published in the database.

Record the TOS request id for failed operations to support provider-side
diagnosis, but do not expose credentials, authorization headers, or signed URLs
in logs.

## 8. Visual Suitability Validation

Validation occurs in two passes.

### 8.1 Fast sampling pass

Sample frames across the clip to estimate:

- number of people;
- athlete bounding-box coverage;
- required-landmark visibility;
- blur;
- brightness and clipping;
- athlete scale variation;
- camera motion;
- view compatibility; and
- the longest likely usable segment.

### 8.2 Full pose pass

Confirm:

- one dominant pose track;
- sufficient continuity;
- enough required joints;
- at least eight approximate stroke cycles when cycle detection is confident;
- view-specific geometry is plausible; and
- a sufficient proportion of usable frames exists.

### 8.3 Outcomes

The validator returns one of:

- `ACCEPTED`
- `ACCEPTED_WITH_LIMITATIONS`
- `REJECTED`

Example limitation codes:

- `KNEES_MOSTLY_OCCLUDED`
- `WRIST_TRACKING_INTERMITTENT`
- `CAMERA_MOTION_HIGH`
- `ATHLETE_SCALE_CHANGES_HIGH`
- `ONLY_PARTIAL_CLIP_USABLE`

Example rejection codes:

- `ATHLETE_TOO_SMALL`
- `ATHLETE_OUT_OF_FRAME`
- `MULTIPLE_PEOPLE_AMBIGUOUS`
- `POSE_COVERAGE_TOO_LOW`
- `VIDEO_TOO_BLURRY`
- `CAMERA_SHAKE_EXCESSIVE`
- `VIEW_MISMATCH`
- `TOO_FEW_STROKES`
- `FRAME_RATE_TOO_LOW`

All codes map to a short explanation and specific re-recording guidance.

## 9. Pose Estimation and Tracking

### 9.1 Pose adapter

Define a model-neutral interface:

```python
class PoseEstimator:
    def infer_video_frame(
        self,
        image_rgb: NDArray,
        timestamp_ms: int,
    ) -> list[PoseCandidate]:
        ...
```

Each `PoseCandidate` contains:

- model name and version;
- person-level confidence;
- normalized 2D landmark coordinates;
- per-landmark presence/visibility/confidence when provided;
- bounding box; and
- optional segmentation mask.

The baseline adapter uses MediaPipe in video mode with monotonically increasing
timestamps. Only image-coordinate landmarks are used for Phase 1 metrics.
Model-provided world coordinates are retained only for experiments and never
displayed as validated 3D measurements.

### 9.2 Athlete selection

When multiple candidates appear:

1. Prefer the candidate overlapping the previous athlete box.
2. Compare torso-center displacement and scale change.
3. Prefer the most temporally continuous shoulder/hip geometry.
4. Mark the frame ambiguous if the candidates cannot be separated reliably.

Do not silently switch athlete identity.

### 9.3 Left/right identity correction

Paddling creates arm crossings that can cause landmark identity swaps.

For each new frame, compare:

- model-provided identity;
- predicted landmark position from recent velocity;
- limb-length continuity;
- shoulder-to-elbow and elbow-to-wrist continuity; and
- the total motion cost for original versus swapped assignments.

Correct a swap only when the alternative has a substantially lower continuity
cost. Otherwise mark both affected limb measurements uncertain.

### 9.4 Coordinate systems

Store three coordinate forms:

1. **Image coordinates:** normalized `x` and `y` from the input frame.
2. **Pixel coordinates:** used only for drawing.
3. **Body-normalized coordinates:** used for motion comparison.

Define:

```text
shoulder_center = midpoint(left_shoulder, right_shoulder)
hip_center      = midpoint(left_hip, right_hip)
torso_length    = distance(shoulder_center, hip_center)
body_origin     = hip_center
```

Where visibility permits, normalize relative displacement by a robust median
torso length over the local usable segment. Shoulder width can be a fallback
for front-view clips.

This normalization reduces scale changes but does not reconstruct depth.

### 9.5 Camera motion

Estimate global camera motion from background feature tracks while masking the
athlete region. Calculate a frame-to-reference affine transform and a quality
score.

Use stabilization only for screen-relative metrics such as head movement. Joint
angles and body-relative trajectories do not require background stabilization.

If the background solution is weak, suppress screen-relative stability metrics.
Never interpret camera shake as athlete instability.

### 9.6 Temporal filtering

Filtering rules:

- operate independently on contiguous valid segments;
- use timestamps rather than frame indices;
- use a low-lag filter suitable for human motion;
- do not fill long gaps;
- permit interpolation only for gaps of at most three frames and only when both
  endpoints are high confidence;
- retain raw and filtered coordinates; and
- record filter type and parameters with the result.

The first implementation should benchmark a One Euro filter and a
Savitzky–Golay filter. The selected filter must minimize pose jitter without
materially shrinking peak movement or shifting stroke timing.

## 10. View Validation

The user declares `FRONT` or `SIDE`. The system verifies compatibility rather
than attempting unrestricted automatic classification.

### Side-view compatibility signals

- shoulder and hip pairs show sustained foreshortening;
- torso and arm geometry supports sagittal measurements;
- athlete motion is predominantly lateral across the image; and
- required side-view landmarks are sufficiently separated.

### Front-view compatibility signals

- left/right shoulders and hips are usually distinguishable;
- shoulder-line width is sufficiently visible;
- lateral symmetry measurements are geometrically plausible; and
- the athlete travels approximately toward or away from the camera.

If the clip transitions substantially between views, analyze only the longest
compatible segment or reject it. Phase 1 does not mix metric profiles within a
single result.

## 11. Geometry Utilities

### 11.1 Three-point angle

For points `A`, `B`, and `C`, where `B` is the joint:

```text
u = A - B
v = C - B
angle = degrees(acos(clamp(dot(u, v) / (|u| |v|), -1, 1)))
```

The measurement is invalid if either vector is near zero or any required
landmark fails confidence.

### 11.2 Directed line angle

For vector `v = end - start`:

```text
angle_to_horizontal = degrees(atan2(v.y, v.x))
```

Convert to an angle relative to vertical or the stabilized frame as required.
Definitions must state sign convention explicitly.

## 12. Phase 1 Metrics

Every metric implementation conforms to:

```python
class Metric:
    id: str
    version: str
    supported_views: set[View]
    required_landmarks: set[Landmark]

    def calculate(frame_context) -> MetricSample | MissingMeasurement:
        ...
```

Every sample contains value, unit, confidence, source timestamp, raw/filtered
status, and optional missing reason.

### 12.1 Side-view metrics

#### Elbow angle

For each visible arm:

```text
angle(shoulder, elbow, wrist)
```

Unit: degrees.

Suppress during arm crossings or when any landmark is unreliable.

#### Torso lean

Use the vector from hip center to shoulder center. Report its signed angle from
the stabilized vertical:

- positive: forward in the declared direction of travel;
- negative: backward.

Direction of travel is inferred from sustained athlete motion and confirmed in
the UI if ambiguous.

This is not torso axial rotation.

#### Hand height

For each wrist:

```text
(shoulder_center.y - wrist.y) / torso_length
```

Unit: torso lengths. Preserve a documented sign convention.

#### Hand path

Express wrist position in a body-centered coordinate frame:

```text
normalized_wrist = (wrist - hip_center) / torso_length
```

Output the trajectory rather than a single quality number.

#### Head stability

Use the midpoint of the ears when available; otherwise use the model's head
center proxy. Express movement relative to shoulder center and torso length.

Report:

- horizontal range;
- vertical range; and
- root-mean-square displacement within each approximate cycle.

Do not calculate screen-relative stability unless camera stabilization succeeds.

#### Range of motion

Per approximate cycle, report min, max, and range for validated angle and
trajectory metrics. Do not combine different metrics into one score.

### 12.2 Front-view metrics

#### Shoulder tilt

Use the left-to-right shoulder vector:

```text
degrees(atan2(right_shoulder.y - left_shoulder.y,
              right_shoulder.x - left_shoulder.x))
```

Unit: signed degrees relative to stabilized horizontal.

#### Torso lateral lean

Use hip-center-to-shoulder-center displacement relative to stabilized vertical.

Unit: signed degrees.

#### Lateral head movement

Use head-center horizontal displacement relative to shoulder center, normalized
by shoulder width or torso length.

#### Left/right limb trajectories

Store body-normalized elbow and wrist paths for each side. The UI displays both
curves without calling either one correct.

#### Movement symmetry

After reliable cycle detection:

1. Normalize each left and right cycle to 0–100% time.
2. Mirror the horizontal coordinate where appropriate.
3. Compare only corresponding validated samples.
4. Report path difference and timing difference as descriptive data.

Do not turn symmetry into a technique score in Phase 1.

### 12.3 Metrics supported in both views

#### Stroke rate

Estimate cycle period from validated body-motion signals:

- wrist vertical and horizontal position relative to torso;
- elbow angle;
- shoulder-relative wrist distance.

Process:

1. Detrend and filter signals.
2. Estimate the dominant period using autocorrelation or a spectral estimate.
3. Detect candidate extrema using the dominant period as a spacing prior.
4. Cross-check candidates across both wrists and elbow signals.
5. Reject implausible or inconsistent cycles.

```text
stroke_rate_spm = 60 / median_cycle_duration_seconds
```

The precise sprint-kayak convention for counting a stroke must be confirmed
with coaches and then fixed in the metric definition.

#### Stroke timing consistency

For accepted cycles, report:

- cycle count;
- median duration;
- interquartile range;
- coefficient of variation; and
- individual cycle durations.

Use "approximate cycle" in the UI until body-only cycle detection is validated.

## 13. Confidence Model

Confidence is not the pose model's number copied into the interface. It is a
calculated quality signal with explicit inputs.

### 13.1 Landmark confidence

Normalize model-specific signals to `[0, 1]`.

For the baseline:

```text
landmark_confidence =
    model_visibility
    × temporal_continuity_factor
    × geometry_plausibility_factor
```

Factors are clamped to `[0, 1]`.

### 13.2 Measurement confidence

For a measurement requiring landmarks `L`:

```text
measurement_confidence =
    min(confidence(L))
    × view_compatibility
    × camera_quality_if_required
    × continuity_factor
```

Use the minimum landmark confidence because one bad joint can invalidate an
angle.

Initial configurable presentation bands:

| Confidence | Label | Presentation |
|---|---|---|
| `>= 0.75` | High | Cyan solid |
| `0.55–0.75` | Limited | Amber dashed |
| `< 0.55` | Unavailable | Suppressed/gray |

These are prototype defaults and require calibration.

### 13.3 Clip suitability

The clip result considers:

- proportion of usable frames;
- longest continuous usable segment;
- pose coverage by required landmark;
- athlete scale;
- view compatibility;
- camera-motion quality;
- scale-change severity; and
- accepted stroke-cycle count.

Initial acceptance proposal:

- at least 70% usable frames in the selected segment;
- at least eight accepted cycles;
- median required-landmark confidence of at least 0.65; and
- athlete torso height of at least 80 pixels in the analysis proxy.

These values must remain configuration, be recorded per analysis, and be tuned
against a representative test set.

### 13.4 Missing-data rules

Missing reasons include:

- `LANDMARK_LOW_CONFIDENCE`
- `LANDMARK_OCCLUDED`
- `IDENTITY_AMBIGUOUS`
- `VIEW_UNSUPPORTED`
- `CAMERA_STABILIZATION_UNAVAILABLE`
- `GEOMETRY_IMPLAUSIBLE`
- `INTERPOLATION_GAP_TOO_LONG`
- `CYCLE_NOT_DETECTED`

The API returns missing reasons; the frontend never converts them to zero.

## 14. Result Artifacts

### 14.1 Frame-level pose artifact

Store internally as compressed columnar data or compressed JSON. One row per
timestamp and landmark:

```text
timestamp_ms
frame_index
landmark
x_normalized_raw
y_normalized_raw
x_normalized_filtered
y_normalized_filtered
confidence
is_interpolated
missing_reason
```

### 14.2 Metric artifact

```text
timestamp_ms
metric_id
metric_version
side
value
unit
confidence
cycle_id
missing_reason
```

### 14.3 Cycle artifact

```text
cycle_id
start_ms
end_ms
duration_ms
confidence
detection_signals
rejection_reason
```

### 14.4 Summary artifact

Contains:

- video metadata;
- analysis profile and usable segment;
- validation outcome and limitations;
- model, filter, metric, and configuration versions;
- summary statistics;
- confidence distributions;
- artifact URLs; and
- processing diagnostics safe for user display.

## 15. API Design

Use `/api/v1`.

### Create an analysis

```http
POST /api/v1/analyses
```

```json
{
  "filename": "session-01.mov",
  "content_type": "video/quicktime",
  "size_bytes": 48122310,
  "declared_view": "SIDE"
}
```

Response:

```json
{
  "analysis_id": "an_01...",
  "status": "UPLOADING",
  "upload_plan": {
    "mode": "SINGLE",
    "method": "PUT",
    "url": "short-lived-signed-tos-url",
    "required_headers": {
      "Content-Type": "video/quicktime"
    },
    "expires_at": "2026-07-03T10:00:00Z"
  }
}
```

### Complete upload and enqueue

```http
POST /api/v1/analyses/{analysis_id}/complete-upload
```

For a single upload:

```json
{
  "mode": "SINGLE"
}
```

For a multipart upload:

```json
{
  "mode": "MULTIPART",
  "upload_id": "provider-upload-id",
  "parts": [
    {"part_number": 1, "etag": "returned-etag"},
    {"part_number": 2, "etag": "returned-etag"}
  ]
}
```

The API verifies that the upload belongs to the analysis, completes multipart
assembly when required, checks the object using TOS `HeadObject`, and enqueues
the job idempotently. A multipart ETag must not be treated as a whole-file MD5
checksum.

### Refresh upload instructions

```http
POST /api/v1/analyses/{analysis_id}/upload-instructions
```

For an authorized, incomplete upload, returns fresh short-lived instructions
without allocating a different object key. The server determines which parts
may be uploaded and never accepts an arbitrary bucket or key.

### Get status

```http
GET /api/v1/analyses/{analysis_id}
```

Returns state, progress, validation result, limitations, errors, and available
artifacts.

### Get time-series results

```http
GET /api/v1/analyses/{analysis_id}/timeseries?from_ms=0&to_ms=10000
```

Support downsampling for charts while retaining min/max envelope so peaks are
not hidden.

### Get cycles

```http
GET /api/v1/analyses/{analysis_id}/cycles
```

### Request rendered overlay

```http
POST /api/v1/analyses/{analysis_id}/overlay-exports
```

```json
{
  "layers": ["skeleton", "elbow_angle", "hand_path", "confidence"]
}
```

Rendering is a separate queued job.

### Download data

```http
GET /api/v1/analyses/{analysis_id}/exports/data.csv
GET /api/v1/analyses/{analysis_id}/exports/data.json
```

## 16. Database Model

### `analyses`

- `id`
- `status`
- `declared_view`
- `validated_view`
- `validation_outcome`
- `usable_start_ms`
- `usable_end_ms`
- `progress_percent`
- `processing_version`
- `configuration_version`
- `error_code`
- `created_at`
- `updated_at`

### `artifacts`

- `id`
- `analysis_id`
- `kind`
- `object_key`
- `content_type`
- `size_bytes`
- `checksum`
- `created_at`

### `upload_sessions`

- `id`
- `analysis_id`
- `provider`
- `bucket`
- `object_key`
- `mode`
- `provider_upload_id`
- `expected_size_bytes`
- `expected_content_type`
- `status`
- `expires_at`
- `completed_at`
- `created_at`

The bucket and object key are allocated by the server and are immutable after
the upload session is created.

### `upload_parts`

- `upload_session_id`
- `part_number`
- `etag`
- `size_bytes`
- `completed_at`

Use a unique constraint on `(upload_session_id, part_number)`.

### `analysis_events`

- `id`
- `analysis_id`
- `state`
- `progress_percent`
- `message_code`
- `diagnostic`
- `created_at`

### `overlay_exports`

- `id`
- `analysis_id`
- `status`
- `layers`
- `artifact_id`
- `created_at`
- `updated_at`

Large frame-level results live in object storage, not relational rows.

## 17. Frontend Playback and Overlay

### 17.1 Interactive overlay

Use:

- an HTML video element;
- a transparent canvas positioned over the video;
- frame callbacks synchronized to presented video frames;
- pose and metric data indexed by timestamp; and
- interpolation only for drawing between two adjacent valid result samples.

Do not burn the interactive overlay into the preview video. This allows users
to toggle:

- skeleton;
- joint markers;
- elbow angle;
- torso lean;
- hand path;
- confidence; and
- approximate cycle markers.

### 17.2 Timestamp synchronization

On each presented video frame:

1. Read the media presentation time.
2. Binary-search the result timestamp array.
3. Select the nearest sample within half of the expected source-frame interval.
4. Clear measurements without a sufficiently close valid sample.
5. Update charts through a lightweight shared playhead state.

### 17.3 Overlay colors

- High confidence: cyan solid
- Limited confidence: amber dashed
- Missing/unavailable: gray marker or hidden line

Green, yellow, and red must not imply good or bad technique.

### 17.4 Charts

Provide:

- synchronized playhead;
- raw-versus-filtered toggle for internal/debug builds;
- confidence band;
- gaps for missing values;
- per-cycle overlay;
- mean and observed variation; and
- left/right comparison where supported.

### 17.5 Rendered export

The worker renders selected overlay layers at source timestamps, then uses
FFmpeg to encode H.264 MP4. Preserve source aspect ratio and audio. Record the
analysis and overlay configuration versions in export metadata.

## 18. Worker Pipeline

Implement stages as idempotent functions:

```text
probe_video
validate_technical_input
create_preview_proxy
sample_visual_quality
run_pose_inference
select_and_track_athlete
correct_identity
filter_pose_tracks
validate_view
find_usable_segment
detect_cycles
calculate_metrics
calculate_confidence
write_result_artifacts
generate_thumbnail
complete_analysis
```

Each stage:

- reads immutable inputs;
- writes to a stage-specific temporary key;
- atomically publishes successful output;
- records duration and version;
- can be retried without duplicating artifacts; and
- distinguishes retryable from terminal errors.

## 19. Versioning and Reproducibility

Each completed result records:

- application commit/version;
- pose adapter and model checksum;
- video normalization settings;
- filter implementation and parameters;
- metric versions;
- confidence configuration version;
- cycle-detector version; and
- validation configuration version.

Reprocessing a video creates a new analysis revision rather than overwriting the
old result.

## 20. Observability

### Operational metrics

- uploads created/completed/abandoned;
- queue depth and wait time;
- processing time by stage;
- worker CPU/GPU and memory;
- failure and retry rate;
- artifact size;
- rejection rate by reason; and
- overlay-rendering time.

### Quality metrics

- pose coverage by landmark;
- confidence distributions;
- identity-swap corrections;
- interpolation rate;
- usable-frame percentage;
- camera-stabilization success rate;
- cycle count and cycle confidence; and
- metric suppression rate.

Do not log raw video frames or full signed URLs.

## 21. Testing Strategy

### 21.1 Unit tests

- angle geometry and sign conventions;
- body normalization;
- metric confidence;
- missing-data propagation;
- gap interpolation limits;
- left/right assignment cost;
- cycle statistics;
- queue contract tests shared by the memory and Redis backends;
- duplicate delivery and expired execution-lease handling;
- API validation; and
- state transitions.

Use synthetic landmarks with known expected values.

### 21.2 Golden-video tests

Maintain a small, permission-cleared set covering:

- front, side, back, and auto view modes;
- 30 and 60 fps;
- different resolutions and codecs;
- athlete moving closer/farther;
- stable and moving cameras;
- glare, spray, shadows, and backlighting;
- wrist/arm crossings;
- partial occlusion;
- low-resolution athletes; and
- intentionally unsuitable videos.

Store expected validation outcome, approximate usable range, and manually
checked landmark/angle samples. Do not require exact floating-point equality
across model-runtime versions.

### 21.3 Model benchmark

Before committing to the baseline pose model:

1. Select representative frames from the golden videos.
2. Manually annotate shoulders, elbows, wrists, hips, and head reference points.
3. Compare candidate pose models using normalized keypoint error and coverage.
4. Separately measure error during arm crossings and occlusion.
5. Benchmark CPU inference time and memory.
6. Choose the model/profile that provides the best usable coverage, not merely
   the highest average confidence.

### 21.4 Metric validation

For each metric:

- compare against manual frame measurements;
- measure repeatability on the same clip;
- measure sensitivity to filtering;
- test camera-motion sensitivity;
- test scale-change sensitivity; and
- document conditions where it must be suppressed.

### 21.5 End-to-end tests

- upload to completed result;
- rejected clip with useful guidance;
- local restart with an interrupted in-memory job;
- the same analysis workflow using both queue backends;
- worker retry after interruption;
- synchronized video and overlay;
- overlay toggles;
- CSV/JSON consistency;
- rendered export; and
- reprocessing with a new configuration version.

## 22. Performance Targets

Initial engineering targets for a 20-second, 1080p, 30 fps video:

- upload initiation response: under 500 ms, excluding file transfer;
- status request: under 300 ms at p95;
- first validation result: under 30 seconds after queue start;
- complete CPU analysis: under 3 minutes at p95;
- interactive overlay response: within one displayed video frame;
- chart interactions: maintain 30 fps on a typical laptop; and
- overlay export: under 3 minutes at p95.

These targets are provisional and should be revised after the first benchmark.

## 23. Deployment Plan

### Local prototype

Docker Compose services:

- `web`
- `api` with the in-memory queue consumer and bounded local process executor
- `postgres`
- `minio`

Mount model files read-only and cache decoded temporary artifacts on an API
worker volume. Set `QUEUE_BACKEND=memory`.

An optional `production-like` Compose profile adds separate `worker` and
`redis` services and sets `QUEUE_BACKEND=redis`. This profile is for integration
testing of the deployment topology, not required for ordinary local use.

### Hosted MVP

- stateless web and API containers;
- autoscalable worker pool;
- managed PostgreSQL;
- managed Redis;
- Volcengine TOS with private buckets, CORS, encryption, and lifecycle rules;
- short-lived, operation-scoped TOS upload/download signatures;
- separate worker concurrency limits for inference and video rendering; and
- CPU-first deployment, with GPU workers only if benchmarks justify them.

## 24. Implementation Sequence

### Milestone 1 — Offline analysis spike

- Select 10–20 representative videos.
- Implement video probing and frame decoding.
- Benchmark pose candidates.
- Render a skeleton debug video.
- Confirm whether wrists, elbows, shoulders, hips, and head are usable.

Exit criterion: enough pose coverage to justify building the application.

### Milestone 2 — Metric engine

- Implement typed pose and metric schemas.
- Implement normalization, identity correction, and filtering.
- Implement side-view metrics first.
- Implement confidence and missing reasons.
- Export JSON/CSV.

Exit criterion: manually inspectable, reproducible measurements on golden clips.

### Milestone 3 — End-to-end product slice

- Build upload, job queue, worker, status, and results API.
- Build synchronized video/canvas overlay.
- Add side-view charts and rejection UI.
- Add rendered overlay export.

Exit criterion: one side-view clip can complete the full workflow.

### Milestone 4 — Front-view profile

- Implement view validation.
- Add shoulder tilt, lateral lean, head movement, and left/right trajectories.
- Add front-view comparison UI.

Exit criterion: supported front-view clips complete without showing side-only
metrics.

### Milestone 5 — Hardening

- Tune confidence and rejection thresholds.
- Add failure recovery, observability, and load tests.
- Test devices, codecs, and adverse conditions.
- Review outputs with coaches to select Phase 2 validation priorities.

## 25. Decisions Still Requiring Evidence

These are experiments, not blockers to starting:

1. Which 2D pose model performs best on real-water sprint kayak footage?
2. Is background stabilization reliable enough for screen-relative stability?
3. Can body-only signals consistently detect the agreed definition of a stroke?
4. What minimum athlete pixel size supports reliable wrist and elbow tracking?
5. Which smoothing filter best preserves fast paddle-cycle motion?
6. Should the MVP accept a moving camera, or reject it until stabilization is
   validated?
7. Which metrics remain useful when only one arm is visible?
8. What upload duration and processing target match real user behavior?

## 26. External Technical References

- [Volcengine TOS API overview](https://www.volcengine.com/docs/6349/74837?lang=zh)
- [TOS pre-signed access overview](https://www.volcengine.com/docs/6349/173812?lang=en)
- [TOS browser POST-form signing](https://www.volcengine.com/docs/6349/173814?lang=en)
- [TOS multipart UploadPart API](https://www.volcengine.com/docs/6349/74869?lang=en)
- [TOS Python upload SDK](https://www.volcengine.com/docs/6349/92800?lang=zh)
- [MediaPipe Pose Landmarker Python API](https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision/PoseLandmarker)
- [FFprobe documentation](https://ffmpeg.org/ffprobe.html)
- [FastAPI background-task guidance](https://fastapi.tiangolo.com/tutorial/background-tasks/)
- [HTML video frame callback](https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback)
