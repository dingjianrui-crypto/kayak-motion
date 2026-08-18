# Sprint Kayak Technique Analyzer — Product Requirements

## 1. Product Summary

The application helps sprint kayak athletes and coaches inspect technique from a video recorded on real water.

The user uploads a front-view, side-view, or back-view video, or selects Auto so
the system can infer the camera view from the detected skeleton. The system
detects the athlete's body landmarks frame by frame, derives view-appropriate
movement measurements, and presents the measurements through an annotated video
and charts.

Phase 1 is an observation and data-visualization tool. It does not judge technique or produce an overall quality score. The measurements collected in Phase 1 will be reviewed with coaches and used to determine which indicators are reliable and useful before scoring rules or machine-learning models are introduced.

## 2. Product Positioning

The first release is a coach-assist analysis tool, not an automatic judge and not a medical or injury-diagnosis product.

### Target users

- Sprint kayak coaches reviewing an athlete's technique
- Sprint kayak athletes reviewing their own training

### Supported environment

- Athlete paddling a real sprint kayak on water
- One athlete visible in the video
- Uploaded video recorded from the front, side, or back

### Out of scope for Phase 1

- Other paddle sports, including canoe, sea kayak, recreational kayak, and dragon boat
- Multi-athlete analysis
- Full 3D biomechanical reconstruction
- Automatic technique score or "correct/incorrect" judgement
- Coach-labelled training data or an ML quality model
- Injury prediction or medical advice
- Paddle and blade tracking
- Boat speed, unless a future calibrated or GPS data source is added
- Heart rate and power output, which require external sensors
- Sensor-derived cadence; video-derived stroke rate is the only cadence-like
  measurement in Phase 1
- Live, real-time feedback

## 3. User Flow

1. The user selects the camera view: **front**, **side**, **back**, or **auto**.
2. The user uploads a video.
3. The application validates the video and estimates whether it is suitable for analysis.
4. If the video is unsuitable, the application explains why and asks for a new video.
5. If the video is suitable, the application:
   - detects body landmarks for each frame;
   - tracks landmark confidence;
   - extracts movement measurements supported by that camera view;
   - identifies repeated stroke cycles where possible; and
   - generates visual results.
6. The user reviews:
   - the original video with a pose overlay;
   - movement charts over time;
   - left/right or stroke-to-stroke comparisons where measurable;
   - confidence and missing-data indicators; and
   - a downloadable measurement summary.

## 4. Video Capture Guidance

Before upload, the application should show recording guidance:

- Keep the entire athlete visible, including the head, shoulders, elbows, wrists, and hips.
- Use a stable camera where possible.
- Avoid strong backlighting, heavy glare, and severe water reflection.
- Avoid other people crossing in front of the athlete.
- Record at a frame rate sufficient to show rapid arm movement clearly; 60 fps is preferred, while 30 fps is the minimum target for the MVP.
- Capture enough continuous paddling to include at least 8 complete stroke cycles.
- Avoid excessive digital zoom and compression.

Because the kayak is moving, athlete size and perspective can change during the clip. Measurements should therefore be normalized using body proportions, such as shoulder width or torso length, where appropriate.

### Front-view guidance

- Position the camera close to the kayak's direction of travel.
- Keep the athlete near the center of the frame during the useful portion of the recording.
- Use the front view mainly for left/right symmetry and lateral movement.

### Back-view guidance

- Position the camera close to the kayak's direction of travel from behind.
- Keep the athlete near the center of the frame during the useful portion of the recording.
- Use the back view mainly for coronal-plane symmetry and lateral movement.

### Side-view guidance

- Record the kayak as close to perpendicular to the camera as practical.
- Use a wide enough frame to keep the athlete visible through the analysis zone.
- Use the side view mainly for joint angles, forward/backward lean, hand paths, and timing.

## 5. Analysis Pipeline

### 5.1 Video validation

Validate:

- supported video format;
- readable duration, resolution, and frame rate;
- one primary athlete is present;
- required body landmarks are sufficiently visible;
- the declared or inferred camera view is plausible;
- enough consecutive usable frames are available; and
- enough repeated motion is present for stroke-to-stroke comparison.

### 5.2 Two-dimensional pose estimation

Detect and track at least:

- head and neck;
- left and right shoulders;
- left and right elbows;
- left and right wrists;
- left and right hips.

Retain the model confidence for every landmark in every frame. Smooth noisy landmark tracks without hiding long gaps or low-confidence detections.

### 5.3 Stroke-cycle estimation

For Phase 1, estimate repeated stroke cycles from body motion, primarily wrist, elbow, and shoulder trajectories. The application may show approximate cycle boundaries but must not claim precise catch, drive, exit, or recovery phases unless validation demonstrates that body-only tracking is reliable enough.

Paddle tracking may later be added as an independent module to improve phase detection and enable blade-specific measurements.

### 5.4 Measurement extraction

Only calculate a measurement when the required landmarks are sufficiently visible and the selected view supports it.

Phase 1 must not display a metric merely because it is desirable. Every displayed
metric must be derived from the uploaded video, have a documented calculation,
and expose its confidence. Metrics requiring GPS, wearables, instrumented
paddles, or other external sensors must not appear in the Phase 1 interface.

#### Side-view candidate measurements

- elbow angle over time;
- shoulder–elbow–wrist trajectory;
- wrist/hand path normalized to body size;
- hand height relative to shoulder and torso;
- torso forward/backward lean;
- head movement and stability;
- range of motion;
- approximate stroke rate;
- stroke-to-stroke timing consistency;
- motion smoothness.

#### Front-view candidate measurements

- left/right shoulder height difference;
- lateral head movement and stability;
- torso lateral lean;
- left/right elbow and wrist trajectories;
- left/right range-of-motion comparison;
- approximate stroke rate;
- stroke-to-stroke timing consistency;
- movement symmetry and repeatability.

Torso axial rotation should not be reported as an exact angle in Phase 1 because it is not reliably observable from all supported monocular views.

## 6. Results and Visualization

The Phase 1 results page should include:

### Annotated video

- pose skeleton overlay;
- optional landmark labels;
- color indication for low-confidence landmarks;
- current timestamp and approximate stroke-cycle number;
- ability to pause, scrub, and inspect individual frames.

### Time-series charts

- selected joint angles;
- normalized wrist, elbow, shoulder, head, and torso trajectories;
- stroke-cycle boundaries where available;
- confidence over time;
- visible gaps where measurements were suppressed.

### Comparison views

- stroke-to-stroke overlays;
- average motion curve with observed variation;
- left/right comparison for front-view metrics;
- summary statistics such as mean, range, and variability.

### Data export

Provide a machine-readable export, such as CSV or JSON, containing:

- timestamps and frame numbers;
- normalized landmark coordinates;
- landmark confidence;
- derived measurements;
- approximate stroke-cycle identifiers;
- camera-view type; and
- reasons for missing or rejected measurements.

The interface must distinguish measured data from estimates and must not present low-confidence values as reliable observations.

## 7. Confidence and Rejection Logic

Confidence must be available at three levels:

1. **Landmark confidence:** confidence for each detected joint in each frame.
2. **Measurement confidence:** derived from the confidence and continuity of all landmarks required by a measurement.
3. **Clip suitability:** an overall assessment of whether the video contains enough usable data.

### Measurement suppression

Suppress a measurement when:

- a required landmark is below the configured confidence threshold;
- a required landmark is missing for too many nearby frames;
- occlusion causes an implausible position jump;
- the selected camera view does not support the measurement; or
- perspective or athlete scale changes make the value unreliable.

Do not silently replace suppressed values. Show a gap and a short reason.

### Full-video rejection

Reject the video when:

- the athlete or key joints are outside the frame for most of the clip;
- pose detection is unreliable for a substantial portion of the useful segment;
- the video has insufficient resolution or frame rate;
- there are too few complete stroke cycles;
- the camera moves or shakes too much for stable analysis;
- the athlete is too small in the frame;
- severe glare, obstruction, or blur prevents tracking; or
- the selected view does not match the video closely enough.

The rejection result must identify the main problem and provide specific recording guidance.

Exact confidence thresholds should be configurable and established through prototype testing rather than fixed in this PRD.

## 8. Phase 1 Functional Requirements

- Upload a front-view, side-view, or back-view sprint kayak video, with Auto
  available when the user wants the app to infer the view.
- Validate the input and provide actionable rejection reasons.
- Process the video asynchronously and show processing status.
- Detect and track the required 2D body landmarks.
- Calculate only view-supported measurements.
- Estimate repeated stroke cycles from body motion where confidence permits.
- Render annotated video playback.
- Render synchronized movement and confidence charts.
- Support stroke-to-stroke and applicable left/right comparisons.
- Export the extracted data and metadata.
- Preserve missing and rejected measurements explicitly.

## 9. Technical Architecture

### Frontend

- capture guidance and view selection;
- video upload and processing status;
- suitability and rejection feedback;
- annotated video player;
- synchronized charts and comparisons;
- data export.

### Backend

- video validation and frame extraction;
- 2D pose estimation and tracking;
- landmark smoothing and normalization;
- body-motion-based stroke-cycle estimation;
- view-specific measurement calculation;
- confidence and rejection engine;
- annotated-video and export generation.

### Optional future paddle module

- paddle-shaft detection;
- blade detection;
- paddle trajectory;
- blade entry and exit events;
- improved stroke-phase segmentation.

The paddle module should have a separate interface so it can be developed and evaluated without blocking body-motion analysis.

## 10. Development Plan

### Phase 1 — Measurement prototype

- Support sprint kayak on real water.
- Support front, side, and back views through separate measurement profiles, and
  support Auto mode through conservative view inference.
- Extract and visualize 2D pose and movement data.
- Implement confidence, suppression, and video rejection.
- Export raw and derived data.
- Review outputs with athletes and coaches to identify useful indicators.

### Phase 2 — Metric validation

- Test repeatability across videos, athletes, devices, distances, and lighting.
- Compare system measurements with manual or expert measurements.
- Determine which front- and side-view indicators are sufficiently reliable.
- Improve stroke-cycle and phase detection.
- Evaluate the optional paddle-tracking module.

### Phase 3 — Coach rubric and labelled dataset

- Define technique criteria with sprint kayak coaches.
- Have multiple coaches independently label the same clips.
- Measure agreement between coaches.
- Establish phase-specific metric ranges and score weights only for validated indicators.

### Phase 4 — Explainable scoring

- Produce per-metric and per-phase assessments.
- Show evidence and confidence for each assessment.
- Prioritize a small number of actionable observations.
- Introduce an overall score only if it is validated and useful.

### Phase 5 — Personal progress tracking

- Compare an athlete with their previous sessions.
- Track trends by metric and camera view.
- Separate meaningful change from measurement variability.

## 11. Phase 1 Success Criteria

The prototype is successful when:

- it can reliably process representative front- and side-view sprint kayak videos;
- unsuitable clips are rejected with useful explanations;
- low-confidence data is visibly suppressed rather than presented as fact;
- video overlays and charts remain synchronized;
- exported measurements reproduce what is shown in the interface;
- repeated processing of the same clip produces stable results; and
- coaches can use the visualized data to identify which measurements deserve formal validation.

Numerical accuracy, coverage, rejection-rate, and processing-time targets will be set after assembling a representative prototype test set.

## 12. Key Risks

- Arms, wrists, and torso may be occluded by the athlete, kayak, spray, or paddle.
- Water glare, background motion, and reflections may confuse pose detection.
- A moving kayak causes changes in athlete scale and perspective.
- Front, side, and back views expose different information and cannot share every metric.
- Body-only signals may not locate exact stroke phases.
- Pose smoothing may remove real rapid movement or create misleading curves.
- Different cameras, frame rates, zoom levels, and compression can reduce comparability.
- An attractive visualization may appear more precise than the underlying measurements; confidence and missing-data presentation are therefore essential.
