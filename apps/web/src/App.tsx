import { useEffect, useMemo, useRef, useState } from "react";
import {
  completeUpload,
  createAnalysis,
  createOverlayExport,
  getAnalysis,
  getMetrics,
  getOverlayExport,
  getPose,
  uploadVideo,
} from "./api";
import type {
  Analysis,
  AnalysisStatus,
  MetricFrame,
  MetricResult,
  MetricValue,
  OverlayExport,
  PoseFrame,
  PoseResult,
  ViewType,
} from "./types";

const TERMINAL_STATUSES = new Set<AnalysisStatus>([
  "COMPLETED",
  "REJECTED",
  "FAILED",
  "INTERRUPTED",
]);

type AppStep = "SELECT" | "UPLOADING" | "PROCESSING" | "RESULT";

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [view, setView] = useState<ViewType>("SIDE");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [poseResult, setPoseResult] = useState<PoseResult | null>(null);
  const [metricResult, setMetricResult] = useState<MetricResult | null>(null);
  const [analysisId, setAnalysisId] = useState<string | null>(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [step, setStep] = useState<AppStep>("SELECT");
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!analysisId || step !== "PROCESSING") return;
    let active = true;

    const poll = async () => {
      try {
        const next = await getAnalysis(analysisId);
        if (!active) return;
        setAnalysis(next);
        if (TERMINAL_STATUSES.has(next.status)) {
          setStep("RESULT");
          if (next.capabilities.includes("POSE_LANDMARKS")) {
            void getPose(next.id)
              .then(setPoseResult)
              .catch((poseError) => setError(asMessage(poseError)));
          }
          if (
            next.capabilities.includes("FRONT_METRICS") ||
            next.capabilities.includes("SIDE_METRICS")
          ) {
            void getMetrics(next.id)
              .then(setMetricResult)
              .catch((metricError) => setError(asMessage(metricError)));
          }
        }
      } catch (pollError) {
        if (active) setError(asMessage(pollError));
      }
    };

    void poll();
    const timer = window.setInterval(() => void poll(), 900);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [analysisId, step]);

  const previewUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  const startAnalysis = async () => {
    if (!file) return;
    setError(null);
    setStep("UPLOADING");
    setUploadProgress(0);
    try {
      const created = await createAnalysis(file, view);
      setAnalysisId(created.analysis_id);
      await uploadVideo(file, created.upload_plan, setUploadProgress);
      const queued = await completeUpload(created.analysis_id);
      setAnalysis(queued);
      setStep("PROCESSING");
    } catch (startError) {
      setError(asMessage(startError));
      setStep("SELECT");
    }
  };

  const reset = () => {
    setFile(null);
    setAnalysis(null);
    setPoseResult(null);
    setMetricResult(null);
    setAnalysisId(null);
    setUploadProgress(0);
    setError(null);
    setStep("SELECT");
    if (fileInput.current) fileInput.current.value = "";
  };

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Kayak Motion Lab home">
          <span className="brand-mark">K</span>
          <span>
            <strong>Kayak Motion Lab</strong>
            <small>Measurement before judgement</small>
          </span>
        </a>
        <div className="prototype-pill">Phase 1 · Movement measurement</div>
      </header>

      <section className="workflow" aria-label="Analysis progress">
        <WorkflowStep number="1" label="Video" active={step === "SELECT"} complete={step !== "SELECT"} />
        <WorkflowLine complete={step !== "SELECT"} />
        <WorkflowStep
          number="2"
          label="Upload"
          active={step === "UPLOADING"}
          complete={step === "PROCESSING" || step === "RESULT"}
        />
        <WorkflowLine complete={step === "PROCESSING" || step === "RESULT"} />
        <WorkflowStep
          number="3"
          label="Validate"
          active={step === "PROCESSING"}
          complete={step === "RESULT"}
        />
        <WorkflowLine complete={step === "RESULT"} />
        <WorkflowStep number="4" label="Result" active={step === "RESULT"} complete={false} />
      </section>

      {error && <div className="error-banner">{error}</div>}

      {step === "SELECT" && (
        <UploadPanel
          file={file}
          fileInput={fileInput}
          view={view}
          setFile={setFile}
          setView={setView}
          startAnalysis={() => void startAnalysis()}
        />
      )}

      {step === "UPLOADING" && (
        <ProgressPanel
          eyebrow="Uploading locally"
          title={file?.name ?? "Video"}
          detail="The video is written to the local object-storage adapter."
          percent={uploadProgress}
        />
      )}

      {step === "PROCESSING" && (
        <ProgressPanel
          eyebrow="Technical validation"
          title={analysis?.status_message ?? "Preparing analysis"}
          detail="FFprobe is checking duration, frame rate, resolution, codec, and readability."
          percent={analysis?.progress_percent ?? 10}
        />
      )}

      {step === "RESULT" && analysis && (
        <ResultPanel
          analysis={analysis}
          metricResult={metricResult}
          poseResult={poseResult}
          previewUrl={previewUrl}
          onReset={reset}
        />
      )}
    </main>
  );
}

interface UploadPanelProps {
  file: File | null;
  fileInput: React.RefObject<HTMLInputElement | null>;
  view: ViewType;
  setFile: (file: File | null) => void;
  setView: (view: ViewType) => void;
  startAnalysis: () => void;
}

function UploadPanel({
  file,
  fileInput,
  view,
  setFile,
  setView,
  startAnalysis,
}: UploadPanelProps) {
  return (
    <section className="card upload-layout">
      <div className="upload-copy">
        <p className="eyebrow">Sprint kayak · Real water</p>
        <h1>Inspect the video before measuring movement.</h1>
        <p className="lede">
          Upload a continuous front- or side-view recording. The app validates the
          source, tracks body landmarks, and displays only measurements supported by
          the selected camera view.
        </p>

        <div className="view-picker">
          <span className="field-label">Camera view</span>
          <div className="segmented">
            {(["SIDE", "FRONT"] as const).map((option) => (
              <button
                className={view === option ? "selected" : ""}
                key={option}
                onClick={() => setView(option)}
                type="button"
              >
                {option === "SIDE" ? "Side view" : "Front view"}
              </button>
            ))}
          </div>
        </div>

        <ul className="capture-list">
          <li>Keep head, shoulders, elbows, wrists, and hips visible.</li>
          <li>Use 30 fps minimum; 60 fps is preferred.</li>
          <li>Capture at least eight continuous strokes.</li>
        </ul>
      </div>

      <div className="drop-zone" onClick={() => fileInput.current?.click()}>
        <input
          ref={fileInput}
          type="file"
          accept="video/mp4,video/quicktime,.mp4,.mov"
          onChange={(event) => setFile(event.target.files?.[0] ?? null)}
        />
        <span className="upload-icon">↑</span>
        {file ? (
          <>
            <strong>{file.name}</strong>
            <span>{formatBytes(file.size)}</span>
          </>
        ) : (
          <>
            <strong>Choose an MP4 or MOV</strong>
            <span>Up to 500 MB · 5–60 seconds</span>
          </>
        )}
        <button
          className="primary-button"
          type="button"
          disabled={!file}
          onClick={(event) => {
            event.stopPropagation();
            startAnalysis();
          }}
        >
          Validate video
        </button>
      </div>
    </section>
  );
}

function ProgressPanel({
  eyebrow,
  title,
  detail,
  percent,
}: {
  eyebrow: string;
  title: string;
  detail: string;
  percent: number;
}) {
  return (
    <section className="card progress-card">
      <div className="orbital-loader"><span /></div>
      <p className="eyebrow">{eyebrow}</p>
      <h1>{title}</h1>
      <p className="lede">{detail}</p>
      <div className="progress-track">
        <span style={{ width: `${Math.max(3, percent)}%` }} />
      </div>
      <strong className="progress-number">{percent}%</strong>
    </section>
  );
}

function ResultPanel({
  analysis,
  metricResult,
  poseResult,
  previewUrl,
  onReset,
}: {
  analysis: Analysis;
  metricResult: MetricResult | null;
  poseResult: PoseResult | null;
  previewUrl: string | null;
  onReset: () => void;
}) {
  const accepted = analysis.status === "COMPLETED";
  const [overlayExport, setOverlayExport] = useState<OverlayExport | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  useEffect(() => {
    if (
      !overlayExport ||
      overlayExport.status === "COMPLETED" ||
      overlayExport.status === "FAILED"
    ) {
      return;
    }
    let active = true;
    const timer = window.setInterval(() => {
      void getOverlayExport(analysis.id, overlayExport.id)
        .then((next) => {
          if (active) setOverlayExport(next);
        })
        .catch((error) => {
          if (active) setExportError(asMessage(error));
        });
    }, 1000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [analysis.id, overlayExport]);

  const startExport = async () => {
    setExportError(null);
    try {
      setOverlayExport(await createOverlayExport(analysis.id));
    } catch (error) {
      setExportError(asMessage(error));
    }
  };

  return (
    <section className="result-layout">
      <div className="card video-card">
        <div className="video-heading">
          <div>
            <p className="eyebrow">{analysis.declared_view.toLowerCase()}-view source</p>
            <h2>{analysis.filename}</h2>
          </div>
          <span className={`status-chip ${accepted ? "accepted" : "rejected"}`}>
            {analysis.validation_outcome?.replaceAll("_", " ") ?? analysis.status}
          </span>
        </div>
        {previewUrl && (
          <PoseVideo
            canExport={analysis.capabilities.includes("POSE_LANDMARKS")}
            declaredView={analysis.declared_view}
            metricSummary={analysis.metric_summary}
            metricResult={metricResult}
            onExport={() => void startExport()}
            overlayExport={overlayExport}
            poseResult={poseResult}
            source={previewUrl}
          />
        )}
        <p className="video-note">
          Cyan landmarks are high confidence; amber landmarks are limited confidence.
          Frames without reliable landmarks remain unannotated. Export preserves the
          original resolution and re-encodes the MP4.
        </p>
        {exportError && <p className="inline-error">{exportError}</p>}
        {overlayExport?.status === "FAILED" && (
          <p className="inline-error">
            Export failed. You can retry without re-running the analysis.
          </p>
        )}
      </div>

      <aside className="card result-summary">
        <p className="eyebrow">Validation result</p>
        <h1>{accepted ? "Source accepted" : "New recording needed"}</h1>
        <p className="lede">{analysis.status_message}</p>

        {analysis.video_metadata && (
          <dl className="metadata-grid">
            <Metric label="Duration" value={`${analysis.video_metadata.duration_seconds.toFixed(1)}s`} />
            <Metric label="Frame rate" value={`${analysis.video_metadata.frame_rate.toFixed(1)} fps`} />
            <Metric label="Resolution" value={`${analysis.video_metadata.width}×${analysis.video_metadata.height}`} />
            <Metric label="Codec" value={analysis.video_metadata.codec ?? "Unknown"} />
          </dl>
        )}

        {analysis.pose_summary && (
          <dl className="metadata-grid pose-grid">
            <Metric
              label="Pose coverage"
              value={`${Math.round(analysis.pose_summary.pose_coverage * 100)}%`}
            />
            <Metric
              label="Mean confidence"
              value={`${Math.round(analysis.pose_summary.mean_confidence * 100)}%`}
            />
            <Metric
              label="Tracked frames"
              value={`${analysis.pose_summary.frames_with_pose}/${analysis.pose_summary.frame_count}`}
            />
            <Metric
              label="Pose model"
              value={`MediaPipe ${analysis.pose_summary.model_version}`}
            />
          </dl>
        )}

        <div className="issue-list">
          {analysis.validation_issues.map((issue) => (
            <article key={issue.code}>
              <span
                className={
                  issue.code === "POSE_TRACKING_INTERMITTENT" ||
                  issue.code === "RESOLUTION_BELOW_TARGET"
                    ? "info-dot"
                    : "warning-dot"
                }
              />
              <div>
                <strong>{humanize(issue.code)}</strong>
                <p>{issue.message}</p>
                {issue.guidance && <small>{issue.guidance}</small>}
              </div>
            </article>
          ))}
        </div>

        <button className="secondary-button" type="button" onClick={onReset}>
          Analyze another video
        </button>
      </aside>
    </section>
  );
}

const SKELETON_CONNECTIONS: [string, string][] = [
  ["LEFT_EAR", "LEFT_SHOULDER"],
  ["RIGHT_EAR", "RIGHT_SHOULDER"],
  ["LEFT_SHOULDER", "RIGHT_SHOULDER"],
  ["LEFT_SHOULDER", "LEFT_ELBOW"],
  ["LEFT_ELBOW", "LEFT_WRIST"],
  ["RIGHT_SHOULDER", "RIGHT_ELBOW"],
  ["RIGHT_ELBOW", "RIGHT_WRIST"],
  ["LEFT_SHOULDER", "LEFT_HIP"],
  ["RIGHT_SHOULDER", "RIGHT_HIP"],
  ["LEFT_HIP", "RIGHT_HIP"],
  ["LEFT_HIP", "LEFT_KNEE"],
  ["RIGHT_HIP", "RIGHT_KNEE"],
];

interface CanvasPoint {
  x: number;
  y: number;
  confidence: number;
}

function PoseVideo({
  source,
  poseResult,
  metricResult,
  metricSummary,
  declaredView,
  canExport,
  overlayExport,
  onExport,
}: {
  source: string;
  poseResult: PoseResult | null;
  metricResult: MetricResult | null;
  metricSummary: Record<string, MetricValue> | null;
  declaredView: ViewType;
  canExport: boolean;
  overlayExport: OverlayExport | null;
  onExport: () => void;
}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [showFinalStatistics, setShowFinalStatistics] = useState(false);
  const [currentConfidence, setCurrentConfidence] = useState<number | null>(null);
  const [currentMetrics, setCurrentMetrics] = useState<MetricFrame | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    let stopped = false;
    let fallbackTimer = 0;

    const draw = () => {
      if (stopped) return;
      const context = canvas.getContext("2d");
      if (!context) return;
      const ratio = window.devicePixelRatio || 1;
      const displayWidth = video.clientWidth;
      const displayHeight = video.clientHeight;
      if (
        canvas.width !== Math.round(displayWidth * ratio) ||
        canvas.height !== Math.round(displayHeight * ratio)
      ) {
        canvas.width = Math.round(displayWidth * ratio);
        canvas.height = Math.round(displayHeight * ratio);
      }
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, displayWidth, displayHeight);

      const frame = poseResult
        ? nearestFrame(poseResult.frames, video.currentTime * 1000)
        : null;
      const metricFrame = metricResult
        ? nearestMetricFrame(metricResult.frames, video.currentTime * 1000)
        : null;
      setCurrentMetrics(metricFrame);
      if (!frame || !showSkeleton || !video.videoWidth || !video.videoHeight) {
        setCurrentConfidence(frame?.person_confidence ?? null);
        return;
      }
      setCurrentConfidence(frame.person_confidence);

      const videoRatio = video.videoWidth / video.videoHeight;
      const boxRatio = displayWidth / displayHeight;
      const drawWidth = boxRatio > videoRatio ? displayHeight * videoRatio : displayWidth;
      const drawHeight = boxRatio > videoRatio ? displayHeight : displayWidth / videoRatio;
      const offsetX = (displayWidth - drawWidth) / 2;
      const offsetY = (displayHeight - drawHeight) / 2;
      const points = new Map(
        frame.landmarks.map((landmark) => [
          landmark.name,
          {
            x: offsetX + landmark.x * drawWidth,
            y: offsetY + landmark.y * drawHeight,
            confidence: landmark.confidence,
          },
        ]),
      );

      context.lineCap = "round";
      context.lineJoin = "round";
      for (const [from, to] of SKELETON_CONNECTIONS) {
        const start = points.get(from);
        const end = points.get(to);
        if (!start || !end || Math.min(start.confidence, end.confidence) < 0.55) continue;
        const confidence = Math.min(start.confidence, end.confidence);
        context.strokeStyle = confidence >= 0.75 ? "#4be2be" : "#dfa65d";
        context.lineWidth = 3;
        context.beginPath();
        context.moveTo(start.x, start.y);
        context.lineTo(end.x, end.y);
        context.stroke();
      }

      for (const point of points.values()) {
        if (point.confidence < 0.55) continue;
        context.fillStyle = point.confidence >= 0.75 ? "#65f2d0" : "#f0b96d";
        context.strokeStyle = "rgba(4, 15, 13, 0.8)";
        context.lineWidth = 2;
        context.beginPath();
        context.arc(point.x, point.y, 5, 0, Math.PI * 2);
        context.fill();
        context.stroke();
      }
      if (metricFrame) {
        drawAngleAnnotations(context, points, metricFrame.metrics, declaredView);
      }
    };

    const videoWithCallback = video as HTMLVideoElement & {
      requestVideoFrameCallback?: (callback: () => void) => number;
    };
    const loop = () => {
      draw();
      if (videoWithCallback.requestVideoFrameCallback) {
        videoWithCallback.requestVideoFrameCallback(loop);
      }
    };
    if (videoWithCallback.requestVideoFrameCallback) {
      videoWithCallback.requestVideoFrameCallback(loop);
    } else {
      fallbackTimer = window.setInterval(draw, 33);
    }
    window.addEventListener("resize", draw);
    return () => {
      stopped = true;
      window.clearInterval(fallbackTimer);
      window.removeEventListener("resize", draw);
    };
  }, [metricResult, poseResult, showSkeleton]);

  return (
    <>
      <div className="video-stage">
        <video
          ref={videoRef}
          controls
          src={source}
          onEnded={() => setShowFinalStatistics(true)}
          onPlay={() => setShowFinalStatistics(false)}
          onSeeking={() => setShowFinalStatistics(false)}
        />
        <canvas ref={canvasRef} />
        {metricResult || metricSummary ? (
          declaredView === "FRONT" ? (
            <FrontMetricStrip
              current={currentMetrics}
              summary={metricResult?.summary ?? metricSummary ?? {}}
            />
          ) : (
            <SideMetricStrip
              current={currentMetrics}
              summary={metricResult?.summary ?? metricSummary ?? {}}
            />
          )
        ) : currentConfidence !== null ? (
          <span className="frame-confidence">
            Pose confidence {Math.round(currentConfidence * 100)}%
          </span>
        ) : null}
        {showFinalStatistics && (
          <MetricStatistics
            overlay
            profile={declaredView}
            summary={metricResult?.summary ?? metricSummary ?? {}}
          />
        )}
      </div>
      <div className="overlay-controls">
        <button
          type="button"
          className={showSkeleton ? "enabled" : ""}
          onClick={() => setShowSkeleton((current) => !current)}
        >
          Skeleton overlay
        </button>
        <div className="overlay-meta">
          <span>
            {poseResult ? `${poseResult.frames.length} tracked frames` : "Loading landmarks…"}
          </span>
          {overlayExport?.status === "COMPLETED" && overlayExport.download_url ? (
            <a
              className="export-button ready compact"
              href={overlayExport.download_url}
              download
            >
              Export
            </a>
          ) : (
            <button
              className="export-button compact"
              type="button"
              disabled={
                !canExport ||
                (overlayExport !== null && overlayExport.status !== "FAILED")
              }
              onClick={onExport}
            >
              Export
            </button>
          )}
          {overlayExport &&
            overlayExport.status !== "COMPLETED" &&
            overlayExport.status !== "FAILED" && (
              <span className="export-progress">{overlayExport.progress_percent}%</span>
            )}
        </div>
      </div>
    </>
  );
}

function drawAngleAnnotations(
  context: CanvasRenderingContext2D,
  points: Map<string, CanvasPoint>,
  metrics: Record<string, MetricValue>,
  profile: ViewType,
) {
  if (profile === "SIDE") {
    drawJointAngle(
      context,
      points.get("LEFT_SHOULDER"),
      points.get("LEFT_ELBOW"),
      points.get("LEFT_WRIST"),
      metrics.LEFT_ELBOW_ANGLE,
      "L elbow",
    );
    drawJointAngle(
      context,
      points.get("RIGHT_SHOULDER"),
      points.get("RIGHT_ELBOW"),
      points.get("RIGHT_WRIST"),
      metrics.RIGHT_ELBOW_ANGLE,
      "R elbow",
    );
    drawTorsoAngle(context, points, metrics.TORSO_LEAN, false);
    return;
  }
  drawShoulderAngle(context, points, metrics.SHOULDER_TILT);
  drawTorsoAngle(context, points, metrics.TORSO_LATERAL_LEAN, true);
}

function drawJointAngle(
  context: CanvasRenderingContext2D,
  first: CanvasPoint | undefined,
  vertex: CanvasPoint | undefined,
  third: CanvasPoint | undefined,
  metric: MetricValue | undefined,
  label: string,
) {
  if (!first || !vertex || !third || !metricVisible(metric)) return;
  const start = Math.atan2(first.y - vertex.y, first.x - vertex.x);
  const end = Math.atan2(third.y - vertex.y, third.x - vertex.x);
  drawArcLabel(context, vertex, start, end, `${label} ${metric.value!.toFixed(1)}°`);
}

function drawShoulderAngle(
  context: CanvasRenderingContext2D,
  points: Map<string, CanvasPoint>,
  metric: MetricValue | undefined,
) {
  const left = points.get("LEFT_SHOULDER");
  const right = points.get("RIGHT_SHOULDER");
  if (!left || !right || !metricVisible(metric)) return;
  const center = { x: (left.x + right.x) / 2, y: (left.y + right.y) / 2 };
  const direction = Math.atan2(right.y - left.y, right.x - left.x);
  drawReferenceRay(context, center, 0, 30);
  drawArcLabel(
    context,
    center,
    0,
    direction,
    `Shoulder ${signedAngle(metric.value!)}°`,
    22,
  );
}

function drawTorsoAngle(
  context: CanvasRenderingContext2D,
  points: Map<string, CanvasPoint>,
  metric: MetricValue | undefined,
  useCenters: boolean,
) {
  if (!metricVisible(metric)) return;
  let shoulder: CanvasPoint | undefined;
  let hip: CanvasPoint | undefined;
  if (useCenters) {
    const leftShoulder = points.get("LEFT_SHOULDER");
    const rightShoulder = points.get("RIGHT_SHOULDER");
    const leftHip = points.get("LEFT_HIP");
    const rightHip = points.get("RIGHT_HIP");
    if (!leftShoulder || !rightShoulder || !leftHip || !rightHip) return;
    shoulder = {
      x: (leftShoulder.x + rightShoulder.x) / 2,
      y: (leftShoulder.y + rightShoulder.y) / 2,
      confidence: Math.min(leftShoulder.confidence, rightShoulder.confidence),
    };
    hip = {
      x: (leftHip.x + rightHip.x) / 2,
      y: (leftHip.y + rightHip.y) / 2,
      confidence: Math.min(leftHip.confidence, rightHip.confidence),
    };
  } else {
    const candidates = (["LEFT", "RIGHT"] as const)
      .map((side) => ({
        shoulder: points.get(`${side}_SHOULDER`),
        hip: points.get(`${side}_HIP`),
      }))
      .filter(
        (pair): pair is { shoulder: CanvasPoint; hip: CanvasPoint } =>
          Boolean(pair.shoulder && pair.hip),
      )
      .sort(
        (a, b) =>
          Math.min(b.shoulder.confidence, b.hip.confidence) -
          Math.min(a.shoulder.confidence, a.hip.confidence),
      );
    shoulder = candidates[0]?.shoulder;
    hip = candidates[0]?.hip;
  }
  if (!shoulder || !hip) return;
  const vertical = -Math.PI / 2;
  const torsoDirection = Math.atan2(shoulder.y - hip.y, shoulder.x - hip.x);
  drawReferenceRay(context, hip, vertical, 42);
  drawArcLabel(
    context,
    hip,
    vertical,
    torsoDirection,
    `Torso ${signedAngle(metric.value!)}°`,
    26,
  );
}

function drawArcLabel(
  context: CanvasRenderingContext2D,
  vertex: { x: number; y: number },
  start: number,
  end: number,
  text: string,
  radius = 24,
) {
  let delta = end - start;
  while (delta > Math.PI) delta -= Math.PI * 2;
  while (delta < -Math.PI) delta += Math.PI * 2;
  context.save();
  context.strokeStyle = "#8edcff";
  context.lineWidth = 2;
  context.beginPath();
  context.arc(vertex.x, vertex.y, radius, start, start + delta, delta < 0);
  context.stroke();
  const middle = start + delta / 2;
  const labelX = vertex.x + Math.cos(middle) * (radius + 18);
  const labelY = vertex.y + Math.sin(middle) * (radius + 18);
  drawCanvasBadge(context, labelX, labelY, text);
  context.restore();
}

function drawReferenceRay(
  context: CanvasRenderingContext2D,
  origin: { x: number; y: number },
  angle: number,
  length: number,
) {
  context.save();
  context.setLineDash([4, 4]);
  context.strokeStyle = "rgba(142, 220, 255, 0.8)";
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(origin.x, origin.y);
  context.lineTo(
    origin.x + Math.cos(angle) * length,
    origin.y + Math.sin(angle) * length,
  );
  context.stroke();
  context.restore();
}

function drawCanvasBadge(
  context: CanvasRenderingContext2D,
  centerX: number,
  centerY: number,
  text: string,
) {
  context.save();
  context.font = '600 11px "Manrope", sans-serif';
  const width = context.measureText(text).width + 12;
  const x = centerX - width / 2;
  const y = centerY - 10;
  context.fillStyle = "rgba(4, 18, 21, 0.88)";
  context.fillRect(x, y, width, 20);
  context.strokeStyle = "rgba(142, 220, 255, 0.65)";
  context.strokeRect(x, y, width, 20);
  context.fillStyle = "#bcecff";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(text, centerX, centerY);
  context.restore();
}

function metricVisible(metric: MetricValue | undefined): metric is MetricValue {
  return Boolean(metric && metric.value !== null && metric.confidence >= 0.55);
}

function signedAngle(value: number): string {
  return `${value > 0 ? "+" : ""}${value.toFixed(1)}`;
}

function SideMetricStrip({
  current,
  summary,
}: {
  current: MetricFrame | null;
  summary: Record<string, MetricValue>;
}) {
  const rate = summary.APPROX_STROKE_RATE;
  const leftElbow = current?.metrics.LEFT_ELBOW_ANGLE;
  const rightElbow = current?.metrics.RIGHT_ELBOW_ANGLE;
  const lean = current?.metrics.TORSO_LEAN;
  const confidence = current?.metrics.POSE_CONFIDENCE;
  return (
    <div className="front-metric-strip">
      <OverlayMetric
        label="Approx. stroke"
        value={formatMetric(rate, "spm")}
        confidence={rate?.confidence ?? 0}
      />
      <OverlayMetric
        label="Left elbow"
        value={formatMetric(leftElbow, "°")}
        confidence={leftElbow?.confidence ?? 0}
      />
      <OverlayMetric
        label="Right elbow"
        value={formatMetric(rightElbow, "°")}
        confidence={rightElbow?.confidence ?? 0}
      />
      <OverlayMetric
        label="Torso lean"
        value={formatMetric(lean, "°", true)}
        confidence={lean?.confidence ?? 0}
      />
      <OverlayMetric
        label="Confidence"
        value={formatMetric(confidence, "%", false, 0)}
        confidence={confidence?.confidence ?? 0}
      />
    </div>
  );
}

function FrontMetricStrip({
  current,
  summary,
}: {
  current: MetricFrame | null;
  summary: Record<string, MetricValue>;
}) {
  const rate = summary.APPROX_STROKE_RATE;
  const shoulder = current?.metrics.SHOULDER_TILT;
  const lean = current?.metrics.TORSO_LATERAL_LEAN;
  const head = current?.metrics.HEAD_OFFSET;
  const confidence = current?.metrics.POSE_CONFIDENCE;
  return (
    <div className="front-metric-strip">
      <OverlayMetric
        label="Approx. stroke"
        value={formatMetric(rate, "spm")}
        confidence={rate?.confidence ?? 0}
      />
      <OverlayMetric
        label="Shoulder tilt"
        value={formatMetric(shoulder, "°", true)}
        confidence={shoulder?.confidence ?? 0}
      />
      <OverlayMetric
        label="Torso lean"
        value={formatMetric(lean, "°", true)}
        confidence={lean?.confidence ?? 0}
      />
      <OverlayMetric
        label="Head offset"
        value={formatMetric(head, " SW", true, 2)}
        confidence={head?.confidence ?? 0}
      />
      <OverlayMetric
        label="Confidence"
        value={formatMetric(confidence, "%", false, 0)}
        confidence={confidence?.confidence ?? 0}
      />
    </div>
  );
}

function MetricStatistics({
  profile,
  summary,
  overlay = false,
}: {
  profile: ViewType;
  summary: Record<string, MetricValue>;
  overlay?: boolean;
}) {
  const definitions =
    profile === "SIDE"
      ? [
          ["LEFT_ELBOW_ANGLE", "Left elbow", "°"],
          ["RIGHT_ELBOW_ANGLE", "Right elbow", "°"],
          ["TORSO_LEAN", "Torso lean", "°"],
        ]
      : [
          ["SHOULDER_TILT", "Shoulder tilt", "°"],
          ["TORSO_LATERAL_LEAN", "Torso lean", "°"],
          ["HEAD_OFFSET", "Head offset", " SW"],
        ];
  const rows = definitions.filter(([key]) => summary[`${key}_AVG`]);
  if (!rows.length) return null;
  return (
    <section
      className={`metric-statistics ${overlay ? "final-frame-statistics" : ""}`}
      aria-label="Metric statistics"
    >
      <span className="statistics-title">Clip statistics</span>
      <div className="statistics-header">
        <span>Metric</span><span>Lowest</span><span>Average</span><span>Highest</span>
      </div>
      {rows.map(([key, label, suffix]) => (
        <div className="statistics-row" key={key}>
          <strong>{label}</strong>
          <span>{formatMetric(summary[`${key}_MIN`], suffix)}</span>
          <span>{formatMetric(summary[`${key}_AVG`], suffix)}</span>
          <span>{formatMetric(summary[`${key}_MAX`], suffix)}</span>
        </div>
      ))}
    </section>
  );
}

function OverlayMetric({
  label,
  value,
  confidence,
}: {
  label: string;
  value: string;
  confidence: number;
}) {
  const state = confidence >= 0.75 ? "high" : confidence >= 0.55 ? "limited" : "missing";
  return (
    <div className={`overlay-metric ${state}`}>
      <small>{label}</small>
      <strong>{value}</strong>
    </div>
  );
}

function nearestFrame(frames: PoseFrame[], timestampMs: number): PoseFrame | null {
  if (!frames.length) return null;
  let low = 0;
  let high = frames.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (frames[middle].timestamp_ms < timestampMs) low = middle + 1;
    else high = middle;
  }
  const candidate = frames[low];
  const previous = low > 0 ? frames[low - 1] : null;
  const nearest =
    previous &&
    Math.abs(previous.timestamp_ms - timestampMs) <
      Math.abs(candidate.timestamp_ms - timestampMs)
      ? previous
      : candidate;
  return Math.abs(nearest.timestamp_ms - timestampMs) <= 100 ? nearest : null;
}

function nearestMetricFrame(
  frames: MetricFrame[],
  timestampMs: number,
): MetricFrame | null {
  if (!frames.length) return null;
  let low = 0;
  let high = frames.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (frames[middle].timestamp_ms < timestampMs) low = middle + 1;
    else high = middle;
  }
  const candidate = frames[low];
  const previous = low > 0 ? frames[low - 1] : null;
  const nearest =
    previous &&
    Math.abs(previous.timestamp_ms - timestampMs) <
      Math.abs(candidate.timestamp_ms - timestampMs)
      ? previous
      : candidate;
  return Math.abs(nearest.timestamp_ms - timestampMs) <= 100 ? nearest : null;
}

function formatMetric(
  metric: MetricValue | undefined,
  suffix: string,
  signed = false,
  digits = 1,
): string {
  if (!metric || metric.value === null || metric.confidence < 0.55) return "—";
  const sign = signed && metric.value > 0 ? "+" : "";
  return `${sign}${metric.value.toFixed(digits)}${suffix}`;
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function WorkflowStep({
  number,
  label,
  active,
  complete,
}: {
  number: string;
  label: string;
  active: boolean;
  complete: boolean;
}) {
  return (
    <div className={`workflow-step ${active ? "active" : ""} ${complete ? "complete" : ""}`}>
      <span>{complete ? "✓" : number}</span>
      <strong>{label}</strong>
    </div>
  );
}

function WorkflowLine({ complete }: { complete: boolean }) {
  return <div className={`workflow-line ${complete ? "complete" : ""}`} />;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function humanize(code: string): string {
  return code.toLowerCase().replaceAll("_", " ").replace(/^\w/, (letter) => letter.toUpperCase());
}

function asMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong";
}

export default App;
