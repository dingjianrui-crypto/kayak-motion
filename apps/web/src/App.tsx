import { useEffect, useMemo, useRef, useState } from "react";
import {
  completeUpload,
  createAnalysis,
  createOverlayExport,
  deleteAnalysis,
  getAnalysis,
  getAnalyses,
  getMetrics,
  getOverlayExport,
  getOverlayExports,
  getPose,
  getSegmentation,
  sourceVideoUrl,
  uploadVideo,
} from "./api";
import type {
  Analysis,
  AnalysisStatus,
  EffectiveView,
  MetricFrame,
  MetricResult,
  MetricStripPosition,
  MetricValue,
  OverlayExport,
  PaddleAngleReference,
  PoseFrame,
  PoseResult,
  SegmentationDetectionMode,
  SegmentationRequest,
  SegmentationResult,
  ViewType,
} from "./types";

type MetricProfile = "FRONT" | "SIDE" | "BACK";

const TERMINAL_STATUSES = new Set<AnalysisStatus>([
  "COMPLETED",
  "REJECTED",
  "FAILED",
  "INTERRUPTED",
]);

const ACTIVE_STATUSES = new Set<AnalysisStatus>([
  "QUEUED",
  "VALIDATING",
  "EXTRACTING_POSE",
  "COMPUTING_METRICS",
  "SEGMENTING_OBJECTS",
  "GENERATING_ARTIFACTS",
]);
const TASK_PAGE_SIZE = 10;

type AppStep = "SELECT" | "UPLOADING" | "PROCESSING" | "RESULT";

const SEGMENTATION_PRESETS: Record<
  Exclude<SegmentationDetectionMode, "CUSTOM">,
  Pick<
    SegmentationRequest,
    | "score_threshold"
    | "redetect_interval_frames"
    | "max_detections_per_frame"
    | "dedupe_iou_threshold"
  >
> = {
  RECALL_FIRST: {
    score_threshold: 0.3,
    redetect_interval_frames: 1,
    max_detections_per_frame: 13,
    dedupe_iou_threshold: 0.6,
  },
  BALANCED: {
    score_threshold: 0.35,
    redetect_interval_frames: 10,
    max_detections_per_frame: 13,
    dedupe_iou_threshold: 0.6,
  },
  FAST_TRACKING: {
    score_threshold: 0.5,
    redetect_interval_frames: 0,
    max_detections_per_frame: 13,
    dedupe_iou_threshold: 0.6,
  },
};

const DEFAULT_SEGMENTATION: SegmentationRequest = {
  enabled: false,
  text_prompt: "paddle, boat",
  detection_mode: "RECALL_FIRST",
  working_max_dimension: 1280,
  ...SEGMENTATION_PRESETS.RECALL_FIRST,
};

function viewLabel(view: ViewType | EffectiveView): string {
  if (view === "AUTO") return "Auto";
  if (view === "UNKNOWN") return "Unknown";
  return `${view[0]}${view.slice(1).toLowerCase()} view`;
}

function resolveMetricProfile(
  analysis: Analysis,
  metricResult: MetricResult | null,
): MetricProfile {
  if (metricResult?.profile) return metricResult.profile;
  if (analysis.effective_view && analysis.effective_view !== "UNKNOWN") {
    return analysis.effective_view;
  }
  if (analysis.declared_view !== "AUTO") return analysis.declared_view;
  return "FRONT";
}

function viewSourceLabel(analysis: Analysis): string {
  if (analysis.declared_view === "AUTO") {
    const confidence =
      analysis.view_confidence !== null
        ? ` · ${Math.round(analysis.view_confidence * 100)}% confidence`
        : "";
    return `Auto inferred ${viewLabel(analysis.effective_view ?? "UNKNOWN")}${confidence}`;
  }
  if (
    analysis.inferred_view &&
    analysis.inferred_view !== "UNKNOWN" &&
    analysis.inferred_view !== analysis.declared_view
  ) {
    return `${viewLabel(analysis.declared_view)} source · detected ${viewLabel(analysis.inferred_view)}`;
  }
  return `${viewLabel(analysis.declared_view)} source`;
}

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [view, setView] = useState<ViewType>("AUTO");
  const [metricStripPosition, setMetricStripPosition] =
    useState<MetricStripPosition>("BOTTOM");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [analyses, setAnalyses] = useState<Analysis[]>([]);
  const [poseResult, setPoseResult] = useState<PoseResult | null>(null);
  const [metricResult, setMetricResult] = useState<MetricResult | null>(null);
  const [segmentationResult, setSegmentationResult] =
    useState<SegmentationResult | null>(null);
  const [overlayExports, setOverlayExports] = useState<OverlayExport[]>([]);
  const [segmentation, setSegmentation] =
    useState<SegmentationRequest>(DEFAULT_SEGMENTATION);
  const [analysisId, setAnalysisId] = useState<string | null>(null);
  const [taskPage, setTaskPage] = useState(0);
  const [hasNextTaskPage, setHasNextTaskPage] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [step, setStep] = useState<AppStep>("SELECT");
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const loadAnalysesPage = async (page: number) => {
    const items = await getAnalyses(TASK_PAGE_SIZE + 1, page * TASK_PAGE_SIZE);
    const visibleItems = items.slice(0, TASK_PAGE_SIZE);
    setAnalyses(visibleItems);
    setHasNextTaskPage(items.length > TASK_PAGE_SIZE);
    if (analysisId) {
      const selected = visibleItems.find((item) => item.id === analysisId);
      if (selected) setAnalysis(selected);
    }
  };

  const refreshAnalyses = async () => {
    await loadAnalysesPage(taskPage);
  };

  const loadAnalysisArtifacts = async (target: Analysis) => {
    setPoseResult(null);
    setMetricResult(null);
    setSegmentationResult(null);
    setOverlayExports([]);
    const tasks: Promise<void>[] = [
      getOverlayExports(target.id)
        .then(setOverlayExports)
        .catch((exportError) => setError(asMessage(exportError))),
    ];
    if (target.capabilities.includes("POSE_LANDMARKS")) {
      tasks.push(
        getPose(target.id)
          .then(setPoseResult)
          .catch((poseError) => setError(asMessage(poseError))),
      );
    }
    if (hasMetricCapability(target)) {
      tasks.push(
        getMetrics(target.id)
          .then(setMetricResult)
          .catch((metricError) => setError(asMessage(metricError))),
      );
    }
    if (target.capabilities.includes("PADDLE_BOAT_ANGLES")) {
      tasks.push(
        getSegmentation(target.id)
          .then(setSegmentationResult)
          .catch((segmentationError) => setError(asMessage(segmentationError))),
      );
    }
    await Promise.all(tasks);
  };

  const openAnalysis = async (targetId: string) => {
    setError(null);
    setFile(null);
    if (fileInput.current) fileInput.current.value = "";
    try {
      const next = await getAnalysis(targetId);
      setAnalysisId(next.id);
      setAnalysis(next);
      if (TERMINAL_STATUSES.has(next.status)) {
        await loadAnalysisArtifacts(next);
        setStep("RESULT");
      } else if (ACTIVE_STATUSES.has(next.status)) {
        setPoseResult(null);
        setMetricResult(null);
        setSegmentationResult(null);
        setOverlayExports([]);
        setStep("PROCESSING");
      } else {
        setStep("SELECT");
      }
    } catch (openError) {
      setError(asMessage(openError));
    }
  };

  const removeAnalysis = async (target: Analysis) => {
    if (!canDeleteTask(target)) return;
    const confirmed = window.confirm(
      `Delete "${target.filename}" and its local analysis artifacts?`,
    );
    if (!confirmed) return;
    setError(null);
    try {
      await deleteAnalysis(target.id);
      const nextPage = analyses.length === 1 && taskPage > 0 ? taskPage - 1 : taskPage;
      setTaskPage(nextPage);
      await loadAnalysesPage(nextPage);
      if (analysisId === target.id) {
        reset();
      }
    } catch (deleteError) {
      setError(asMessage(deleteError));
    }
  };

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const items = await getAnalyses(TASK_PAGE_SIZE + 1, 0);
        if (!active) return;
        setAnalyses(items.slice(0, TASK_PAGE_SIZE));
        setHasNextTaskPage(items.length > TASK_PAGE_SIZE);
      } catch (listError) {
        if (active) setError(asMessage(listError));
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!analyses.some((item) => ACTIVE_STATUSES.has(item.status))) return;
    let active = true;
    const timer = window.setInterval(() => {
      getAnalyses(TASK_PAGE_SIZE + 1, taskPage * TASK_PAGE_SIZE)
        .then((items) => {
          if (!active) return;
          const visibleItems = items.slice(0, TASK_PAGE_SIZE);
          setAnalyses(visibleItems);
          setHasNextTaskPage(items.length > TASK_PAGE_SIZE);
          if (analysisId) {
            const selected = visibleItems.find((item) => item.id === analysisId);
            if (selected) setAnalysis(selected);
          }
        })
        .catch((listError) => {
          if (active) setError(asMessage(listError));
        });
    }, 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [analyses, analysisId, taskPage]);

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
          void loadAnalysisArtifacts(next);
          void refreshAnalyses();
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
    setPoseResult(null);
    setMetricResult(null);
    setSegmentationResult(null);
    setOverlayExports([]);
    try {
      const created = await createAnalysis(file, view, segmentation);
      setTaskPage(0);
      void loadAnalysesPage(0);
      setAnalysisId(created.analysis_id);
      await uploadVideo(file, created.upload_plan, setUploadProgress);
      const queued = await completeUpload(created.analysis_id);
      setAnalysis(queued);
      void loadAnalysesPage(0);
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
    setSegmentationResult(null);
    setOverlayExports([]);
    setSegmentation(DEFAULT_SEGMENTATION);
    setAnalysisId(null);
    setUploadProgress(0);
    setError(null);
    setStep("SELECT");
    if (fileInput.current) fileInput.current.value = "";
  };

  const videoSource =
    previewUrl ?? (analysis && analysis.status !== "UPLOADING" ? sourceVideoUrl(analysis.id) : null);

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
          segmentation={segmentation}
          setFile={setFile}
          setSegmentation={setSegmentation}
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
          metricStripPosition={metricStripPosition}
          setMetricStripPosition={setMetricStripPosition}
          poseResult={poseResult}
          videoSource={videoSource}
          segmentationResult={segmentationResult}
          overlayExports={overlayExports}
          setOverlayExports={setOverlayExports}
          onReset={reset}
        />
      )}
      <TaskTable
        analyses={analyses}
        activeAnalysisId={analysisId}
        hasNextPage={hasNextTaskPage}
        onOpen={(id) => void openAnalysis(id)}
        onDelete={(item) => void removeAnalysis(item)}
        onPageChange={(page) => {
          setTaskPage(page);
          void loadAnalysesPage(page);
        }}
        page={taskPage}
      />
    </main>
  );
}

function TaskTable({
  analyses,
  activeAnalysisId,
  hasNextPage,
  onOpen,
  onDelete,
  onPageChange,
  page,
}: {
  analyses: Analysis[];
  activeAnalysisId: string | null;
  hasNextPage: boolean;
  onOpen: (analysisId: string) => void;
  onDelete: (analysis: Analysis) => void;
  onPageChange: (page: number) => void;
  page: number;
}) {
  if (!analyses.length) return null;
  return (
    <section className="card task-history">
      <div className="task-history-heading">
        <div>
          <p className="eyebrow">Saved tasks</p>
          <h2>Analysis history</h2>
        </div>
        <span>
          Page {page + 1} · Showing {analyses.length} tasks
        </span>
      </div>
      <div className="task-table-wrap">
        <table className="task-table">
          <thead>
            <tr>
              <th>Video</th>
              <th>View</th>
              <th>Status</th>
              <th>Progress</th>
              <th>Updated</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {analyses.map((item) => (
              <tr
                className={item.id === activeAnalysisId ? "active-task" : ""}
                key={item.id}
              >
                <td>
                  <strong>{item.filename}</strong>
                  <small>{item.id}</small>
                </td>
                <td>{taskViewLabel(item)}</td>
                <td>
                  <span className={`task-status ${statusClass(item.status)}`}>
                    {item.status.replaceAll("_", " ")}
                  </span>
                </td>
                <td>
                  <div className="task-progress">
                    <span style={{ width: `${item.progress_percent}%` }} />
                  </div>
                  <small>{item.progress_percent}%</small>
                </td>
                <td>{formatDateTime(item.updated_at)}</td>
                <td>
                  <div className="task-actions">
                    <button
                      className="export-button compact"
                      disabled={!canOpenTask(item)}
                      onClick={() => onOpen(item.id)}
                      type="button"
                    >
                      {item.status === "COMPLETED"
                        ? "Open / export"
                        : TERMINAL_STATUSES.has(item.status)
                          ? "Open"
                          : "Track"}
                    </button>
                    <button
                      className="delete-task-button"
                      disabled={!canDeleteTask(item)}
                      onClick={() => onDelete(item)}
                      type="button"
                    >
                      Delete
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="task-pagination">
        <button
          disabled={page === 0}
          onClick={() => onPageChange(Math.max(0, page - 1))}
          type="button"
        >
          Previous
        </button>
        <span>Page {page + 1}</span>
        <button
          disabled={!hasNextPage}
          onClick={() => onPageChange(page + 1)}
          type="button"
        >
          Next
        </button>
      </div>
    </section>
  );
}

interface UploadPanelProps {
  file: File | null;
  fileInput: React.RefObject<HTMLInputElement | null>;
  view: ViewType;
  segmentation: SegmentationRequest;
  setFile: (file: File | null) => void;
  setSegmentation: (segmentation: SegmentationRequest) => void;
  setView: (view: ViewType) => void;
  startAnalysis: () => void;
}

function UploadPanel({
  file,
  fileInput,
  view,
  segmentation,
  setFile,
  setSegmentation,
  setView,
  startAnalysis,
}: UploadPanelProps) {
  const updateSegmentation = (patch: Partial<SegmentationRequest>) => {
    setSegmentation({ ...segmentation, ...patch });
  };
  const selectMode = (mode: SegmentationDetectionMode) => {
    if (mode === "CUSTOM") {
      updateSegmentation({ detection_mode: mode });
      return;
    }
    setSegmentation({
      ...segmentation,
      detection_mode: mode,
      ...SEGMENTATION_PRESETS[mode],
    });
  };

  return (
    <section className="card upload-layout">
      <div className="upload-copy">
        <p className="eyebrow">Sprint kayak · Real water</p>
        <h1>Inspect the video before measuring movement.</h1>
        <p className="lede">
          Upload a continuous kayak recording. Choose a known camera view, or let
          the app infer it from the tracked skeleton before selecting supported
          measurements.
        </p>

        <div className="view-picker">
          <span className="field-label">Camera view</span>
          <div className="segmented">
            {(["AUTO", "SIDE", "FRONT", "BACK"] as const).map((option) => (
              <button
                className={view === option ? "selected" : ""}
                key={option}
                onClick={() => setView(option)}
                type="button"
              >
                {viewLabel(option)}
              </button>
            ))}
          </div>
        </div>

        <div className="segmentation-panel">
          <label className="toggle-row">
            <input
              checked={segmentation.enabled}
              onChange={(event) =>
                updateSegmentation({ enabled: event.currentTarget.checked })
              }
              type="checkbox"
            />
            <span>
              <strong>Object segmentation</strong>
              <small>Detect paddle and boat centerlines, then calculate angles.</small>
            </span>
          </label>

          <div className="segmentation-fields">
            <label>
              <span className="field-label">Text prompt</span>
              <input
                disabled={!segmentation.enabled}
                maxLength={240}
                onChange={(event) =>
                  updateSegmentation({ text_prompt: event.currentTarget.value })
                }
                value={segmentation.text_prompt}
              />
              <small>Separate up to three prompts with commas.</small>
            </label>

            <label>
              <span className="field-label">Detection mode</span>
              <select
                disabled={!segmentation.enabled}
                onChange={(event) =>
                  selectMode(event.currentTarget.value as SegmentationDetectionMode)
                }
                value={segmentation.detection_mode}
              >
                <option value="RECALL_FIRST">Recall first</option>
                <option value="BALANCED">Balanced</option>
                <option value="FAST_TRACKING">Fast tracking</option>
                <option value="CUSTOM">Custom</option>
              </select>
            </label>

            <div className="segmentation-grid">
              <NumberField
                disabled={!segmentation.enabled}
                label="Detect interval"
                min={0}
                step={1}
                value={segmentation.redetect_interval_frames}
                onChange={(value) =>
                  updateSegmentation({
                    detection_mode: "CUSTOM",
                    redetect_interval_frames: Math.max(0, Math.round(value)),
                  })
                }
              />
              <NumberField
                disabled={!segmentation.enabled}
                label="Max detections"
                min={1}
                step={1}
                value={segmentation.max_detections_per_frame}
                onChange={(value) =>
                  updateSegmentation({
                    detection_mode: "CUSTOM",
                    max_detections_per_frame: Math.max(1, Math.round(value)),
                  })
                }
              />
              <NumberField
                disabled={!segmentation.enabled}
                label="Score threshold"
                max={1}
                min={0}
                step={0.05}
                value={segmentation.score_threshold}
                onChange={(value) =>
                  updateSegmentation({
                    detection_mode: "CUSTOM",
                    score_threshold: clampNumber(value, 0, 1),
                  })
                }
              />
              <NumberField
                disabled={!segmentation.enabled}
                label="Dedupe IoU"
                max={1}
                min={0}
                step={0.05}
                value={segmentation.dedupe_iou_threshold}
                onChange={(value) =>
                  updateSegmentation({
                    detection_mode: "CUSTOM",
                    dedupe_iou_threshold: clampNumber(value, 0, 1),
                  })
                }
              />
            </div>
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

function NumberField({
  disabled,
  label,
  max,
  min,
  step,
  value,
  onChange,
}: {
  disabled: boolean;
  label: string;
  max?: number;
  min: number;
  step: number;
  value: number;
  onChange: (value: number) => void;
}) {
  return (
    <label>
      <span className="field-label">{label}</span>
      <input
        disabled={disabled}
        max={max}
        min={min}
        onChange={(event) => onChange(Number(event.currentTarget.value))}
        step={step}
        type="number"
        value={value}
      />
    </label>
  );
}

function ExportSettings({
  bodyPosition,
  exportPaddleAngles,
  hasPaddleAngles,
  hasBoatReference,
  paddleAnglePosition,
  paddleAngleReference,
  portraitCenterGapRatio,
  includeHeadLandmarks,
  setExportPaddleAngles,
  setPaddleAngleReference,
  setPortraitCenterGapRatio,
  setIncludeHeadLandmarks,
  setBodyPosition,
}: {
  bodyPosition: MetricStripPosition;
  exportPaddleAngles: boolean;
  hasPaddleAngles: boolean;
  hasBoatReference: boolean;
  paddleAnglePosition: MetricStripPosition;
  paddleAngleReference: PaddleAngleReference;
  portraitCenterGapRatio: number;
  includeHeadLandmarks: boolean;
  setExportPaddleAngles: (enabled: boolean) => void;
  setPaddleAngleReference: (reference: PaddleAngleReference) => void;
  setPortraitCenterGapRatio: (ratio: number) => void;
  setIncludeHeadLandmarks: (enabled: boolean) => void;
  setBodyPosition: (position: MetricStripPosition) => void;
}) {
  return (
    <div className="export-settings">
      <div>
        <span className="field-label">Export body metrics</span>
        <select
          className="export-position-select"
          onChange={(event) =>
            setBodyPosition(event.currentTarget.value as MetricStripPosition)
          }
          value={bodyPosition}
        >
          {(["TOP", "BOTTOM"] as const).map((option) => (
            <option key={option} value={option}>
              {formatStripPosition(option)}
            </option>
          ))}
        </select>
      </div>
      <label className="portrait-distance-control">
        <span className="field-label">Portrait distance</span>
        <input
          max={0.36}
          min={0.18}
          onChange={(event) =>
            setPortraitCenterGapRatio(Number(event.currentTarget.value))
          }
          step={0.01}
          type="range"
          value={portraitCenterGapRatio}
        />
        <strong>{Math.round(portraitCenterGapRatio * 100)}%</strong>
      </label>
      <label className="head-landmark-toggle">
        <input
          checked={includeHeadLandmarks}
          onChange={(event) => setIncludeHeadLandmarks(event.currentTarget.checked)}
          type="checkbox"
        />
        <span>Head points</span>
      </label>
      <div className="angle-export-settings">
        <label className="angle-export-toggle">
          <input
            checked={exportPaddleAngles}
            disabled={!hasPaddleAngles}
            onChange={(event) => setExportPaddleAngles(event.currentTarget.checked)}
            type="checkbox"
          />
          <span>Export paddle angles</span>
        </label>
        <div className="angle-export-row">
          <label>
            <span className="field-label">Reference</span>
            <select
              disabled={!hasPaddleAngles || !exportPaddleAngles}
              onChange={(event) =>
                setPaddleAngleReference(event.currentTarget.value as PaddleAngleReference)
              }
              value={paddleAngleReference}
            >
              {hasBoatReference && <option value="BOAT">Boat</option>}
              <option value="HORIZONTAL">Horizontal axis</option>
              <option value="VERTICAL">Vertical axis</option>
            </select>
          </label>
          <div className="paired-export-position">
            <span className="field-label">Angle labels</span>
            <strong>
              {exportPaddleAngles ? formatStripPosition(paddleAnglePosition) : "-"}
            </strong>
          </div>
        </div>
      </div>
    </div>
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
  metricStripPosition,
  setMetricStripPosition,
  poseResult,
  videoSource,
  segmentationResult,
  overlayExports,
  setOverlayExports,
  onReset,
}: {
  analysis: Analysis;
  metricResult: MetricResult | null;
  metricStripPosition: MetricStripPosition;
  setMetricStripPosition: (position: MetricStripPosition) => void;
  poseResult: PoseResult | null;
  videoSource: string | null;
  segmentationResult: SegmentationResult | null;
  overlayExports: OverlayExport[];
  setOverlayExports: React.Dispatch<React.SetStateAction<OverlayExport[]>>;
  onReset: () => void;
}) {
  const accepted = analysis.status === "COMPLETED";
  const [exportError, setExportError] = useState<string | null>(null);
  const [exportPaddleAngles, setExportPaddleAngles] = useState(false);
  const [includeFinalStatistics, setIncludeFinalStatistics] = useState(true);
  const [includeHeadLandmarks, setIncludeHeadLandmarks] = useState(true);
  const [portraitCenterGapRatio, setPortraitCenterGapRatio] = useState(0.24);
  const [paddleAngleReference, setPaddleAngleReference] =
    useState<PaddleAngleReference>("BOAT");
  const paddleAnglePosition = oppositeMetricStripPosition(metricStripPosition);
  const hasPaddleAngles = analysis.capabilities.includes("PADDLE_BOAT_ANGLES");
  const segmentationSummary = segmentationResult?.summary ?? analysis.segmentation_summary;
  const activeView = resolveMetricProfile(analysis, metricResult);
  const hasBoatReference = Boolean(
    segmentationSummary &&
      segmentationSummary.prompts.length > 1 &&
      segmentationSummary.mean_paddle_to_boat_degrees !== null,
  );
  const effectivePaddleAngleReference: PaddleAngleReference =
    hasBoatReference || paddleAngleReference !== "BOAT"
      ? paddleAngleReference
      : "HORIZONTAL";

  useEffect(() => {
    if (!hasPaddleAngles) {
      setExportPaddleAngles(false);
      return;
    }
    if (!hasBoatReference && paddleAngleReference === "BOAT") {
      setPaddleAngleReference("HORIZONTAL");
    }
  }, [hasBoatReference, hasPaddleAngles, paddleAngleReference]);

  useEffect(() => {
    const activeExports = overlayExports.filter(
      (item) => item.status !== "COMPLETED" && item.status !== "FAILED",
    );
    if (!activeExports.length) {
      return;
    }
    let active = true;
    const timer = window.setInterval(() => {
      void Promise.all(
        activeExports.map((item) => getOverlayExport(analysis.id, item.id)),
      )
        .then((nextExports) => {
          if (!active) return;
          setOverlayExports((current) =>
            current.map(
              (item) => nextExports.find((next) => next.id === item.id) ?? item,
            ),
          );
        })
        .catch((error) => {
          if (active) setExportError(asMessage(error));
        });
    }, 1000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [analysis.id, overlayExports]);

  const startExport = async () => {
    setExportError(null);
    try {
      const created = await createOverlayExport(
        analysis.id,
        metricStripPosition,
        exportPaddleAngles ? paddleAnglePosition : null,
        portraitCenterGapRatio,
        includeFinalStatistics,
        includeHeadLandmarks,
        exportPaddleAngles,
        effectivePaddleAngleReference,
      );
      setOverlayExports((current) => [created, ...current]);
    } catch (error) {
      setExportError(asMessage(error));
    }
  };

  return (
    <section className="result-layout">
      <div className="card video-card">
        <div className="video-heading">
          <div>
            <p className="eyebrow">{viewSourceLabel(analysis)}</p>
            <h2>{analysis.filename}</h2>
          </div>
          <span className={`status-chip ${accepted ? "accepted" : "rejected"}`}>
            {analysis.validation_outcome?.replaceAll("_", " ") ?? analysis.status}
          </span>
        </div>
        <ExportSettings
          bodyPosition={metricStripPosition}
          exportPaddleAngles={exportPaddleAngles}
          hasPaddleAngles={hasPaddleAngles}
          hasBoatReference={hasBoatReference}
          paddleAnglePosition={paddleAnglePosition}
          paddleAngleReference={effectivePaddleAngleReference}
          portraitCenterGapRatio={portraitCenterGapRatio}
          includeHeadLandmarks={includeHeadLandmarks}
          setExportPaddleAngles={setExportPaddleAngles}
          setPaddleAngleReference={setPaddleAngleReference}
          setPortraitCenterGapRatio={setPortraitCenterGapRatio}
          setIncludeHeadLandmarks={setIncludeHeadLandmarks}
          setBodyPosition={setMetricStripPosition}
        />
        {videoSource && (
          <PoseVideo
            canExport={analysis.capabilities.includes("POSE_LANDMARKS")}
            activeView={activeView}
            metricSummary={analysis.metric_summary}
            metricResult={metricResult}
            metricStripPosition={metricStripPosition}
            includeFinalStatistics={includeFinalStatistics}
            setIncludeFinalStatistics={setIncludeFinalStatistics}
            onExport={() => void startExport()}
            overlayExport={overlayExports[0] ?? null}
            overlayExports={overlayExports}
            poseResult={poseResult}
            source={videoSource}
          />
        )}
        {!videoSource && (
          <div className="video-placeholder">
            <strong>Video preview unavailable</strong>
            <span>Tasks can be reopened after the source upload completes.</span>
          </div>
        )}
        <p className="video-note">
          Cyan landmarks are high confidence; amber landmarks are limited confidence.
          Frames without reliable landmarks remain unannotated. Export preserves the
          original resolution and re-encodes the MP4.
        </p>
        {exportError && <p className="inline-error">{exportError}</p>}
        {overlayExports.some((item) => item.status === "FAILED") && (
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
            <Metric label="Selected view" value={viewLabel(analysis.declared_view)} />
            <Metric label="Effective view" value={analysis.effective_view ? viewLabel(analysis.effective_view) : "Pending"} />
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

        {segmentationSummary && (
          <SegmentationSummaryPanel
            summary={segmentationSummary}
          />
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
  metricStripPosition,
  includeFinalStatistics,
  setIncludeFinalStatistics,
  activeView,
  canExport,
  overlayExport,
  overlayExports,
  onExport,
}: {
  source: string;
  poseResult: PoseResult | null;
  metricResult: MetricResult | null;
  metricSummary: Record<string, MetricValue> | null;
  metricStripPosition: MetricStripPosition;
  includeFinalStatistics: boolean;
  setIncludeFinalStatistics: (enabled: boolean) => void;
  activeView: MetricProfile;
  canExport: boolean;
  overlayExport: OverlayExport | null;
  overlayExports: OverlayExport[];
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
        drawAngleAnnotations(context, points, metricFrame.metrics, activeView);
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
  }, [activeView, metricResult, poseResult, showSkeleton]);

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
          activeView === "SIDE" ? (
            <SideMetricStrip
              current={currentMetrics}
              position={metricStripPosition}
              summary={metricResult?.summary ?? metricSummary ?? {}}
            />
          ) : (
            <FrontMetricStrip
              current={currentMetrics}
              position={metricStripPosition}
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
            profile={activeView}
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
          <label className="end-statistics-toggle">
            <input
              checked={includeFinalStatistics}
              onChange={(event) =>
                setIncludeFinalStatistics(event.currentTarget.checked)
              }
              type="checkbox"
            />
            <span>End stats</span>
          </label>
          <button
            className="export-button compact"
            type="button"
            disabled={!canExport || isExportActive(overlayExport)}
            onClick={onExport}
          >
            Export
          </button>
          {overlayExport &&
            overlayExport.status !== "COMPLETED" &&
            overlayExport.status !== "FAILED" && (
              <span className="export-progress">{overlayExport.progress_percent}%</span>
            )}
        </div>
      </div>
      <ExportList exports={overlayExports} />
    </>
  );
}

function ExportList({ exports }: { exports: OverlayExport[] }) {
  const completed = exports.filter(
    (item) => item.status === "COMPLETED" && item.download_url,
  );
  if (!completed.length) return null;
  return (
    <div className="export-list">
      <span className="field-label">Exported videos</span>
      <div>
        {completed.map((item, index) => (
          <a
            className="export-button ready compact"
            download
            href={item.download_url ?? undefined}
            key={item.id}
          >
            Export {completed.length - index}
          </a>
        ))}
      </div>
    </div>
  );
}

function isExportActive(exportJob: OverlayExport | null): boolean {
  return Boolean(
    exportJob &&
      exportJob.status !== "COMPLETED" &&
      exportJob.status !== "FAILED",
  );
}

function drawAngleAnnotations(
  context: CanvasRenderingContext2D,
  points: Map<string, CanvasPoint>,
  metrics: Record<string, MetricValue>,
  profile: MetricProfile,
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
  position,
  summary,
}: {
  current: MetricFrame | null;
  position: MetricStripPosition;
  summary: Record<string, MetricValue>;
}) {
  const rate = summary.APPROX_STROKE_RATE;
  const leftElbow = current?.metrics.LEFT_ELBOW_ANGLE;
  const rightElbow = current?.metrics.RIGHT_ELBOW_ANGLE;
  const lean = current?.metrics.TORSO_LEAN;
  const confidence = current?.metrics.POSE_CONFIDENCE;
  return (
    <div className={`front-metric-strip ${position.toLowerCase()}`}>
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
  position,
  summary,
}: {
  current: MetricFrame | null;
  position: MetricStripPosition;
  summary: Record<string, MetricValue>;
}) {
  const rate = summary.APPROX_STROKE_RATE;
  const shoulder = current?.metrics.SHOULDER_TILT;
  const lean = current?.metrics.TORSO_LATERAL_LEAN;
  const head = current?.metrics.HEAD_OFFSET;
  const confidence = current?.metrics.POSE_CONFIDENCE;
  return (
    <div className={`front-metric-strip ${position.toLowerCase()}`}>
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
  profile: MetricProfile;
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

function SegmentationSummaryPanel({
  summary,
}: {
  summary: NonNullable<Analysis["segmentation_summary"]>;
}) {
  return (
    <section className="segmentation-summary">
      <div>
        <p className="eyebrow">Object angles</p>
        <strong>{summary.angle_count} paddle samples</strong>
        <small>{summary.prompts.join(", ") || "paddle, boat"}</small>
      </div>
      <dl className="metadata-grid segmentation-grid-summary">
        <Metric
          label="Paddle to boat"
          value={formatDegrees(summary.mean_paddle_to_boat_degrees)}
        />
        <Metric
          label="Paddle to horizontal"
          value={formatDegrees(summary.mean_paddle_to_horizontal_degrees)}
        />
        <Metric
          label="Paddle to vertical"
          value={formatDegrees(summary.mean_paddle_to_vertical_degrees)}
        />
        <Metric
          label="Boat to horizontal"
          value={formatDegrees(summary.mean_boat_to_horizontal_degrees)}
        />
      </dl>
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

function formatDegrees(value: number | null): string {
  return value === null ? "—" : `${value.toFixed(1)}°`;
}

function formatStripPosition(position: MetricStripPosition): string {
  return position === "TOP" ? "Up side" : "Down side";
}

function oppositeMetricStripPosition(position: MetricStripPosition): MetricStripPosition {
  return position === "TOP" ? "BOTTOM" : "TOP";
}

function hasMetricCapability(analysis: Analysis): boolean {
  return (
    analysis.capabilities.includes("FRONT_METRICS") ||
    analysis.capabilities.includes("SIDE_METRICS") ||
    analysis.capabilities.includes("BACK_METRICS")
  );
}

function canOpenTask(analysis: Analysis): boolean {
  return analysis.status !== "CREATED" && analysis.status !== "UPLOADING";
}

function canDeleteTask(analysis: Analysis): boolean {
  return analysis.status !== "UPLOADING" && !ACTIVE_STATUSES.has(analysis.status);
}

function statusClass(status: AnalysisStatus): string {
  if (status === "COMPLETED") return "complete";
  if (status === "REJECTED" || status === "FAILED" || status === "INTERRUPTED") {
    return "problem";
  }
  if (ACTIVE_STATUSES.has(status)) return "active";
  return "pending";
}

function taskViewLabel(analysis: Analysis): string {
  const effective =
    analysis.effective_view && analysis.effective_view !== "UNKNOWN"
      ? ` → ${viewLabel(analysis.effective_view)}`
      : "";
  return `${viewLabel(analysis.declared_view)}${effective}`;
}

function formatDateTime(value: string): string {
  return new Intl.DateTimeFormat(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date(value));
}

function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.max(min, Math.min(max, value));
}

function humanize(code: string): string {
  return code.toLowerCase().replaceAll("_", " ").replace(/^\w/, (letter) => letter.toUpperCase());
}

function asMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong";
}

export default App;
