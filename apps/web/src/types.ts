export type ViewType = "FRONT" | "SIDE" | "BACK" | "AUTO";
export type EffectiveView = "FRONT" | "SIDE" | "BACK" | "UNKNOWN";
export type MetricStripPosition = "TOP" | "BOTTOM";
export type PaddleAngleReference = "BOAT" | "HORIZONTAL" | "VERTICAL";
export type SegmentationDetectionMode =
  | "RECALL_FIRST"
  | "BALANCED"
  | "FAST_TRACKING"
  | "CUSTOM";

export type AnalysisStatus =
  | "CREATED"
  | "UPLOADING"
  | "UPLOADED"
  | "QUEUED"
  | "VALIDATING"
  | "EXTRACTING_POSE"
  | "COMPUTING_METRICS"
  | "SEGMENTING_OBJECTS"
  | "GENERATING_ARTIFACTS"
  | "COMPLETED"
  | "REJECTED"
  | "FAILED"
  | "INTERRUPTED";

export interface UploadPlan {
  mode: "LOCAL" | "SINGLE" | "MULTIPART";
  method: string;
  url: string;
  required_headers: Record<string, string>;
  expires_at: string;
}

export interface CreateAnalysisResponse {
  analysis_id: string;
  status: AnalysisStatus;
  upload_plan: UploadPlan;
}

export interface SegmentationRequest {
  enabled: boolean;
  text_prompt: string;
  detection_mode: SegmentationDetectionMode;
  redetect_interval_frames: number;
  max_detections_per_frame: number;
  score_threshold: number;
  dedupe_iou_threshold: number;
  working_max_dimension: number;
}

export interface ValidationIssue {
  code: string;
  message: string;
  guidance: string | null;
}

export interface VideoMetadata {
  duration_seconds: number;
  width: number;
  height: number;
  frame_rate: number;
  codec: string | null;
  container: string | null;
  has_audio: boolean;
}

export interface PoseSummary {
  model_name: string;
  model_version: string;
  frame_count: number;
  frames_with_pose: number;
  pose_coverage: number;
  mean_confidence: number;
  sample_fps: number;
  landmark_names: string[];
}

export interface PoseLandmark {
  name: string;
  x: number;
  y: number;
  confidence: number;
}

export interface PoseFrame {
  frame_index: number;
  timestamp_ms: number;
  person_confidence: number;
  landmarks: PoseLandmark[];
}

export interface PoseResult {
  model_name: string;
  model_version: string;
  sample_fps: number;
  total_decoded_frames: number;
  frames: PoseFrame[];
}

export interface MetricValue {
  value: number | null;
  unit: string;
  confidence: number;
}

export interface MetricFrame {
  timestamp_ms: number;
  metrics: Record<string, MetricValue>;
}

export interface MetricResult {
  profile: "FRONT" | "SIDE" | "BACK";
  metric_version: string;
  sample_fps: number;
  summary: Record<string, MetricValue>;
  frames: MetricFrame[];
}

export interface SegmentationSummary {
  model_name: string | null;
  job_id: string;
  prompts: string[];
  frame_count: number;
  angle_count: number;
  mean_paddle_to_boat_degrees: number | null;
  mean_paddle_to_horizontal_degrees: number | null;
  mean_paddle_to_vertical_degrees: number | null;
  mean_boat_to_horizontal_degrees: number | null;
}

export interface SegmentationAngleFrame {
  timestamp_ms: number;
  frame_index: number | null;
  paddle_instance_id: string | null;
  boat_instance_id: string | null;
  paddle_to_boat_degrees: number | null;
  paddle_to_horizontal_degrees: number | null;
  paddle_to_vertical_degrees: number | null;
  boat_to_horizontal_degrees: number | null;
  paddle_centerline_xyxy: [number, number, number, number];
  boat_centerline_xyxy: [number, number, number, number] | null;
}

export interface SegmentationResult {
  schema_version: number;
  summary: SegmentationSummary;
  frames: SegmentationAngleFrame[];
}

export interface OverlayExport {
  id: string;
  analysis_id: string;
  status: "QUEUED" | "RENDERING" | "MUXING_AUDIO" | "COMPLETED" | "FAILED";
  progress_percent: number;
  status_message: string;
  width: number | null;
  height: number | null;
  download_url: string | null;
  error_code: string | null;
  created_at: string;
  updated_at: string;
}

export interface Analysis {
  id: string;
  filename: string;
  content_type: string;
  expected_size_bytes: number;
  actual_size_bytes: number | null;
  declared_view: ViewType;
  inferred_view: EffectiveView | null;
  effective_view: EffectiveView | null;
  view_confidence: number | null;
  status: AnalysisStatus;
  progress_percent: number;
  status_message: string;
  validation_outcome: "ACCEPTED" | "ACCEPTED_WITH_LIMITATIONS" | "REJECTED" | null;
  validation_issues: ValidationIssue[];
  video_metadata: VideoMetadata | null;
  pose_summary: PoseSummary | null;
  metric_summary: Record<string, MetricValue> | null;
  segmentation_enabled: boolean;
  segmentation_summary: SegmentationSummary | null;
  capabilities: string[];
  processing_version: string;
  error_code: string | null;
  created_at: string;
  updated_at: string;
}
