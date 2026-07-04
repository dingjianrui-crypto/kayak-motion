export type ViewType = "FRONT" | "SIDE";

export type AnalysisStatus =
  | "CREATED"
  | "UPLOADING"
  | "UPLOADED"
  | "QUEUED"
  | "VALIDATING"
  | "EXTRACTING_POSE"
  | "COMPUTING_METRICS"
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
  profile: "FRONT" | "SIDE";
  metric_version: string;
  sample_fps: number;
  summary: Record<string, MetricValue>;
  frames: MetricFrame[];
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
  status: AnalysisStatus;
  progress_percent: number;
  status_message: string;
  validation_outcome: "ACCEPTED" | "ACCEPTED_WITH_LIMITATIONS" | "REJECTED" | null;
  validation_issues: ValidationIssue[];
  video_metadata: VideoMetadata | null;
  pose_summary: PoseSummary | null;
  metric_summary: Record<string, MetricValue> | null;
  capabilities: string[];
  processing_version: string;
  error_code: string | null;
  created_at: string;
  updated_at: string;
}
