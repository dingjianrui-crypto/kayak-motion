import type {
  Analysis,
  CreateAnalysisResponse,
  MetricResult,
  MetricStripPosition,
  OverlayExport,
  PaddleAngleReference,
  PoseResult,
  SegmentationRequest,
  SegmentationResult,
  UploadPlan,
  ViewType,
} from "./types";

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const payload = (await response.json()) as { detail?: string };
      message = payload.detail ?? message;
    } catch {
      // Keep the HTTP fallback when the response is not JSON.
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export async function createAnalysis(
  file: File,
  declaredView: ViewType,
  segmentation: SegmentationRequest,
): Promise<CreateAnalysisResponse> {
  const response = await fetch("/api/v1/analyses", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      filename: file.name,
      content_type: file.type || "application/octet-stream",
      size_bytes: file.size,
      declared_view: declaredView,
      segmentation,
    }),
  });
  return parseResponse<CreateAnalysisResponse>(response);
}

export function uploadVideo(
  file: File,
  plan: UploadPlan,
  onProgress: (percent: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open(plan.method, plan.url);
    Object.entries(plan.required_headers).forEach(([name, value]) => {
      request.setRequestHeader(name, value);
    });
    request.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    });
    request.addEventListener("load", () => {
      if (request.status >= 200 && request.status < 300) {
        onProgress(100);
        resolve();
      } else {
        reject(new Error(request.responseText || `Upload failed (${request.status})`));
      }
    });
    request.addEventListener("error", () => reject(new Error("Network error during upload")));
    request.send(file);
  });
}

export async function completeUpload(analysisId: string): Promise<Analysis> {
  const response = await fetch(`/api/v1/analyses/${analysisId}/complete-upload`, {
    method: "POST",
  });
  return parseResponse<Analysis>(response);
}

export async function getAnalysis(analysisId: string): Promise<Analysis> {
  const response = await fetch(`/api/v1/analyses/${analysisId}`);
  return parseResponse<Analysis>(response);
}

export async function deleteAnalysis(analysisId: string): Promise<void> {
  const response = await fetch(`/api/v1/analyses/${analysisId}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    await parseResponse<unknown>(response);
  }
}

export async function getAnalyses(limit = 10, offset = 0): Promise<Analysis[]> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  const response = await fetch(`/api/v1/analyses?${params}`);
  return parseResponse<Analysis[]>(response);
}

export function sourceVideoUrl(analysisId: string): string {
  return `/api/v1/analyses/${analysisId}/source`;
}

export async function getPose(analysisId: string): Promise<PoseResult> {
  const response = await fetch(`/api/v1/analyses/${analysisId}/pose`);
  return parseResponse<PoseResult>(response);
}

export async function getMetrics(analysisId: string): Promise<MetricResult> {
  const response = await fetch(`/api/v1/analyses/${analysisId}/metrics`);
  return parseResponse<MetricResult>(response);
}

export async function getSegmentation(analysisId: string): Promise<SegmentationResult> {
  const response = await fetch(`/api/v1/analyses/${analysisId}/segmentation`);
  return parseResponse<SegmentationResult>(response);
}

export async function createOverlayExport(
  analysisId: string,
  metricStripPosition: MetricStripPosition,
  paddleAnglePosition: MetricStripPosition | null,
  portraitCenterGapRatio: number,
  includeFinalStatistics: boolean,
  includeHeadLandmarks: boolean,
  exportPaddleAngles: boolean,
  paddleAngleReference: PaddleAngleReference,
): Promise<OverlayExport> {
  const response = await fetch(`/api/v1/analyses/${analysisId}/overlay-exports`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      metric_strip_position: metricStripPosition,
      paddle_angle_label_position: paddleAnglePosition,
      portrait_center_gap_ratio: portraitCenterGapRatio,
      include_final_statistics: includeFinalStatistics,
      include_head_landmarks: includeHeadLandmarks,
      export_paddle_angles: exportPaddleAngles,
      paddle_angle_reference: paddleAngleReference,
    }),
  });
  return parseResponse<OverlayExport>(response);
}

export async function getOverlayExport(
  analysisId: string,
  exportId: string,
): Promise<OverlayExport> {
  const response = await fetch(
    `/api/v1/analyses/${analysisId}/overlay-exports/${exportId}`,
  );
  return parseResponse<OverlayExport>(response);
}

export async function getOverlayExports(analysisId: string): Promise<OverlayExport[]> {
  const response = await fetch(`/api/v1/analyses/${analysisId}/overlay-exports`);
  return parseResponse<OverlayExport[]>(response);
}
