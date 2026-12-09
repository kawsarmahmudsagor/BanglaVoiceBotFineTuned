// One typed function per backend route (youtube-tts-dataset/backend/ytds/api).
import type { TimedWord } from "./components/trimModel";
import type {
  AddVideosResult,
  AppSettings,
  ClipPatch,
  CreateDatasetBody,
  Dataset,
  DatasetDetail,
  DatasetStats,
  DatasetSummary,
  ExportBody,
  ExportStarted,
  Health,
  SystemLoad,
  LlmTestResult,
  ReviewClip,
  ReviewFilters,
  SheetPlan,
  ReviewQueue,
  SettingsUpdate,
  StudioClip,
  StudioVideo,
  Subscription,
  Voice,
} from "./types";

/** A non-2xx response. `body` is the parsed JSON (FastAPI errors carry `detail`). */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly body: unknown,
  ) {
    super(errorMessage(status, body));
    this.name = "ApiError";
  }
}

function errorMessage(status: number, body: unknown): string {
  if (body && typeof body === "object") {
    const b = body as Record<string, unknown>;
    const detail = b.detail ?? b.error;
    if (typeof detail === "string") return detail;
    if (detail && typeof detail === "object" && typeof (detail as { error?: unknown }).error === "string") {
      return (detail as { error: string }).error;
    }
  }
  return `request failed with status ${status}`;
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!res.ok) throw new ApiError(res.status, data);
  return data as T;
}

const ds = (id: string) => `/api/datasets/${encodeURIComponent(id)}`;
const vid = (id: string, videoId: string) => `${ds(id)}/videos/${encodeURIComponent(videoId)}`;
const clip = (id: string, clipId: string) => `${ds(id)}/clips/${encodeURIComponent(clipId)}`;

// datasets and videos
export const listDatasets = () => request<DatasetSummary[]>("GET", "/api/datasets");
export const createDataset = (body: CreateDatasetBody) => request<AddVideosResult>("POST", "/api/datasets", body);
export const getDataset = (id: string) => request<DatasetDetail>("GET", ds(id));
export const updateDataset = (id: string, speaker: string) => request<Dataset>("PUT", ds(id), { speaker });
export const addVideos = (id: string, urls: string) => request<AddVideosResult>("POST", `${ds(id)}/videos`, { urls });
export const retryVideo = (id: string, videoId: string) => request<{ ok: true }>("POST", `${vid(id, videoId)}/retry`);
export const skipVideo = (id: string, videoId: string) => request<{ ok: true }>("POST", `${vid(id, videoId)}/skip`);
export const deleteVideo = (id: string, videoId: string) => request<{ ok: true }>("DELETE", vid(id, videoId));

// review
export function getReview(id: string, filters: ReviewFilters = {}): Promise<ReviewQueue> {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(filters)) if (v) q.set(k, v);
  const qs = q.toString();
  return request<ReviewQueue>("GET", `${ds(id)}/review${qs ? `?${qs}` : ""}`);
}
/** Scribe word times inside the clip's original span (empty for local-model clips). */
export const getClipWords = (id: string, clipId: string) =>
  request<{ words: TimedWord[] }>("GET", `${clip(id, clipId)}/words`);
export const patchClip = (id: string, clipId: string, patch: ClipPatch) =>
  request<ReviewClip>("PATCH", clip(id, clipId), patch);
/** URL for an <audio> element; the backend slices the vocals stem on demand. `orig`: the span before any trim.
 * `take` (generated clips): that take, whole and untrimmed. */
export const clipAudioUrl = (id: string, clipId: string, orig = false, take?: number) =>
  `${clip(id, clipId)}/audio${take != null ? `?take=${take}` : orig ? "?span=orig" : ""}`;
/** The clip's WAV bytes, for drawing its waveform. */
export async function getClipAudio(id: string, clipId: string, orig = false): Promise<ArrayBuffer> {
  const res = await fetch(clipAudioUrl(id, clipId, orig));
  if (!res.ok) throw new ApiError(res.status, null);
  return res.arrayBuffer();
}

// studio
export const addStudioUrl = (id: string, url: string) =>
  request<{ video_id: string }>("POST", `${ds(id)}/studio/videos`, { url });
export const listStudioVideos = (id: string) => request<StudioVideo[]>("GET", `${ds(id)}/studio/videos`);
/** URL for a <video>/<audio> element; the backend answers Range requests. */
export const studioMediaUrl = (id: string, videoId: string) => `${vid(id, videoId)}/media`;
/** `cuts` = the ranges to DELETE (merged). The server answers with the kept parts (`cuts`) and the stored
 * deleted ranges (`removed`). */
export const startStudioVideo = (id: string, videoId: string, cuts: [number, number][]) =>
  request<{ ok: true; cuts: [number, number][]; removed: [number, number][] }>(
    "POST",
    `${vid(id, videoId)}/start`,
    { cuts },
  );
export const getVideoClips = (id: string, videoId: string) => request<StudioClip[]>("GET", `${vid(id, videoId)}/clips`);

/** An upload failure. A 409 (file already in the dataset) carries the existing `video_id`. */
export class UploadError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly video_id?: string,
  ) {
    super(message);
    this.name = "UploadError";
  }
}

/** Uploads the raw file as the request body to `url` (which carries `?filename=`), reporting progress. */
function uploadRaw(
  url: string,
  file: File,
  onProgress: (sent: number, total: number) => void,
): Promise<{ video_id: string }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.upload.onprogress = (e) => onProgress(e.loaded, e.total);
    xhr.onerror = () => reject(new UploadError(0, "upload failed: network error"));
    xhr.onabort = () => reject(new UploadError(0, "upload cancelled"));
    xhr.onload = () => {
      let data: unknown = null;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        data = xhr.responseText || null;
      }
      if (xhr.status === 200) return resolve(data as { video_id: string });
      const detail = data && typeof data === "object" ? (data as { detail?: unknown }).detail : undefined;
      const info = detail && typeof detail === "object" ? (detail as { video_id?: string }) : {};
      reject(new UploadError(xhr.status, errorMessage(xhr.status, data), info.video_id));
    };
    xhr.send(file);
  });
}

/** Uploads a video or audio file (the name goes in `?filename=`), reporting progress. */
export const uploadStudioFile = (id: string, file: File, onProgress: (sent: number, total: number) => void) =>
  uploadRaw(`${ds(id)}/studio/upload?filename=${encodeURIComponent(file.name)}`, file, onProgress);

/** Uploads a script sheet (.xlsx; `side` = the speaker to generate) or a transcript (.txt; every line, `side` ignored);
 * a 409 carries the existing batch's `video_id`. */
export const uploadSheet = (
  id: string,
  file: File,
  side: "seller" | "customer",
  onProgress: (sent: number, total: number) => void,
) => uploadRaw(`${ds(id)}/studio/sheets?filename=${encodeURIComponent(file.name)}&side=${side}`, file, onProgress);

// elevenlabs: voices and credits (400 detail.error "tts_key_missing" | "tts_key_rejected"), batch plan, start, takes
export const getVoices = () => request<Voice[]>("GET", "/api/elevenlabs/voices");
export const getSubscription = () => request<Subscription>("GET", "/api/elevenlabs/subscription");
/** What a start would generate; 409 plan_not_ready while the sheet is still being read. */
export const getPlan = (id: string, videoId: string) => request<SheetPlan>("GET", `${vid(id, videoId)}/plan`);
/** Starts a batch (or, with `pilot`, a one-conversation pilot batch whose id comes back as `video_id`). */
export const startBatch = (id: string, videoId: string, body: { credit_cap: number; stability: number; pilot: boolean }) =>
  request<{ video_id: string; credit_cap: number }>("POST", `${vid(id, videoId)}/start`, body);
export const resumeBatch = (id: string, videoId: string, creditCap?: number) =>
  request<{ video_id: string; credit_cap: number | null }>("POST", `${vid(id, videoId)}/resume`, {
    credit_cap: creditCap,
  });
/** A paused batch stops generating and goes on with the lines it has; the rest are left out of this batch. */
export const finishBatch = (id: string, videoId: string) =>
  request<{ video_id: string; skipped: number }>("POST", `${vid(id, videoId)}/finish`);
/** A new take of the line (spends credits). 402 out_of_credits, 400 tts_key_rejected, 409 batch_busy, 502 tts_failed. */
export const regenerateClip = (id: string, clipId: string, resetText: boolean) =>
  request<ReviewClip>("POST", `${clip(id, clipId)}/regenerate`, { reset_text: resetText });
/** Makes another take the clip's audio; the clip goes back to review. */
export const chooseTake = (id: string, clipId: string, take: number) =>
  request<ReviewClip>("POST", `${clip(id, clipId)}/take`, { take });

// dataset stats and export
export const getStats = (id: string) => request<DatasetStats>("GET", `${ds(id)}/stats`);
/**
 * Starts an export (202). A 409 throws ApiError whose body is `{unreviewed: n}` when clips are still
 * unreviewed: unapproved clips of the new pipeline, or legacy translated clips (retry with
 * `skip_unreviewed_translated` to export without them), or `{error}` otherwise. Progress arrives on the
 * WebSocket with stage "export".
 */
export const exportDataset = (id: string, body: ExportBody = {}) =>
  request<ExportStarted>("POST", `${ds(id)}/export`, body);
/** Queues punctuation and translation again for clips that waited on the LLM (202). */
export const retryLlm = (id: string) => request<{ ok: true }>("POST", `${ds(id)}/retry-llm`);

// settings and health
export const getSettings = () => request<AppSettings>("GET", "/api/settings");
export const putSettings = (body: SettingsUpdate) => request<AppSettings>("PUT", "/api/settings", body);
export const testLlm = () => request<LlmTestResult>("POST", "/api/settings/llm-test");
export const getHealth = () => request<Health>("GET", "/api/health");
export const getSystemLoad = () => request<SystemLoad>("GET", "/api/system");

// websocket
export function eventsUrl(id: string): string {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${window.location.host}/ws/datasets/${encodeURIComponent(id)}`;
}
