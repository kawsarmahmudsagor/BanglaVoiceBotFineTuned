// Mirrors the backend shapes in youtube-tts-dataset/backend/ytds (store.py, api/*.py).

export const STAGES = [
  "download",
  "cut",
  "separate",
  "pieces",
  "transcribe_a",
  "transcribe_b",
  "punctuate_pieces",
  "group",
  "quality",
  "select",
  "punctuate",
] as const;
export type Stage = (typeof STAGES)[number];

export type VideoStatus =
  | "fetching"
  | "awaiting_cut"
  | "queued"
  | "running"
  | "done"
  | "failed"
  | "skipped";
export type ClipStatus =
  | "dropped"
  | "auto"
  | "flagged"
  | "needs_review"
  | "pending_llm"
  | "approved"
  | "rejected";
export type TextSource = "stt" | "translated";
export type DropReason = "length" | "dnsmos" | "other_speaker" | "bad_stt";
export type ClipFlag = "incomplete_sentence" | "unsplit" | "disagree";
/** "review": a clip of the new pipeline (nothing is auto-accepted); "cer"/"auto": legacy clips. */
export type ReviewReason = "cer" | "translated" | "pending_llm" | "auto" | "disagree" | "review";

export interface Dataset {
  id: string;
  name: string;
  speaker: string;
  created: number;
}

/** GET /api/datasets row. */
export interface DatasetSummary extends Dataset {
  videos: number;
}

export interface Video {
  dataset_id: string;
  id: string;
  url: string;
  title: string | null;
  channel: string | null;
  upload_date: string | null;
  duration_s: number | null;
  license: string | null;
  status: VideoStatus;
  error: string | null;
  warning: string | null;
}

/** A video as returned by GET /api/datasets/{id}. */
export interface VideoDetail extends Video {
  stages: Record<Stage, boolean>;
  kept: number;
  dropped: number;
}

export interface DatasetDetail extends Dataset {
  videos: VideoDetail[];
}

export interface CreateDatasetBody {
  name: string;
  speaker?: string;
  urls: string;
  /** Studio: create the dataset with no videos yet (urls must be empty). */
  allow_empty?: boolean;
}

export interface UrlError {
  url: string;
  error: string;
}

/** POST /api/datasets and POST /api/datasets/{id}/videos. */
export interface AddVideosResult {
  dataset_id: string;
  added: number;
  duplicates: number;
  errors: UrlError[];
}

export interface Clip {
  dataset_id: string;
  id: string;
  video_id: string;
  idx: number;
  start_s: number;
  end_s: number;
  dnsmos: number | null;
  speaker_sim: number | null;
  drop_reason: DropReason | null;
  text_a: string | null;
  text_b: string | null;
  cer: number | null;
  text_en: string | null;
  text_translated: string | null;
  text_final: string | null;
  text_source: TextSource | null;
  status: ClipStatus;
  no_punct: number;
  flag: ClipFlag | null;
  text_pick: "a" | "b" | null;
  score_a: number | null;
  score_b: number | null;
  /** Span and text before the first trim in review; null on untrimmed clips. */
  cut_from_start_s?: number | null;
  cut_from_end_s?: number | null;
  cut_from_text?: string | null;
}

export interface ReviewClip extends Clip {
  reason: ReviewReason;
  /** Position in the original video (Studio clips are cut from kept ranges). */
  orig_start_s?: number;
  orig_end_s?: number;
}

/** A clip from GET /videos/{id}/clips: reason and status are null between group and select. */
export type StudioClip = Omit<Clip, "status"> & {
  status: ClipStatus | null;
  reason: ReviewReason | null;
  orig_start_s: number;
  orig_end_s: number;
};

export interface ReviewFilters {
  reason?: ReviewReason;
  video?: string;
  status?: "flagged" | "needs_review" | "pending_llm" | "approved" | "rejected" | "auto";
}

export interface ReviewQueue {
  clips: ReviewClip[];
  remaining: number;
  reviewed: number;
}

export interface ClipPatch {
  text_final?: string;
  status?: "approved" | "rejected";
  /** Swap to this model text (text_final follows unless given). */
  text_pick?: "a" | "b";
  /** Trim: new bounds inside the clip's original span. */
  start_s?: number;
  end_s?: number;
  /** Undo the trim: original span and text back. */
  reset?: boolean;
}

export interface SplitStats {
  clips: number;
  hours: number;
}

export interface VideoStats {
  video_id: string;
  title: string | null;
  status: VideoStatus;
  clips_kept: number;
  hours_kept: number;
  dropped: Record<string, number>;
}

export interface DatasetStats {
  clips_kept: number;
  hours_kept: number;
  dropped: Record<string, number>;
  videos: VideoStats[];
  splits: Record<"train" | "val" | "test", SplitStats>;
}

export interface ExportBody {
  out_dir?: string;
  /** Export without the unreviewed translated clips instead of answering 409. */
  skip_unreviewed_translated?: boolean;
}

export interface ExportStarted {
  out_dir: string;
}

/** `summary` of the export stage_done event (exporter.export_dataset). */
export interface ExportSummary {
  out_dir: string;
  clips: number;
  hours: number;
  process_error: number;
  empty_text_excluded: number;
  validation_dropped: number;
  unreviewed_translated_skipped: number;
}

/** The dataset's export as seen through WebSocket events with stage "export". */
export interface ExportState {
  status: "idle" | "running" | "done" | "failed";
  done: number;
  total: number;
  summary: ExportSummary | null;
  error: string | null;
}

export interface Thresholds {
  min_bn_ratio: number;
  min_chars_per_s: number;
  max_chars_per_s: number;
  max_word_repeat: number;
  dnsmos_min: number;
  speaker_sim_min: number;
  clip_min_s: number;
  clip_max_s: number;
  piece_max_s: number;
  piece_gap_s: number;
  tail_min_s: number;
  end_pause_s: number;
  disagree_cer: number;
  tie_margin: number;
  demucs_segment_s: number;
}

export interface StageModels {
  separate: string;
  vad: string;
  dnsmos: string;
  speaker: string;
  model_a: string;
  model_b: string;
  llm: string;
}

export interface ModelOption {
  id: string;
  label: string;
  available: boolean;
  expected: string;
}

export interface ModelSlotInfo {
  current: string;
  options: ModelOption[];
}

export interface AppSettings {
  thresholds: Thresholds;
  cookies_path: string;
  llm_host: string;
  llm_model: string;
  /** "local" or "vm" when LLM_GPU in .env picks the LLM's machine (host and model are then read-only); "" otherwise. */
  llm_gpu: string;
  models: StageModels;
  transcription: { a: ModelSlotInfo; b: ModelSlotInfo };
  stt: SttStatus;
}

export type SttProvider = "local" | "elevenlabs";

/** STT provider and ElevenLabs key counts (the keys themselves never leave the server). */
export interface SttStatus {
  provider: SttProvider;
  keys: number;
  exhausted: number;
  dead: number;
  model: string;
}

export interface SettingsUpdate {
  thresholds?: Thresholds;
  /** "" clears it. */
  cookies_path?: string;
  llm_host?: string;
  llm_model?: string;
  model_a?: string;
  model_b?: string;
  stt_provider?: SttProvider;
}

export interface LlmTestResult {
  ok: boolean;
  error?: string;
}

export interface Health {
  llm_ok: boolean;
  cuda: boolean;
  ffmpeg: boolean;
}

/** GET /api/system: machine load for the top bar. GPU fields are null when the driver reports N/A. */
export interface GpuLoad {
  name: string;
  util_pct: number | null;
  mem_used_gb: number | null;
  mem_total_gb: number | null;
  temp_c: number | null;
}

export interface SystemLoad {
  cpu_pct: number;
  ram_used_gb: number;
  ram_total_gb: number;
  gpus: GpuLoad[];
}

export type JobEventType =
  | "progress"
  | "stage_done"
  | "stage_failed"
  | "video_done"
  | "log"
  | "llm_status";

/** WebSocket event on /ws/datasets/{id}. Export events use stage "export" and no video_id. */
export interface JobEvent {
  type: JobEventType;
  dataset_id: string;
  video_id?: string;
  stage?: Stage | "export";
  done?: number;
  total?: number;
  eta_s?: number | null;
  /** transcribe_a/b progress: which STT is working ("elevenlabs" or the "local" models). */
  source?: "elevenlabs" | "local";
  message?: string | null;
  error?: string;
  summary?: Record<string, unknown>;
}

export interface StageProgress {
  done: number;
  total: number;
}

/** A video in the Jobs table: the REST snapshot plus live progress from events. */
export interface VideoState extends VideoDetail {
  progress: Partial<Record<Stage, StageProgress>>;
  currentStage: Stage | null;
  eta_s: number | null;
  /** From transcribe progress events: ElevenLabs ran, and the local models then took over (fallback). */
  stt?: { elevenlabs: boolean; fallback: boolean };
}

/** A video in GET /api/datasets/{id}/studio/videos. */
export interface StudioVideo {
  id: string;
  title: string | null;
  url: string;
  source: "youtube" | "local";
  status: VideoStatus;
  error: string | null;
  warning: string | null;
  duration_s: number | null;
  media_ready: boolean;
  /** Kept parts the pipeline ran on (joined with no gap). */
  cuts: [number, number][] | null;
  /** The ranges the user deleted (merged); null = not started from the Studio yet. */
  removed: [number, number][] | null;
  stages: Record<Stage, boolean>;
  clips: { total: number; kept: number; flagged: number; dropped: number };
}
