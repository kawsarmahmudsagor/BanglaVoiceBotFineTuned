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
/** Stages of an ElevenLabs TTS batch (pipeline/__init__.py EL_STAGES). */
export const EL_STAGES = ["parse", "generate", "prepare", "check", "transliterate"] as const;
export type Stage = (typeof STAGES)[number] | (typeof EL_STAGES)[number];

export type VideoStatus =
  | "fetching"
  | "awaiting_cut"
  | "queued"
  | "running"
  | "paused"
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
export type ClipFlag = "incomplete_sentence" | "unsplit" | "disagree" | "mismatch" | "not_checked" | "script_guard";
/** skipped_cap: left out when a paused batch was finished with the lines it had (a later sheet can generate it). */
export type GenState = "pending" | "done" | "failed" | "skipped_dup" | "skipped_cut" | "skipped_cap";
/** "review": a clip of the new pipeline (nothing is auto-accepted); "cer"/"auto": legacy clips. */
export type ReviewReason = "cer" | "translated" | "pending_llm" | "auto" | "disagree" | "review";

export type DatasetKind = "youtube" | "elevenlabs";
export type TtsModel = "eleven_v3" | "eleven_v4" | "eleven_v4_turbo";

export interface Dataset {
  id: string;
  name: string;
  speaker: string;
  created: number;
  kind: DatasetKind;
  /** The cloned voice of an ElevenLabs dataset; null on YouTube ones. */
  voice_id: string | null;
  voice_name: string | null;
  tts_model: TtsModel | null;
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
  /** Default "youtube"; an ElevenLabs dataset also needs voice_id and tts_model. */
  kind?: DatasetKind;
  voice_id?: string;
  voice_name?: string;
  tts_model?: TtsModel;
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
  /** Generated (ElevenLabs) clips only: the sheet line, its context, where it sits and how generation went. */
  text_src?: string | null;
  text_auto?: string | null;
  context_prev?: string | null;
  conv?: string | null;
  turn?: number | null;
  gen_state?: GenState | null;
  gen_error?: string | null;
  checked?: number | null;
  takes?: Take[];
}

/** One generated audio of a line; the chosen one is the clip's audio. */
export interface Take {
  take: number;
  seed: number;
  chosen: boolean;
  cer: number | null;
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
  tts: { key_set: boolean; model_choices: TtsModel[] };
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
  | "paused"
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
  /** "paused" event: why the batch stopped ("cap", "credits" or "key"). */
  reason?: string;
  /** generate progress: credits used so far. */
  chars_used?: number;
  summary?: Record<string, unknown>;
}

export interface StageProgress {
  done: number;
  total: number;
  /** Generate progress of an ElevenLabs batch: credits used so far. */
  chars_used?: number;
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
  /** sheet | transcript: an ElevenLabs batch from an .xlsx sheet or a .txt transcript. */
  source: "youtube" | "local" | "sheet" | "transcript";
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
  /** Batch facts of an ElevenLabs sheet; null for YouTube and local videos. */
  tts: TtsBatch | null;
}

export interface TtsBatch {
  side: "seller" | "customer" | null;
  credit_cap: number | null;
  chars_used: number;
  pause_reason: string | null;
  pilot: boolean;
  /** The batch a pilot was cut from. */
  parent: string | null;
  /** The stability the batch was started with; null before a start. */
  stability: number | null;
  lines: { total: number; done: number; failed: number; skipped: number };
}

/** GET /api/elevenlabs/voices row (cloned voices first). */
export interface Voice {
  id: string;
  name: string;
  category: string;
  languages: string[];
}

/** GET /api/elevenlabs/subscription. */
export interface Subscription {
  remaining: number;
  limit: number;
  used: number;
  reset_unix: number | null;
  tier: string;
}

/** GET .../videos/{id}/plan: what a start would generate (skipped lines excluded). */
export interface SheetPlan {
  conversations: { conv: string; lines: number; chars: number; dup: number; cut: number }[];
  lines: number;
  chars: number;
  pilot: { conv: string; lines: number; chars: number } | null;
}
