import { EL_STAGES, STAGES, type Stage, type StudioVideo, type VideoState } from "../types";

/** The six user-facing steps of the Prepare screen; each groups backend stages (spec §5). */
export type StepKey =
  | "fetch" | "clean" | "speech" | "transcribe" | "punct" | "build" // YouTube and uploaded videos
  | "parse" | "generate" | "prepare" | "check" | "transliterate"; // ElevenLabs batches
export type StepState = "done" | "active" | "failed" | "stopped" | "waiting";

export interface ProgressStep {
  key: StepKey;
  label: string;
  stages: Stage[];
  weight: number;
}

export const PROGRESS_STEPS: ProgressStep[] = [
  { key: "fetch", label: "Get video", stages: ["download", "cut"], weight: 5 },
  { key: "clean", label: "Clean audio", stages: ["separate"], weight: 15 },
  { key: "speech", label: "Find speech", stages: ["pieces"], weight: 5 },
  { key: "transcribe", label: "Transcribe", stages: ["transcribe_a", "transcribe_b"], weight: 45 },
  { key: "punct", label: "Punctuate", stages: ["punctuate_pieces"], weight: 15 },
  { key: "build", label: "Build clips", stages: ["group", "quality", "select", "punctuate"], weight: 15 },
];

/** An ElevenLabs batch: generated from an .xlsx sheet or a .txt transcript. */
export function isElBatch(v: { source: string }): boolean {
  return v.source === "sheet" || v.source === "transcript";
}

/** The five steps of an ElevenLabs batch. */
export const EL_PROGRESS_STEPS: ProgressStep[] = [
  { key: "parse", label: "Read file", stages: ["parse"], weight: 5 },
  { key: "generate", label: "Generate", stages: ["generate"], weight: 70 },
  { key: "prepare", label: "Prepare", stages: ["prepare"], weight: 5 },
  { key: "check", label: "Scribe check", stages: ["check"], weight: 15 },
  { key: "transliterate", label: "Bangla script", stages: ["transliterate"], weight: 5 },
];

type Progressish = Pick<VideoState, "stages" | "progress"> & Partial<Pick<VideoState, "stt">>;
type Stateish = Pick<VideoState, "stages" | "progress" | "status" | "currentStage">;

const stepOf = (steps: ProgressStep[], key: StepKey) => steps.find((s) => s.key === key)!;

/** 0..1: done = 1, else progress.done / total, else 0. */
export function stageFraction(v: Progressish, s: Stage): number {
  if (v.stages?.[s]) return 1;
  const p = v.progress[s];
  if (!p || !(p.total > 0)) return 0;
  return Math.min(1, Math.max(0, p.done / p.total));
}

/** ElevenLabs alone (no local fallback): there is no model B, so transcribe_b is not shown or counted. */
const scribeOnly = (v: Partial<Pick<VideoState, "stt">>) => Boolean(v.stt?.elevenlabs && !v.stt.fallback);

/** The step's stages that the screen shows and counts. */
export function visibleStages(v: Partial<Pick<VideoState, "stt">>, key: StepKey, steps: ProgressStep[] = PROGRESS_STEPS): Stage[] {
  const { stages } = stepOf(steps, key);
  return scribeOnly(v) ? stages.filter((s) => s !== "transcribe_b") : stages;
}

/** Mean of the step's (visible) stage fractions. */
export function stepFraction(v: Progressish, key: StepKey, steps: ProgressStep[] = PROGRESS_STEPS): number {
  const stages = visibleStages(v, key, steps);
  return stages.reduce((sum, s) => sum + stageFraction(v, s), 0) / stages.length;
}

/** Weighted overall percent (integer); 100 only when every stage is done. */
export function overallPercent(v: Progressish, steps: ProgressStep[] = PROGRESS_STEPS): number {
  const all = steps.every((st) => st.stages.every((s) => v.stages?.[s]));
  if (all) return 100;
  const total = steps.reduce((sum, st) => sum + st.weight * stepFraction(v, st.key, steps), 0);
  return Math.min(99, Math.round(total));
}

export function stepState(v: Stateish, key: StepKey, steps: ProgressStep[] = PROGRESS_STEPS): StepState {
  const { stages } = stepOf(steps, key);
  if (stages.every((s) => v.stages?.[s])) return "done";
  if (!v.currentStage || !stages.includes(v.currentStage)) return "waiting";
  switch (v.status) {
    case "running":
    case "queued":
      return "active";
    case "failed":
      return "failed";
    case "skipped":
    case "paused": // a batch that stopped on its credit cap, credits or key
      return "stopped";
    default:
      return "waiting";
  }
}

const GPU_TENANT: Partial<Record<Stage, string>> = {
  separate: "Vocal separation model",
  transcribe_a: "Model A (Whisper)",
  transcribe_b: "Model B (Qwen)",
  quality: "Quality model",
  punctuate_pieces: "LLM (gemma)",
  punctuate: "LLM (gemma)",
};

/** What holds the GPU during a stage; null for CPU-only stages. ElevenLabs runs in the cloud, not on the GPU. */
export function gpuTenant(stage: Stage | null, v: Partial<Pick<VideoState, "stt">> = {}): string | null {
  if (scribeOnly(v) && (stage === "transcribe_a" || stage === "transcribe_b")) return "ElevenLabs Scribe (cloud)";
  return (stage && GPU_TENANT[stage]) ?? null;
}

/** Stages whose progress counts items (n/N); the others report a percentage. Same units as ProgressRow. */
const COUNT_UNIT: Partial<Record<Stage, string>> = {
  transcribe_a: "pieces",
  transcribe_b: "pieces",
  punctuate_pieces: "pieces",
  punctuate: "clips",
};

/** Sub-bar text: "n/N pieces|clips" or "n%"; "done" or "" when there is no count. */
export function stageMeasure(v: Progressish, s: Stage): string {
  const p = v.progress[s];
  const unit = COUNT_UNIT[s];
  if (p && p.total > 0) {
    return unit ? `${p.done}/${p.total} ${unit}` : `${Math.round(stageFraction(v, s) * 100)}%`;
  }
  return v.stages?.[s] ? "done" : "";
}

export const SUB_LABEL: Record<Stage, string> = {
  download: "Download",
  cut: "Cut",
  separate: "Separate vocals",
  pieces: "Speech pieces",
  transcribe_a: "Model A",
  transcribe_b: "Model B",
  punctuate_pieces: "Punctuate pieces",
  group: "Group",
  quality: "Quality",
  select: "Pick text",
  punctuate: "Punctuate clips",
  parse: "Read file",
  generate: "Generate voice",
  prepare: "Prepare audio",
  check: "Check speech",
  transliterate: "Transliterate",
};

/** A sub-bar's label: ElevenLabs Scribe, or the local models marked as the fallback after it. */
export function subLabel(v: Partial<Pick<VideoState, "stt">>, s: Stage): string {
  if (s === "transcribe_a" && scribeOnly(v)) return "ElevenLabs Scribe";
  if ((s === "transcribe_a" || s === "transcribe_b") && v.stt?.fallback) return `${SUB_LABEL[s]} (local fallback)`;
  return SUB_LABEL[s];
}

/**
 * The VideoState the Prepare screen draws. Live progress comes from the job events when they have this video;
 * status, error and clip counts come from the Studio video (reloaded on every stage change), so the screen
 * agrees with the step the Studio shows. Without a live entry: no progress, the first unfinished stage, no ETA.
 */
export function prepareState(datasetId: string, video: StudioVideo, live: VideoState | undefined): VideoState {
  const names = isElBatch(video) ? EL_STAGES : STAGES;
  const stages = Object.fromEntries(
    names.map((s) => [s, Boolean(video.stages?.[s] || live?.stages?.[s])]),
  ) as Record<Stage, boolean>;
  return {
    dataset_id: datasetId,
    id: video.id,
    url: video.url,
    title: video.title,
    channel: live?.channel ?? null,
    upload_date: live?.upload_date ?? null,
    duration_s: video.duration_s,
    license: live?.license ?? null,
    status: video.status,
    error: video.error,
    warning: video.warning,
    stages,
    kept: Math.max(video.clips.kept, live?.kept ?? 0),
    dropped: Math.max(video.clips.dropped, live?.dropped ?? 0),
    progress: live?.progress ?? {},
    currentStage: live?.currentStage ?? names.find((s) => !stages[s]) ?? null,
    eta_s: live?.eta_s ?? null,
    stt: live?.stt,
  };
}
