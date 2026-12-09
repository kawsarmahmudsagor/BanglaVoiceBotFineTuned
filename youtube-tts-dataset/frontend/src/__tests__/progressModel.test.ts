import { PROGRESS_STEPS, gpuTenant, isElBatch, overallPercent, prepareState, stageFraction, stepState, type StepKey } from "../studio/progressModel";
import { EL_STAGES, STAGES, type Stage, type StageProgress, type StudioVideo, type VideoState } from "../types";

type V = Pick<VideoState, "stages" | "progress" | "status" | "currentStage">;

const stagesWith = (done: Stage[]): Record<Stage, boolean> =>
  Object.fromEntries(STAGES.map((s) => [s, done.includes(s)])) as Record<Stage, boolean>;

const vid = (done: Stage[], over: Partial<V> = {}, progress: Partial<Record<Stage, StageProgress>> = {}): V => ({
  stages: stagesWith(done),
  progress,
  status: "running",
  currentStage: STAGES.find((s) => !done.includes(s)) ?? null,
  ...over,
});

const KEYS: StepKey[] = ["fetch", "clean", "speech", "transcribe", "punct", "build"];

test("the six steps cover all eleven stages with the spec weights", () => {
  expect(PROGRESS_STEPS.map((s) => s.key)).toEqual(KEYS);
  expect(PROGRESS_STEPS.map((s) => s.label)).toEqual([
    "Get video", "Clean audio", "Find speech", "Transcribe", "Punctuate", "Build clips",
  ]);
  expect(PROGRESS_STEPS.map((s) => s.weight)).toEqual([5, 15, 5, 45, 15, 15]);
  expect(PROGRESS_STEPS.flatMap((s) => s.stages)).toEqual([...STAGES]);
});

test("all stages done is 100 and every step done", () => {
  const v = vid([...STAGES], { status: "done", currentStage: null });
  expect(overallPercent(v)).toBe(100);
  for (const k of KEYS) expect(stepState(v, k)).toBe("done");
});

test("nothing done is 0", () => {
  expect(overallPercent(vid([]))).toBe(0);
});

test("download and cut done only is 5", () => {
  expect(overallPercent(vid(["download", "cut"]))).toBe(5);
});

test("transcribe_b half way with transcribe_a done is 59", () => {
  const v = vid(
    ["download", "cut", "separate", "pieces", "transcribe_a"],
    {},
    { transcribe_b: { done: 50, total: 100 } },
  );
  expect(stageFraction(v, "transcribe_b")).toBe(0.5);
  expect(stageFraction(v, "transcribe_a")).toBe(1);
  expect(stageFraction(v, "punctuate")).toBe(0);
  expect(overallPercent(v)).toBe(59);
});

test("stage fraction is clamped and ignores an unknown total", () => {
  expect(stageFraction(vid([], {}, { separate: { done: 9, total: 4 } }), "separate")).toBe(1);
  expect(stageFraction(vid([], {}, { separate: { done: 3, total: 0 } }), "separate")).toBe(0);
});

test("overall stays below 100 until every stage is done", () => {
  const v = vid(STAGES.filter((s) => s !== "punctuate"), {}, { punctuate: { done: 999, total: 1000 } });
  expect(overallPercent(v)).toBe(99);
});

test("running transcribe_b makes transcribe active and punct waiting", () => {
  const v = vid(["download", "cut", "separate", "pieces", "transcribe_a"], { currentStage: "transcribe_b" });
  expect(stepState(v, "fetch")).toBe("done");
  expect(stepState(v, "speech")).toBe("done");
  expect(stepState(v, "transcribe")).toBe("active");
  expect(stepState(v, "punct")).toBe("waiting");
  expect(stepState({ ...v, status: "queued" }, "transcribe")).toBe("active");
});

test("failed on separate makes clean failed", () => {
  const v = vid(["download", "cut"], { status: "failed", currentStage: "separate" });
  expect(stepState(v, "clean")).toBe("failed");
  expect(stepState(v, "fetch")).toBe("done");
  expect(stepState(v, "speech")).toBe("waiting");
});

test("skipped on pieces makes speech stopped and later steps waiting", () => {
  const v = vid(["download", "cut", "separate"], { status: "skipped", currentStage: "pieces" });
  expect(stepState(v, "speech")).toBe("stopped");
  expect(stepState(v, "clean")).toBe("done");
  expect(stepState(v, "transcribe")).toBe("waiting");
  expect(stepState(v, "build")).toBe("waiting");
});

test("gpu tenant labels", () => {
  expect(gpuTenant("transcribe_b")).toBe("Model B (Qwen)");
  expect(gpuTenant("transcribe_a")).toBe("Model A (Whisper)");
  expect(gpuTenant("separate")).toBe("Vocal separation model");
  expect(gpuTenant("quality")).toBe("Quality model");
  expect(gpuTenant("punctuate_pieces")).toBe("LLM (gemma)");
  expect(gpuTenant("punctuate")).toBe("LLM (gemma)");
  expect(gpuTenant("group")).toBe(null);
  expect(gpuTenant("download")).toBe(null);
  expect(gpuTenant(null)).toBe(null);
});

const studio = (over: Partial<StudioVideo> = {}): StudioVideo => ({
  id: "v1", title: "T", url: "u", source: "youtube", status: "running", error: null, warning: null,
  duration_s: 100, media_ready: true, cuts: null, removed: null,
  stages: stagesWith(["download", "cut"]), clips: { total: 9, kept: 7, flagged: 0, dropped: 2 }, tts: null,
  ...over,
});

test("prepareState falls back to the Studio video when there is no live entry", () => {
  const v = prepareState("d1", studio(), undefined);
  expect(v.progress).toEqual({});
  expect(v.currentStage).toBe("separate");
  expect(v.eta_s).toBe(null);
  expect(v.kept).toBe(7);
  expect(v.dropped).toBe(2);
  expect(v.status).toBe("running");
});

test("prepareState uses live progress with the Studio video's status and error", () => {
  const live: VideoState = {
    ...prepareState("d1", studio(), undefined),
    status: "running",
    stages: stagesWith(["download", "cut", "separate"]),
    progress: { pieces: { done: 1, total: 2 } },
    currentStage: "pieces",
    eta_s: 30,
    kept: 0,
    dropped: 0,
  };
  const v = prepareState("d1", studio({ status: "failed", error: "boom" }), live);
  expect(v.status).toBe("failed");
  expect(v.error).toBe("boom");
  expect(v.progress.pieces).toEqual({ done: 1, total: 2 });
  expect(v.currentStage).toBe("pieces");
  expect(v.stages.separate).toBe(true);
  expect(v.eta_s).toBe(30);
  expect(v.kept).toBe(7);
});

test("sheet and transcript batches are ElevenLabs batches with the ElevenLabs stage list", () => {
  expect([isElBatch({ source: "sheet" }), isElBatch({ source: "transcript" }), isElBatch({ source: "youtube" }), isElBatch({ source: "local" })])
    .toEqual([true, true, false, false]);
  const v = prepareState("d1", studio({ source: "transcript" }), undefined);
  expect(Object.keys(v.stages)).toEqual([...EL_STAGES]);
});
