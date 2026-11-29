import { STEP_LABEL, STEP_ORDER, studioStep } from "../studio/steps";
import type { StudioVideo, VideoStatus } from "../types";

const video = (status: VideoStatus): StudioVideo => ({
  id: "v1", title: "T", url: "u", source: "youtube", status, error: null, warning: null,
  duration_s: 100, media_ready: true, cuts: null, removed: null,
  stages: {} as StudioVideo["stages"], clips: { total: 0, kept: 0, flagged: 0, dropped: 0 },
});

test("no video selected is import", () => {
  expect(studioStep(null, false, "edit", false)).toBe("import");
  expect(studioStep(null, false, "preview", true)).toBe("import");
});

test("an upload in flight is import, whatever is selected", () => {
  expect(studioStep(null, true, "edit", false)).toBe("import");
  expect(studioStep(video("done"), true, "edit", true)).toBe("import");
});

test("fetching is import", () => {
  expect(studioStep(video("fetching"), false, "edit", false)).toBe("import");
});

test("awaiting_cut follows the local view", () => {
  expect(studioStep(video("awaiting_cut"), false, "edit", false)).toBe("edit");
  expect(studioStep(video("awaiting_cut"), false, "preview", false)).toBe("preview");
  expect(studioStep(video("awaiting_cut"), false, "preview", true)).toBe("preview");
});

test.each(["queued", "running", "failed", "skipped"] as const)("%s is prepare", (s) => {
  expect(studioStep(video(s), false, "edit", false)).toBe("prepare");
  expect(studioStep(video(s), false, "preview", false)).toBe("prepare");
});

test("done is review, or export when asked", () => {
  expect(studioStep(video("done"), false, "edit", false)).toBe("review");
  expect(studioStep(video("done"), false, "edit", true)).toBe("export");
});

test("wantExport is ignored on a video that is not done", () => {
  expect(studioStep(video("running"), false, "edit", true)).toBe("prepare");
  expect(studioStep(video("awaiting_cut"), false, "edit", true)).toBe("edit");
});

test("the six steps in order with sentence-case labels", () => {
  expect(STEP_ORDER).toEqual(["import", "edit", "preview", "prepare", "review", "export"]);
  expect(STEP_ORDER.map((s) => STEP_LABEL[s])).toEqual(["Import", "Edit", "Preview", "Prepare", "Review", "Export"]);
});
