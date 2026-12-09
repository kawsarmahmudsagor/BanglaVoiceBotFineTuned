import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { vi } from "vitest";
import { StudioWorkspace as Studio } from "../studio/StudioApp";
import * as api from "../api";
import type { DatasetSummary, StudioClip, StudioVideo } from "../types";
import type { JobEvents } from "../useJobEvents";

vi.mock("../api", async (orig) => {
  const real = await orig<typeof import("../api")>();
  return {
    ...real,
    listStudioVideos: vi.fn(),
    addStudioUrl: vi.fn(),
    uploadStudioFile: vi.fn(),
    startStudioVideo: vi.fn(),
    studioMediaUrl: vi.fn(() => "/media/v1"),
    createDataset: vi.fn(),
    skipVideo: vi.fn(),
    retryVideo: vi.fn(),
    getVideoClips: vi.fn(),
    getStats: vi.fn(),
    deleteVideo: vi.fn(),
    getPlan: vi.fn(),
    getSubscription: vi.fn(),
    startBatch: vi.fn(),
    resumeBatch: vi.fn(),
  };
});
vi.mock("../components/Waveform", () => ({ Waveform: () => <div data-testid="waveform" /> }));
vi.mock("../useJobEvents", () => ({
  useJobEvents: (): JobEvents => ({
    videos: [], connected: true, log: [], refresh: () => {},
    exportState: { status: "idle", done: 0, total: 0, summary: null, error: null }, markExportStarted: () => {},
  }),
}));

const dataset: DatasetSummary = { id: "d1", name: "D", speaker: "s", created: 0, kind: "youtube", voice_id: null, voice_name: null, tts_model: null, videos: 1 };
const stages = {} as StudioVideo["stages"];
const base: StudioVideo = {
  id: "v1", title: "Video one", url: "u", source: "youtube", status: "awaiting_cut", error: null, warning: null,
  duration_s: 100, media_ready: true, cuts: null, removed: null, stages, clips: { total: 0, kept: 0, flagged: 0, dropped: 0 }, tts: null,
};

function renderStudio() {
  return render(
    <Studio dataset={dataset} datasets={[dataset]} onSelectDataset={() => {}} onDatasetCreated={() => {}} />,
  );
}

test("awaiting_cut shows the video and posts the merged deleted ranges on Start", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, removed: [[5, 8], [1, 3], [7, 10]] }]);
  vi.mocked(api.startStudioVideo).mockResolvedValue({ ok: true, cuts: [], removed: [] });
  const { container } = renderStudio();
  await screen.findByRole("button", { name: "Preview edited video" });
  expect(container.querySelector("video")?.getAttribute("src")).toBe("/media/v1");
  fireEvent.click(screen.getByRole("button", { name: "Preview edited video" }));
  expect(api.startStudioVideo).not.toHaveBeenCalled();
  fireEvent.click(await screen.findByRole("button", { name: "Prepare TTS dataset" }));
  await waitFor(() => expect(api.startStudioVideo).toHaveBeenCalledWith("d1", "v1", [[1, 3], [5, 10]]));
});

async function openCut(removed: [number, number][] | null = null, over: Partial<StudioVideo> = {}) {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, removed, ...over }]);
  const r = renderStudio();
  await screen.findByRole("button", { name: "Preview edited video" });
  return r;
}

test("Preview edited video shows the preview step without calling the server; Back keeps the ranges", async () => {
  vi.mocked(api.startStudioVideo).mockClear();
  const { container } = await openCut([[10, 30]]);
  fireEvent.click(screen.getByRole("button", { name: "Preview edited video" }));
  expect(api.startStudioVideo).not.toHaveBeenCalled();
  expect(screen.getByText("This is the video that will be turned into the dataset. Joins are where you removed something.")).toBeTruthy();
  expect(screen.getByText("Deleted 0:20 · Remaining 1:20 of 1:40 · 1 join")).toBeTruthy();
  expect(screen.getByText("0:00 / 1:20")).toBeTruthy();
  expect(container.querySelector("video")?.hasAttribute("controls")).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "Back to editing" }));
  expect(screen.getByText("Mark the parts to remove. Everything else is split into 15–25 s clips.")).toBeTruthy();
  expect((screen.getByLabelText("Start of deleted range 1") as HTMLInputElement).value).toBe("10");
  expect((screen.getByLabelText("End of deleted range 1") as HTMLInputElement).value).toBe("30");
});

test("a 422 from Prepare shows its error text", async () => {
  vi.mocked(api.startStudioVideo).mockRejectedValue(new api.ApiError(422, { detail: "Nothing left to process" }));
  await openCut();
  fireEvent.click(screen.getByRole("button", { name: "Preview edited video" }));
  fireEvent.click(screen.getByRole("button", { name: "Prepare TTS dataset" }));
  expect((await screen.findByRole("alert")).textContent).toContain("Nothing left to process");
});

test("without media the preview step is the summary only", async () => {
  const { container } = await openCut([[0, 10]], { media_ready: false });
  fireEvent.click(screen.getByRole("button", { name: "Preview edited video" }));
  expect(container.querySelector("video")).toBeNull();
  expect(screen.getByText("Deleted 0:10 · Remaining 1:30 of 1:40 · 0 joins")).toBeTruthy();
  expect(screen.getByRole("button", { name: "Prepare TTS dataset" })).toBeTruthy();
});

test("preview player jumps over deleted parts and maps the scrubber to original time", async () => {
  const { container } = await openCut([[10, 20]]);
  fireEvent.click(screen.getByRole("button", { name: "Preview edited video" }));
  const video = container.querySelector("video") as HTMLVideoElement;
  Object.defineProperty(video, "paused", { configurable: true, get: () => false });
  video.currentTime = 12;
  fireEvent.timeUpdate(video);
  expect(video.currentTime).toBe(20);
  expect(screen.getByText("0:10 / 1:30")).toBeTruthy();
  fireEvent.change(screen.getByRole("slider"), { target: { value: "15" } });
  expect(video.currentTime).toBe(25);
  expect(container.querySelectorAll(".preview__join")).toHaveLength(1);
});

test("a deleted tail stops the preview instead of looping", async () => {
  const { container } = await openCut([[90, 100]]);
  fireEvent.click(screen.getByRole("button", { name: "Preview edited video" }));
  const video = container.querySelector("video") as HTMLVideoElement;
  Object.defineProperty(video, "paused", { configurable: true, get: () => false });
  Object.defineProperty(video, "duration", { configurable: true, get: () => 100 });
  const pause = vi.fn();
  video.pause = pause;
  video.currentTime = 95;
  fireEvent.timeUpdate(video);
  expect(pause).toHaveBeenCalled();
  expect(video.currentTime).toBe(95);
});

function timeAt(video: HTMLVideoElement, t: number) {
  video.currentTime = t;
  fireEvent.timeUpdate(video);
}
const segs = (c: HTMLElement) => c.querySelectorAll(".segs__seg");

test("Split at the playhead creates two segments", async () => {
  const { container } = await openCut();
  expect(segs(container)).toHaveLength(1);
  timeAt(container.querySelector("video") as HTMLVideoElement, 30);
  fireEvent.click(screen.getByRole("button", { name: "Split" }));
  expect(segs(container)).toHaveLength(2);
  fireEvent.click(screen.getByRole("button", { name: "Split" })); // same point again: ignored
  expect(segs(container)).toHaveLength(2);
});

test("Delete segment adds its range; Restore segment removes it", async () => {
  const { container } = await openCut();
  timeAt(container.querySelector("video") as HTMLVideoElement, 30);
  fireEvent.click(screen.getByRole("button", { name: "Split" }));
  fireEvent.click(segs(container)[1]);
  fireEvent.click(screen.getByRole("button", { name: "Delete segment" }));
  expect((screen.getByLabelText("Start of deleted range 1") as HTMLInputElement).value).toBe("30");
  expect((screen.getByLabelText("End of deleted range 1") as HTMLInputElement).value).toBe("100");
  expect(segs(container)[1].className).toContain("segs__seg--deleted");
  fireEvent.click(screen.getByRole("button", { name: "Restore segment" }));
  expect(screen.queryByLabelText("Start of deleted range 1")).toBeNull();
});

test("Split inside a deleted range is ignored", async () => {
  const { container } = await openCut([[10, 20]]);
  timeAt(container.querySelector("video") as HTMLVideoElement, 15);
  fireEvent.click(screen.getByRole("button", { name: "Split" }));
  expect(segs(container)).toHaveLength(1);
});

test("Live preview off does not skip deleted parts", async () => {
  const { container } = await openCut([[10, 20]]);
  const video = container.querySelector("video") as HTMLVideoElement;
  Object.defineProperty(video, "paused", { configurable: true, get: () => false });
  const toggle = screen.getByLabelText("Live preview") as HTMLInputElement;
  expect(toggle.checked).toBe(true);
  fireEvent.click(toggle);
  timeAt(video, 12);
  expect(video.currentTime).toBe(12);
  fireEvent.click(toggle);
  timeAt(video, 12);
  expect(video.currentTime).toBe(20);
});

test("keyboard: S splits, Delete deletes the selected segment", async () => {
  const { container } = await openCut();
  timeAt(container.querySelector("video") as HTMLVideoElement, 40);
  fireEvent.keyDown(document.body, { key: "s" });
  expect(segs(container)).toHaveLength(2);
  fireEvent.click(segs(container)[0]);
  fireEvent.keyDown(screen.getByTestId("segments"), { key: "Delete" });
  expect((screen.getByLabelText("End of deleted range 1") as HTMLInputElement).value).toBe("40");
});

test("playing preview skips deleted ranges", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, removed: [[10, 20]] }]);
  const { container } = renderStudio();
  await screen.findByRole("button", { name: "Preview edited video" });
  const video = container.querySelector("video") as HTMLVideoElement;
  Object.defineProperty(video, "paused", { configurable: true, get: () => false });
  video.currentTime = 12;
  fireEvent.timeUpdate(video);
  expect(video.currentTime).toBe(20);
  video.currentTime = 15;
  fireEvent.seeked(video);
  expect(video.currentTime).toBe(20);
  video.currentTime = 25;
  fireEvent.timeUpdate(video);
  expect(video.currentTime).toBe(25);
});

test("a deleted range reaching the end pauses instead of seeking", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, removed: [[90, 100]] }]);
  const { container } = renderStudio();
  await screen.findByRole("button", { name: "Preview edited video" });
  const video = container.querySelector("video") as HTMLVideoElement;
  let paused = false;
  Object.defineProperty(video, "paused", { configurable: true, get: () => paused });
  Object.defineProperty(video, "duration", { configurable: true, get: () => 100 });
  const pause = vi.fn(() => {
    paused = true;
  });
  video.pause = pause;
  video.currentTime = 95;
  fireEvent.timeUpdate(video);
  expect(pause).toHaveBeenCalled();
  expect(video.currentTime).toBe(95);
  fireEvent.timeUpdate(video);
  expect(pause).toHaveBeenCalledTimes(1);
});

test("paused preview can sit inside a deleted range", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, removed: [[10, 20]] }]);
  const { container } = renderStudio();
  await screen.findByRole("button", { name: "Preview edited video" });
  const video = container.querySelector("video") as HTMLVideoElement;
  video.currentTime = 12;
  fireEvent.seeked(video);
  expect(video.currentTime).toBe(12);
});

test("fetching row shows a progress bar", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, status: "fetching" }]);
  renderStudio();
  expect(await screen.findByRole("progressbar")).toBeTruthy();
});

test("dropping a file uploads it", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([]);
  vi.mocked(api.uploadStudioFile).mockResolvedValue({ video_id: "v9" });
  renderStudio();
  const file = new File(["x"], "clip.mp4", { type: "video/mp4" });
  fireEvent.drop(await screen.findByTestId("dropzone"), { dataTransfer: { files: [file] } });
  await waitFor(() => expect(api.uploadStudioFile).toHaveBeenCalledWith("d1", file, expect.any(Function)));
});

test("switching dataset while the first list is pending never shows the old rows", async () => {
  const d2: DatasetSummary = { ...dataset, id: "d2", name: "D2" };
  let resolveOld: (v: StudioVideo[]) => void = () => {};
  vi.mocked(api.listStudioVideos).mockImplementation((id: string) =>
    id === "d1" ? new Promise((r) => (resolveOld = r)) : Promise.resolve([]),
  );
  const ui = (d: DatasetSummary) => (
    <Studio dataset={d} datasets={[dataset, d2]} onSelectDataset={() => {}} onDatasetCreated={() => {}} />
  );
  const { rerender } = render(ui(dataset));
  rerender(ui(d2));
  await waitFor(() => expect(api.listStudioVideos).toHaveBeenCalledWith("d2"));
  resolveOld([{ ...base, title: "OLD ROW" }]);
  await new Promise((r) => setTimeout(r, 20));
  expect(screen.queryByText("OLD ROW")).toBeNull();
});

test("an upload finishing after a dataset switch does not select or keep progress", async () => {
  const d2: DatasetSummary = { ...dataset, id: "d2", name: "D2" };
  vi.mocked(api.listStudioVideos).mockResolvedValue([]);
  let finish: (v: { video_id: string }) => void = () => {};
  vi.mocked(api.uploadStudioFile).mockImplementation(() => new Promise((r) => (finish = r)));
  const ui = (d: DatasetSummary) => (
    <Studio dataset={d} datasets={[dataset, d2]} onSelectDataset={() => {}} onDatasetCreated={() => {}} />
  );
  const { rerender } = render(ui(dataset));
  const file = new File(["x"], "clip.mp4", { type: "video/mp4" });
  fireEvent.drop(await screen.findByTestId("dropzone"), { dataTransfer: { files: [file] } });
  await screen.findByText("Uploading clip.mp4");
  rerender(ui(d2));
  await waitFor(() => expect(screen.queryByText("Uploading clip.mp4")).toBeNull());
  finish({ video_id: "v9" });
  await new Promise((r) => setTimeout(r, 20));
  expect(screen.getByText(/Paste a YouTube link/)).toBeTruthy();
});

test("Split uses the live player time, not the last timeupdate", async () => {
  const { container } = await openCut();
  const video = container.querySelector("video") as HTMLVideoElement;
  video.currentTime = 45; // no timeupdate fired yet
  fireEvent.click(screen.getByRole("button", { name: "Split" }));
  fireEvent.click(segs(container)[0]);
  fireEvent.click(screen.getByRole("button", { name: "Delete segment" }));
  expect((screen.getByLabelText("End of deleted range 1") as HTMLInputElement).value).toBe("45");
});

test("Back to editing restores the playhead on the new video; errors clear when switching steps", async () => {
  vi.mocked(api.startStudioVideo).mockRejectedValue(new api.ApiError(422, { detail: "boom" }));
  const { container } = await openCut();
  timeAt(container.querySelector("video") as HTMLVideoElement, 33);
  fireEvent.click(screen.getByRole("button", { name: "Preview edited video" }));
  fireEvent.click(screen.getByRole("button", { name: "Prepare TTS dataset" }));
  await screen.findByRole("alert");
  fireEvent.click(screen.getByRole("button", { name: "Back to editing" }));
  expect(screen.queryByRole("alert")).toBeNull();
  const video = container.querySelector("video") as HTMLVideoElement;
  fireEvent.loadedMetadata(video);
  expect(video.currentTime).toBe(33);
  fireEvent.click(screen.getByRole("button", { name: "Preview edited video" }));
  expect(screen.queryByRole("alert")).toBeNull();
});

test("while playing, an animation-frame loop skips deleted parts", async () => {
  const frames: FrameRequestCallback[] = [];
  vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => frames.push(cb));
  vi.stubGlobal("cancelAnimationFrame", () => {});
  try {
    const { container } = await openCut([[10, 20]]);
    const video = container.querySelector("video") as HTMLVideoElement;
    Object.defineProperty(video, "paused", { configurable: true, get: () => false });
    video.currentTime = 11;
    fireEvent.play(video);
    frames.shift()?.(0);
    expect(video.currentTime).toBe(20);
  } finally {
    vi.unstubAllGlobals();
  }
});

const currentStep = (c: HTMLElement) => c.querySelector('[aria-current="step"]')?.textContent;

test("step header follows the video: Edit, then Preview via the stepper, and back", async () => {
  const { container } = await openCut([[10, 30]]);
  expect(currentStep(container)).toBe("2Edit");
  const steps = () => within(screen.getByRole("navigation", { name: "Steps" }));
  fireEvent.click(steps().getByRole("button", { name: /^Preview/ }));
  expect(currentStep(container)).toBe("3Preview");
  expect(screen.getByRole("button", { name: "Prepare TTS dataset" })).toBeTruthy();
  fireEvent.click(steps().getByRole("button", { name: /^Edit/ }));
  expect(currentStep(container)).toBe("2Edit");
  expect((screen.getByLabelText("Start of deleted range 1") as HTMLInputElement).value).toBe("10");
});

test("Export dataset is disabled without a done video and opens the export step for one", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([base]);
  const first = renderStudio();
  await screen.findByRole("button", { name: "Preview edited video" });
  expect((screen.getByRole("button", { name: "Export dataset" }) as HTMLButtonElement).disabled).toBe(true);
  first.unmount();

  vi.mocked(api.getVideoClips).mockResolvedValue([]);
  vi.mocked(api.getStats).mockResolvedValue({
    clips_kept: 0, hours_kept: 0, dropped: {}, videos: [],
    splits: { train: { clips: 0, hours: 0 }, val: { clips: 0, hours: 0 }, test: { clips: 0, hours: 0 } },
  });
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, id: "v2", title: "Done one", status: "done" }, base]);
  const { container } = renderStudio();
  await screen.findByRole("button", { name: "Preview edited video" }); // newest (awaiting_cut) is open
  fireEvent.click(screen.getByRole("button", { name: "Export dataset" }));
  expect(await screen.findByRole("heading", { name: "Export the dataset" })).toBeTruthy();
  expect(currentStep(container)).toBe("6Export");
  fireEvent.click(screen.getByRole("button", { name: "Back to review" }));
  expect(currentStep(container)).toBe("5Review");
});

test("a running video shows the prepare stage with Stop; failed shows Retry", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, status: "running" }]);
  vi.mocked(api.skipVideo).mockResolvedValue({ ok: true });
  const { container, unmount } = renderStudio();
  fireEvent.click(await screen.findByRole("button", { name: "Stop" }));
  await waitFor(() => expect(api.skipVideo).toHaveBeenCalledWith("d1", "v1"));
  expect(currentStep(container)).toBe("4Prepare");
  unmount();
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, status: "failed", error: "GPU out of memory" }]);
  vi.mocked(api.retryVideo).mockResolvedValue({ ok: true });
  renderStudio();
  expect((await screen.findByRole("alert")).textContent).toContain("GPU out of memory");
  fireEvent.click(screen.getByRole("button", { name: "Retry" }));
  await waitFor(() => expect(api.retryVideo).toHaveBeenCalledWith("d1", "v1"));
});

test("New dataset popover creates the dataset with the same call", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([]);
  vi.mocked(api.createDataset).mockResolvedValue({ dataset_id: "d9", added: 0, duplicates: 0, errors: [] });
  const created = vi.fn();
  render(<Studio dataset={dataset} datasets={[dataset]} onSelectDataset={() => {}} onDatasetCreated={created} />);
  fireEvent.click(screen.getByRole("button", { name: "New dataset" }));
  fireEvent.change(screen.getByLabelText("Name"), { target: { value: " Voice " } });
  fireEvent.click(screen.getByRole("button", { name: "Create dataset" }));
  await waitFor(() => expect(created).toHaveBeenCalledWith("d9"));
  expect(api.createDataset).toHaveBeenCalledWith({ name: "Voice", speaker: undefined, urls: "", allow_empty: true });
  expect(screen.queryByRole("dialog")).toBeNull();
});

test("a duplicate YouTube URL (409) opens the existing video", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, id: "v0", title: "Old", status: "done" }, base]);
  vi.mocked(api.getVideoClips).mockResolvedValue([]);
  vi.mocked(api.addStudioUrl).mockRejectedValue(new api.ApiError(409, { detail: { video_id: "v0" } }));
  const { container } = renderStudio();
  await screen.findByRole("button", { name: "Preview edited video" });
  fireEvent.change(screen.getByLabelText("YouTube URL"), { target: { value: "https://youtu.be/x" } });
  fireEvent.click(screen.getByRole("button", { name: "Add" }));
  await waitFor(() => expect(currentStep(container)).toBe("5Review"));
  expect((screen.getByLabelText("YouTube URL") as HTMLInputElement).value).toBe("");
});

test("the rail shows approved/total for the open done video and the clip count for the others", async () => {
  const clip = (i: number, status: StudioClip["status"]): StudioClip => ({
    dataset_id: "d1", id: `v1_${i}`, video_id: "v1", idx: i, start_s: 0, end_s: 16, dnsmos: 3, speaker_sim: 0.8,
    drop_reason: status === "dropped" ? "length" : null, text_a: `a${i}`, text_b: null, cer: null, text_en: null,
    text_translated: null, text_final: `final${i}`, text_source: "stt", status, no_punct: 0, flag: null,
    text_pick: "a", score_a: 0.9, score_b: null, reason: "review", orig_start_s: 0, orig_end_s: 16,
  });
  vi.mocked(api.getVideoClips).mockResolvedValue([clip(0, "approved"), clip(1, "needs_review"), clip(2, "dropped")]);
  const done = { ...base, status: "done" as const, clips: { total: 9, kept: 7, flagged: 0, dropped: 2 } };
  vi.mocked(api.listStudioVideos).mockResolvedValue([
    { ...done, id: "v2", title: "Older one" },
    { ...done, id: "v1", title: "Newest one" },
  ]);
  renderStudio();
  const rail = within(screen.getByRole("complementary", { name: "Videos" }));
  const item = (title: string) => rail.getByText(title).closest("button")!;
  await waitFor(() => expect(item("Newest one").textContent).toContain("1/2 approved"));
  expect(item("Older one").textContent).toContain("7 clips");
  expect(item("Older one").textContent).not.toContain("approved");
});

test("the review step has one Export dataset button and the card shows the video title", async () => {
  const clip: StudioClip = {
    dataset_id: "d1", id: "v1_0", video_id: "v1", idx: 0, start_s: 0, end_s: 16, dnsmos: 3, speaker_sim: 0.8,
    drop_reason: null, text_a: "a0", text_b: null, cer: null, text_en: null, text_translated: null,
    text_final: "final0", text_source: "stt", status: "needs_review", no_punct: 0, flag: null, text_pick: "a",
    score_a: 0.9, score_b: null, reason: "review", orig_start_s: 0, orig_end_s: 16,
  };
  vi.mocked(api.getVideoClips).mockResolvedValue([clip]);
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, status: "done", title: "Talk title" }]);
  const { container } = renderStudio();
  await waitFor(() => expect(container.querySelector(".rcard__video")?.textContent).toBe("Talk title"));
  expect(currentStep(container)).toBe("5Review");
  expect(screen.getAllByRole("button", { name: "Export dataset" })).toHaveLength(1);
});

test("the rail deletes a video after confirming and reloads the list", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([base]);
  vi.mocked(api.deleteVideo).mockResolvedValue({ ok: true });
  const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
  renderStudio();
  const del = await screen.findByRole("button", { name: "Delete Video one" });
  fireEvent.click(del);
  expect(api.deleteVideo).not.toHaveBeenCalled();
  vi.mocked(api.listStudioVideos).mockResolvedValue([]);
  fireEvent.click(del);
  await waitFor(() => expect(api.deleteVideo).toHaveBeenCalledWith("d1", "v1"));
  await screen.findByText("No videos yet.");
  expect(confirm).toHaveBeenCalledTimes(2);
  confirm.mockRestore();
});

test("a failed delete shows its error", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([base]);
  vi.mocked(api.deleteVideo).mockRejectedValue(new api.ApiError(409, { detail: "video is still stopping; try again in a few seconds" }));
  const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
  renderStudio();
  fireEvent.click(await screen.findByRole("button", { name: "Delete Video one" }));
  expect(await screen.findByText(/still stopping/)).toBeTruthy();
  confirm.mockRestore();
});


test("the video rail is two cards and collapses into a drawer from Prepare onward", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([{ ...base, status: "running" }]);
  const { container } = renderStudio();
  await screen.findByRole("button", { name: "Stop" });
  const rail = container.querySelector("#studio-rail")!;
  expect(rail.className).toContain("rail--collapsed");
  expect(rail.querySelectorAll(".rail__card")).toHaveLength(2);
  const toggle = screen.getByRole("button", { name: "Videos" });
  expect(toggle.textContent).toContain("Videos");
  fireEvent.click(toggle);
  expect(rail.className).toContain("rail--open");
});

test("the video rail stays in the layout while editing", async () => {
  const { container } = await openCut();
  expect(container.querySelector("#studio-rail")!.className).not.toContain("rail--collapsed");
});

// ElevenLabs datasets
const elDataset: DatasetSummary = { ...dataset, kind: "elevenlabs", voice_id: "voice1", voice_name: "Farhan", tts_model: "eleven_v3" };
const sheet = (over: Partial<StudioVideo> = {}): StudioVideo => ({
  ...base, id: "b1", title: "orders.xlsx", url: "", source: "sheet", duration_s: 0, media_ready: false,
  tts: { side: "seller", credit_cap: 500, chars_used: 120, pause_reason: null, pilot: false, parent: null, stability: null, lines: { total: 40, done: 10, failed: 0, skipped: 0 } },
  ...over,
});
const renderEl = () =>
  render(<Studio dataset={elDataset} datasets={[elDataset]} onSelectDataset={() => {}} onDatasetCreated={() => {}} />);

test("an ElevenLabs dataset shows four steps and the sheet import for a parsed batch", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([sheet({ status: "awaiting_cut" })]);
  vi.mocked(api.getPlan).mockResolvedValue({ conversations: [{ conv: "Order", lines: 4, chars: 80, dup: 0, cut: 0 }], lines: 4, chars: 80, pilot: null });
  vi.mocked(api.getSubscription).mockResolvedValue({ remaining: 1000, limit: 2000, used: 1000, reset_unix: null, tier: "creator" });
  const { container } = renderEl();
  expect(await screen.findByRole("button", { name: "Generate all (80 credits)" })).toBeTruthy();
  const steps = within(screen.getByRole("navigation", { name: "Steps" }));
  expect(steps.getAllByRole("listitem").map((li) => li.textContent)).toEqual(["1Import", "2Generate", "3Review", "4Export"]);
  expect(currentStep(container)).toBe("1Import");
});

test("a running batch shows Generate, with Stop; a paused one shows Resume and calls resumeBatch with the cap", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([sheet({ status: "running", stages: { parse: true } as StudioVideo["stages"] })]);
  const { container, unmount } = renderEl();
  expect(await screen.findByRole("button", { name: "Stop" })).toBeTruthy();
  expect(currentStep(container)).toBe("2Generate");
  expect(screen.getByText("10 / 40 lines · 120 / 500 credits")).toBeTruthy();
  unmount();
  vi.mocked(api.resumeBatch).mockResolvedValue({ video_id: "b1", credit_cap: 800 });
  vi.mocked(api.listStudioVideos).mockResolvedValue([
    sheet({ status: "paused", stages: { parse: true } as StudioVideo["stages"], tts: { ...sheet().tts!, pause_reason: "cap" } }),
  ]);
  renderEl();
  expect(await screen.findByText("Credit cap reached.")).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Credit cap"), { target: { value: "800" } });
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  await waitFor(() => expect(api.resumeBatch).toHaveBeenCalledWith("d1", "b1", 800));
});

test("a done batch is the Review step, and the rail shows lines and Paused", async () => {
  vi.mocked(api.getVideoClips).mockResolvedValue([]);
  vi.mocked(api.listStudioVideos).mockResolvedValue([
    sheet({ id: "b0", title: "old.xlsx", status: "paused", tts: { ...sheet().tts!, pause_reason: "credits" } }),
    sheet({ status: "done", stages: { parse: true, generate: true } as StudioVideo["stages"] }),
  ]);
  const { container } = renderEl();
  await waitFor(() => expect(currentStep(container)).toBe("3Review"));
  const rail = within(screen.getByRole("complementary", { name: "Videos" }));
  expect(rail.getAllByText("10 / 40 lines")).toHaveLength(2);
  expect(rail.getByText("Paused")).toBeTruthy();
});

test("a done pilot offers Generate all with these settings above the review", async () => {
  vi.mocked(api.getVideoClips).mockResolvedValue([]);
  vi.mocked(api.startBatch).mockResolvedValue({ video_id: "b1", credit_cap: 500 });
  vi.mocked(api.listStudioVideos).mockResolvedValue([
    sheet({ status: "awaiting_cut" }),
    sheet({ id: "p1", status: "done", tts: { ...sheet().tts!, pilot: true, parent: "b1", credit_cap: 300 } }),
  ]);
  vi.mocked(api.getPlan).mockResolvedValue({ conversations: [], lines: 5, chars: 400, pilot: null });
  vi.mocked(api.getSubscription).mockResolvedValue({ remaining: 1000, limit: 2000, used: 1000, reset_unix: 0, tier: "creator" });
  renderEl();
  fireEvent.click(await screen.findByRole("button", { name: "Generate all with these settings" }));
  // the cap covers the parent's plan (not the pilot's cap of 300), up to the credits left
  await waitFor(() => expect(api.startBatch).toHaveBeenCalledWith("d1", "b1", { credit_cap: 400, stability: 0.5, pilot: false }));
});

test("a pilot whose sheet already started does not offer Generate all again", async () => {
  vi.mocked(api.getVideoClips).mockResolvedValue([]);
  vi.mocked(api.listStudioVideos).mockResolvedValue([
    sheet({ status: "paused", stages: { parse: true } as StudioVideo["stages"], tts: { ...sheet().tts!, pause_reason: "credits" } }),
    sheet({ id: "p1", status: "done", stages: { parse: true, generate: true } as StudioVideo["stages"], tts: { ...sheet().tts!, pilot: true, parent: "b1", credit_cap: 300 } }),
  ]);
  const { container } = renderEl();
  await waitFor(() => expect(currentStep(container)).toBe("3Review"));
  expect(screen.queryByRole("button", { name: "Generate all with these settings" })).toBeNull();
});

test("the sheet rail adds a sheet through the import panel", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([sheet({ status: "running", stages: { parse: true } as StudioVideo["stages"] })]);
  renderEl();
  await screen.findByRole("button", { name: "Stop" });
  fireEvent.click(screen.getByRole("button", { name: "Videos" }));
  fireEvent.click(screen.getByRole("button", { name: "Add a sheet or transcript" }));
  expect(await screen.findByLabelText("Choose a sheet")).toBeTruthy();
  expect(screen.getByRole("radio", { name: "Customer" })).toBeTruthy();
});

test("a transcript batch is labelled Transcript with a text-file icon in the rail", async () => {
  vi.mocked(api.listStudioVideos).mockResolvedValue([
    sheet({ id: "t1", title: "sonya.txt", source: "transcript", status: "running", stages: { parse: true } as StudioVideo["stages"],
      tts: { ...sheet().tts!, side: null } }),
  ]);
  const { container } = renderEl();
  expect(await screen.findByRole("button", { name: "Stop" })).toBeTruthy();
  expect(container.querySelector(".stage__meta")!.textContent).toBe("Transcript");
  expect(container.querySelector('.studio__item svg[data-icon="text"]')).toBeTruthy();
});
