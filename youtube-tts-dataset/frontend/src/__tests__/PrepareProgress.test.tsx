import { fireEvent, render, screen, within } from "@testing-library/react";
import { PrepareProgress } from "../studio/PrepareProgress";
import { EL_PROGRESS_STEPS, overallPercent } from "../studio/progressModel";
import { EL_STAGES, STAGES, type Stage, type TtsBatch, type VideoState } from "../types";

const stagesWith = (done: Stage[]): Record<Stage, boolean> =>
  Object.fromEntries(STAGES.map((s) => [s, done.includes(s)])) as Record<Stage, boolean>;

const running = (over: Partial<VideoState> = {}): VideoState => ({
  dataset_id: "d1", id: "v1", url: "u", title: "ভিডিও", channel: null, upload_date: null,
  duration_s: 600, license: null, status: "running", error: null, warning: null,
  stages: stagesWith(["download", "cut", "separate", "pieces"]),
  kept: 31, dropped: 4,
  progress: { transcribe_a: { done: 184, total: 184 }, transcribe_b: { done: 120, total: 184 } },
  currentStage: "transcribe_b",
  eta_s: 400,
  ...over,
});

const noop = () => {};

test("the ring is a progressbar valued at the overall percent", () => {
  const v = running();
  render(<PrepareProgress video={v} onRetry={noop} onStop={noop} />);
  const ring = screen.getByRole("progressbar", { name: /overall/i });
  expect(ring.getAttribute("aria-valuenow")).toBe(String(overallPercent(v)));
  expect(ring.textContent).toContain(`${overallPercent(v)}`);
});

test("the active transcribe step shows model A and model B sub-bars", () => {
  render(<PrepareProgress video={running()} onRetry={noop} onStop={noop} />);
  const a = screen.getByRole("progressbar", { name: "Model A" });
  const b = screen.getByRole("progressbar", { name: "Model B" });
  expect(a.getAttribute("aria-valuenow")).toBe("100");
  expect(b.getAttribute("aria-valuenow")).toBe("65");
  expect(screen.getByText("120/184 pieces")).toBeTruthy();
  expect(screen.getByText("184/184 pieces")).toBeTruthy();
  const step = screen.getByText("Transcribe").closest("li")!;
  expect(step.getAttribute("aria-current")).toBe("step");
  expect(within(step).getByText("Model B")).toBeTruthy();
});

test("stats show pieces, kept, dropped, GPU tenant and ETA", () => {
  render(<PrepareProgress video={running()} onRetry={noop} onStop={noop} />);
  const stats = screen.getByTestId("prepare-stats");
  expect(within(stats).getByText("184")).toBeTruthy();
  expect(within(stats).getByText("31")).toBeTruthy();
  expect(within(stats).getByText("4")).toBeTruthy();
  expect(screen.getByText("Model B (Qwen)")).toBeTruthy();
  expect(screen.getByText("6:40")).toBeTruthy();
});

test("running shows Stop, which calls onStop", () => {
  const onStop = vi.fn();
  render(<PrepareProgress video={running()} onRetry={noop} onStop={onStop} />);
  expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Stop" }));
  expect(onStop).toHaveBeenCalledTimes(1);
});

test("failed shows the error and Retry, which calls onRetry", () => {
  const onRetry = vi.fn();
  const v = running({ status: "failed", error: "GPU out of memory", currentStage: "transcribe_b" });
  render(<PrepareProgress video={v} onRetry={onRetry} onStop={noop} />);
  expect(screen.getByRole("alert").textContent).toContain("GPU out of memory");
  expect(screen.queryByRole("button", { name: "Stop" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Retry" }));
  expect(onRetry).toHaveBeenCalledTimes(1);
});

test("skipped shows Stopped and Resume, which calls onRetry", () => {
  const onRetry = vi.fn();
  render(<PrepareProgress video={running({ status: "skipped" })} onRetry={onRetry} onStop={noop} />);
  expect(screen.getAllByText("Stopped").length).toBeGreaterThan(0);
  expect(screen.queryByRole("button", { name: "Stop" })).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  expect(onRetry).toHaveBeenCalledTimes(1);
});

test("busy disables the action button", () => {
  render(<PrepareProgress video={running()} onRetry={noop} onStop={noop} busy />);
  expect((screen.getByRole("button", { name: "Stop" }) as HTMLButtonElement).disabled).toBe(true);
});

test("the clip strip has one tick per clip, capped at 120", () => {
  const { container, rerender } = render(<PrepareProgress video={running()} onRetry={noop} onStop={noop} />);
  expect(container.querySelectorAll(".clipstrip__tick--kept").length).toBe(31);
  expect(container.querySelectorAll(".clipstrip__tick--dropped").length).toBe(4);
  rerender(<PrepareProgress video={running({ kept: 300, dropped: 100 })} onRetry={noop} onStop={noop} />);
  expect(container.querySelectorAll(".clipstrip__tick").length).toBe(120);
  expect(container.querySelectorAll(".clipstrip__tick--kept").length).toBe(90);
});

test("ElevenLabs shows one Scribe bar, no Model B, and no local GPU tenant", () => {
  const v = running({
    progress: { transcribe_a: { done: 151, total: 1935 } }, currentStage: "transcribe_a",
    stt: { elevenlabs: true, fallback: false },
  });
  render(<PrepareProgress video={v} onRetry={noop} onStop={noop} />);
  expect(screen.getByRole("progressbar", { name: "ElevenLabs Scribe" })).toBeTruthy();
  expect(screen.queryByRole("progressbar", { name: /Model B/ })).toBeNull();
  expect(screen.getByText("151/1935 pieces")).toBeTruthy();
  expect(screen.getByText("ElevenLabs Scribe (cloud)")).toBeTruthy();
  const step = screen.getByText("Transcribe").closest("li")!;
  expect(within(step).getByText("8%")).toBeTruthy(); // the step is Scribe's progress alone, not averaged with B
});

test("a fallback after ElevenLabs labels the local bars", () => {
  const v = running({
    progress: { transcribe_a: { done: 3, total: 40 } }, currentStage: "transcribe_a",
    stt: { elevenlabs: true, fallback: true },
  });
  render(<PrepareProgress video={v} onRetry={noop} onStop={noop} />);
  expect(screen.getByRole("progressbar", { name: "Model A (local fallback)" })).toBeTruthy();
  expect(screen.getByRole("progressbar", { name: "Model B (local fallback)" })).toBeTruthy();
});

const elStages = (done: Stage[]): Record<Stage, boolean> =>
  Object.fromEntries([...STAGES, ...EL_STAGES].map((s) => [s, done.includes(s)])) as Record<Stage, boolean>;
const tts = (over: Partial<TtsBatch> = {}): TtsBatch => ({
  side: "seller", credit_cap: 500, chars_used: 120, pause_reason: null, pilot: false, parent: null, stability: null,
  lines: { total: 40, done: 10, failed: 0, skipped: 0 }, ...over,
});
const generating = (over: Partial<VideoState> = {}): VideoState =>
  running({ stages: elStages(["parse"]), progress: {}, currentStage: "generate", kept: 0, dropped: 0, eta_s: null, ...over });
const renderEl = (v: VideoState, t: TtsBatch, extra: Partial<Parameters<typeof PrepareProgress>[0]> = {}) =>
  render(<PrepareProgress video={v} steps={EL_PROGRESS_STEPS} tts={t} onRetry={noop} onStop={noop} onResume={noop} {...extra} />);

test("ElevenLabs steps are Read sheet, Generate, Prepare, Scribe check and Bangla script", () => {
  renderEl(generating(), tts());
  const labels = screen.getAllByRole("listitem").map((li) => li.querySelector(".pipeline__label")?.textContent);
  expect(labels).toEqual(["Read sheet", "Generate", "Prepare", "Scribe check", "Bangla script"]);
  expect(EL_PROGRESS_STEPS.map((s) => s.weight)).toEqual([5, 70, 5, 15, 5]);
});

test("the Generate sub-bar reads lines and credits", () => {
  renderEl(generating({ progress: { generate: { done: 10, total: 40 } } }), tts());
  const bar = screen.getByRole("progressbar", { name: "Generate voice" });
  expect(bar.getAttribute("aria-valuenow")).toBe("25");
  expect(screen.getByText("10 / 40 lines · 120 / 500 credits")).toBeTruthy();
});

test("the Generate bar follows the batch's own line counts without live progress", () => {
  renderEl(generating(), tts());
  expect(screen.getByRole("progressbar", { name: "Generate voice" }).getAttribute("aria-valuenow")).toBe("25");
});

test.each([
  ["cap", "Credit cap reached."],
  ["credits", "Out of ElevenLabs credits."],
  ["key", "Key rejected: check ELEVENLABS_TTS_KEY."],
])("a batch paused for %s says so", (reason, text) => {
  renderEl(generating({ status: "paused" }), tts({ pause_reason: reason }));
  expect(screen.getByText(text)).toBeTruthy();
  expect(screen.getByRole("button", { name: "Resume" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Stop" })).toBeNull();
});

test("Resume sends the edited cap", () => {
  const onResume = vi.fn();
  renderEl(generating({ status: "paused" }), tts({ pause_reason: "cap" }), { onResume });
  const cap = screen.getByLabelText("Credit cap") as HTMLInputElement;
  expect(cap.value).toBe("500");
  fireEvent.change(cap, { target: { value: "900" } });
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  expect(onResume).toHaveBeenCalledWith(900);
});

test("a running batch shows Stop and no cap editor", () => {
  renderEl(generating(), tts());
  expect(screen.getByRole("button", { name: "Stop" })).toBeTruthy();
  expect(screen.queryByLabelText("Credit cap")).toBeNull();
});

test("while a batch runs, the stats and the Generate bar follow live progress and its credits", () => {
  renderEl(generating({ progress: { generate: { done: 30, total: 40, chars_used: 400 } } }), tts());
  const stats = within(screen.getByTestId("prepare-stats"));
  expect(stats.getByText("30/40")).toBeTruthy();
  expect(stats.getByText("400")).toBeTruthy();
  expect(screen.getByText("30 / 40 lines · 400 / 500 credits")).toBeTruthy();
});

test("a paused batch shows its stored counts, not stale live progress", () => {
  renderEl(generating({ status: "paused", progress: { generate: { done: 5, total: 40, chars_used: 60 } } }), tts({ pause_reason: "credits" }));
  const stats = within(screen.getByTestId("prepare-stats"));
  expect(stats.getByText("10/40")).toBeTruthy();
  expect(stats.getByText("120")).toBeTruthy();
  expect(screen.getByText("10 / 40 lines · 120 / 500 credits")).toBeTruthy();
});

test("Resume without an edit leaves the cap alone", () => {
  const onResume = vi.fn();
  renderEl(generating({ status: "paused" }), tts({ pause_reason: "cap" }), { onResume });
  fireEvent.click(screen.getByRole("button", { name: "Resume" }));
  expect(onResume).toHaveBeenCalledWith(undefined);
});

test("Finish with generated lines asks first, then finishes", () => {
  const onFinish = vi.fn();
  const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
  renderEl(generating({ status: "paused" }), tts({ pause_reason: "cap", lines: { total: 40, done: 10, failed: 2, skipped: 0 } }), { onFinish });
  const button = screen.getByRole("button", { name: "Finish with generated lines" });
  fireEvent.click(button);
  expect(confirm).toHaveBeenLastCalledWith(
    "Stop here and review the 10 generated lines? The other 28 lines won't be generated in this batch.",
  );
  expect(onFinish).not.toHaveBeenCalled();
  fireEvent.click(button);
  expect(onFinish).toHaveBeenCalledTimes(1);
  confirm.mockRestore();
});

test("a running batch offers no Finish", () => {
  renderEl(generating(), tts(), { onFinish: vi.fn() });
  expect(screen.queryByRole("button", { name: "Finish with generated lines" })).toBeNull();
});
