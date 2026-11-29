import { fireEvent, render, screen, within } from "@testing-library/react";
import { PrepareProgress } from "../studio/PrepareProgress";
import { overallPercent } from "../studio/progressModel";
import { STAGES, type Stage, type VideoState } from "../types";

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
  expect(screen.getByText("Model B (Whisper)")).toBeTruthy();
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
