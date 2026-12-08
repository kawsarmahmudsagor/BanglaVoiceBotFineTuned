import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { vi } from "vitest";
import { ExportPanel } from "../studio/ExportPanel";
import * as api from "../api";
import type { DatasetStats, DatasetSummary } from "../types";
import type { JobEvents } from "../useJobEvents";

vi.mock("../api", async (orig) => {
  const real = await orig<typeof import("../api")>();
  return { ...real, getStats: vi.fn(), exportDataset: vi.fn() };
});
// jsdom does not open <dialog>, so its buttons are found by text
const events = vi.hoisted(() => ({
  exportState: { status: "idle", done: 0, total: 0, summary: null, error: null } as JobEvents["exportState"],
  markExportStarted: vi.fn(),
}));
vi.mock("../useJobEvents", () => ({
  useJobEvents: (): JobEvents => ({
    videos: [], connected: true, log: [], refresh: () => {},
    exportState: events.exportState, markExportStarted: events.markExportStarted,
  }),
}));

const dataset: DatasetSummary = { id: "d1", name: "বাংলা", speaker: "s", created: 0, kind: "youtube", voice_id: null, voice_name: null, tts_model: null, videos: 2 };
const split = { clips: 0, hours: 0 };
const stats: DatasetStats = {
  clips_kept: 42,
  hours_kept: 0.5,
  dropped: { dnsmos: 2, unreviewed: 7 },
  videos: [],
  splits: { train: split, val: split, test: split },
};

beforeEach(() => {
  vi.mocked(api.getStats).mockResolvedValue(stats);
  vi.mocked(api.exportDataset).mockReset();
  events.exportState = { status: "idle", done: 0, total: 0, summary: null, error: null };
  events.markExportStarted.mockReset();
});

test("shows kept clips, hours and the unreviewed count from getStats", async () => {
  render(<ExportPanel dataset={dataset} />);
  const figures = await screen.findByTestId("export-stats");
  await waitFor(() => expect(within(figures).getByText("42")).toBeTruthy());
  expect(api.getStats).toHaveBeenCalledWith("d1");
  expect(within(figures).getByText("30.0 min")).toBeTruthy();
  expect(within(figures).getByText("7")).toBeTruthy();
});

test("a 409 for unreviewed clips opens the dialog; skipping exports again with the skip flag", async () => {
  vi.mocked(api.exportDataset)
    .mockRejectedValueOnce(new api.ApiError(409, { unreviewed: 3 }))
    .mockResolvedValueOnce({ out_dir: "/x" });
  render(<ExportPanel dataset={dataset} />);
  await screen.findByText("42");
  fireEvent.click(screen.getByRole("button", { name: "Export dataset" }));
  expect(await screen.findByText("3 clips not reviewed")).toBeTruthy();
  expect(api.exportDataset).toHaveBeenLastCalledWith("d1", { out_dir: undefined, skip_unreviewed_translated: undefined });
  fireEvent.click(screen.getByText("Export without them"));
  await waitFor(() =>
    expect(api.exportDataset).toHaveBeenLastCalledWith("d1", { out_dir: undefined, skip_unreviewed_translated: true }),
  );
  await waitFor(() => expect(events.markExportStarted).toHaveBeenCalledTimes(1));
  expect(screen.queryByText("3 clips not reviewed")).toBeNull();
});

test("Review clips in the dialog goes back to review", async () => {
  vi.mocked(api.exportDataset).mockRejectedValueOnce(new api.ApiError(409, { unreviewed: 1 }));
  const onBack = vi.fn();
  render(<ExportPanel dataset={dataset} onBack={onBack} />);
  fireEvent.click(await screen.findByRole("button", { name: "Export dataset" }));
  fireEvent.click(await screen.findByText("Review clips"));
  expect(onBack).toHaveBeenCalledTimes(1);
});

test("other export errors are shown inline", async () => {
  vi.mocked(api.exportDataset).mockRejectedValueOnce(new api.ApiError(409, { error: "export already running" }));
  render(<ExportPanel dataset={dataset} />);
  fireEvent.click(await screen.findByRole("button", { name: "Export dataset" }));
  expect((await screen.findByRole("alert")).textContent).toMatch(/409|export already running/);
});

test("a custom output folder is sent", async () => {
  vi.mocked(api.exportDataset).mockResolvedValueOnce({ out_dir: "/out" });
  render(<ExportPanel dataset={dataset} />);
  fireEvent.change(await screen.findByLabelText(/Output folder/), { target: { value: "  /out  " } });
  fireEvent.click(screen.getByRole("button", { name: "Export dataset" }));
  await waitFor(() =>
    expect(api.exportDataset).toHaveBeenCalledWith("d1", { out_dir: "/out", skip_unreviewed_translated: undefined }),
  );
});

test("running shows clip progress; done shows the summary and the folder", async () => {
  events.exportState = { status: "running", done: 5, total: 20, summary: null, error: null };
  const { rerender } = render(<ExportPanel dataset={dataset} />);
  expect(screen.getByRole("progressbar", { name: "Export progress" }).getAttribute("aria-valuenow")).toBe("25");
  expect(screen.getByText("Writing clip 5 of 20")).toBeTruthy();
  expect((screen.getByRole("button", { name: "Export dataset" }) as HTMLButtonElement).disabled).toBe(true);

  events.exportState = {
    status: "done", done: 20, total: 20, error: null,
    summary: { out_dir: "/exports/bn", clips: 20, hours: 0.25 } as JobEvents["exportState"]["summary"],
  };
  rerender(<ExportPanel dataset={dataset} />);
  expect(screen.getByText(/Exported 20 clips/)).toBeTruthy();
  expect(screen.getByText("/exports/bn")).toBeTruthy();
});

test("Back to review calls onBack", async () => {
  const onBack = vi.fn();
  render(<ExportPanel dataset={dataset} onBack={onBack} />);
  fireEvent.click(screen.getByRole("button", { name: "Back to review" }));
  expect(onBack).toHaveBeenCalledTimes(1);
});
