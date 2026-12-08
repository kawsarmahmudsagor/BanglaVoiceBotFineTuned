import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { vi } from "vitest";
import { StudioReview } from "../components/StudioReview";
import * as api from "../api";
import type { StudioClip } from "../types";

vi.mock("../components/Waveform", () => ({ Waveform: () => <div data-testid="waveform" /> }));
vi.mock("../api", async (orig) => {
  const real = await orig<typeof import("../api")>();
  return { ...real, getVideoClips: vi.fn(), patchClip: vi.fn(), exportDataset: vi.fn() };
});
vi.mock("../useJobEvents", () => ({
  useJobEvents: () => ({
    videos: [], connected: true, log: [], refresh: () => {},
    exportState: { status: "idle", done: 0, total: 0, summary: null, error: null }, markExportStarted: () => {},
  }),
}));

function mk(i: number, o: Partial<StudioClip>): StudioClip {
  return {
    dataset_id: "d1", id: `v1_${i}`, video_id: "v1", idx: i, start_s: 0, end_s: 16, dnsmos: 3, speaker_sim: 0.8,
    drop_reason: null, text_a: `a${i}`, text_b: `b${i}`, cer: null, text_en: null, text_translated: null,
    text_final: `final${i}`, text_source: "stt", status: "auto", no_punct: 0, flag: null, text_pick: "a",
    score_a: 0.9, score_b: 0.8, reason: "auto", orig_start_s: 65.25, orig_end_s: 81, ...o,
  };
}
const clips = [
  mk(0, {}),
  mk(1, { status: "needs_review", flag: "disagree", reason: "disagree" }),
  mk(2, { status: "dropped", drop_reason: "bad_stt", reason: null }),
  mk(3, { status: "approved" }),
  mk(4, { status: "rejected" }),
  mk(5, { status: "needs_review", flag: "incomplete_sentence", reason: "review" }),
];

beforeEach(() => {
  vi.mocked(api.getVideoClips).mockResolvedValue(clips);
});

test("filters count clips and default to Needs review", async () => {
  render(<StudioReview datasetId="d1" videoId="v1" />);
  await screen.findByRole("button", { name: "Needs review (2)" });
  expect(screen.getByRole("button", { name: "All (6)" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Approved (1)" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Rejected (1)" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Dropped (1)" })).toBeTruthy();
  expect(screen.getAllByText("Models disagree").length).toBeGreaterThan(0);
  expect(screen.getByText("Incomplete sentence")).toBeTruthy();
  expect(screen.getAllByText("1:05.2–1:21.0").length).toBeGreaterThan(0);
  fireEvent.click(screen.getByRole("button", { name: "Dropped (1)" }));
  expect(screen.getByText("Broken transcript")).toBeTruthy();
});

test("a new-pipeline clip waiting for review shows Needs review and counts as attention", async () => {
  vi.mocked(api.getVideoClips).mockResolvedValue([mk(0, { status: "needs_review", reason: "review" }), clips[3]]);
  render(<StudioReview datasetId="d1" videoId="v1" />);
  await screen.findByRole("button", { name: "Needs review (1)" });
  expect(screen.getAllByText("Needs review").length).toBeGreaterThan(0);
});

test("export refused for unreviewed clips shows the dialog", async () => {
  vi.mocked(api.exportDataset).mockRejectedValue(new api.ApiError(409, { unreviewed: 3 }));
  render(<StudioReview datasetId="d1" videoId="v1" />);
  fireEvent.click(await screen.findByRole("button", { name: "Export dataset" }));
  expect(await screen.findByText("3 clips not reviewed")).toBeTruthy();
});

test("Use model A calls patchClip and updates the text box", async () => {
  vi.mocked(api.patchClip).mockResolvedValue({ ...clips[1], text_pick: "a", text_final: "swapped A" } as never);
  render(<StudioReview datasetId="d1" videoId="v1" />);
  await screen.findByRole("button", { name: "Use model A text" });
  fireEvent.click(screen.getByRole("button", { name: "Use model A text" }));
  await waitFor(() => expect(api.patchClip).toHaveBeenCalledWith("d1", "v1_1", { text_pick: "a" }));
  await waitFor(() => expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe("swapped A"));
  expect(screen.getByText("Punctuation is not re-applied to the swapped text.")).toBeTruthy();
});

test("Export calls exportDataset", async () => {
  vi.mocked(api.exportDataset).mockResolvedValue({ ok: true } as never);
  render(<StudioReview datasetId="d1" videoId="v1" />);
  await screen.findByRole("button", { name: "Export dataset" });
  fireEvent.click(screen.getByRole("button", { name: "Export dataset" }));
  await waitFor(() => expect(api.exportDataset).toHaveBeenCalledWith("d1", {}));
});

test("an edit survives navigating away and back, and Approve sends it", async () => {
  vi.mocked(api.patchClip).mockImplementation(async (_d, id, patch) => {
    const c = clips.find((x) => x.id === id)!;
    return { ...c, ...patch } as never;
  });
  render(<StudioReview datasetId="d1" videoId="v1" />);
  const box = (await screen.findByRole("textbox")) as HTMLTextAreaElement;
  fireEvent.change(box, { target: { value: "edited text" } });
  fireEvent.click(screen.getByRole("button", { name: /Next/ }));
  await waitFor(() => expect(api.patchClip).toHaveBeenCalledWith("d1", "v1_1", { text_final: "edited text" }));
  await waitFor(() => expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe("final5"));
  fireEvent.click(screen.getByRole("button", { name: /Previous/ }));
  await waitFor(() => expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe("edited text"));
  fireEvent.click(screen.getByRole("button", { name: /^Approve Enter$/ }));
  await waitFor(() =>
    expect(api.patchClip).toHaveBeenCalledWith("d1", "v1_1", { text_final: "edited text", status: "approved" }),
  );
});

test("a late text-only response does not undo an approval", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    let resolveEdit: (c: never) => void = () => {};
    vi.mocked(api.patchClip).mockImplementation((_d, id, patch) => {
      const c = clips.find((x) => x.id === id)!;
      if (!("status" in patch)) return new Promise((r) => (resolveEdit = r as never));
      return Promise.resolve({ ...c, ...patch } as never);
    });
    render(<StudioReview datasetId="d1" videoId="v1" />);
    const box = (await screen.findByRole("textbox")) as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "edited text" } });
    await act(async () => {
      vi.advanceTimersByTime(600);
    });
    fireEvent.click(screen.getByRole("button", { name: /^Approve Enter$/ }));
    await screen.findByRole("button", { name: "Approved (2)" });
    await act(async () => {
      resolveEdit({ ...clips[1], status: "flagged", text_final: "edited text" } as never);
    });
    expect(screen.getByRole("button", { name: "Approved (2)" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Approved (2)" }));
    fireEvent.click(screen.getAllByRole("button", { name: /1:05\.2/ })[0]);
    expect((screen.getByRole("textbox") as HTMLTextAreaElement).value).toBe("edited text");
  } finally {
    vi.useRealTimers();
  }
});

describe("a generated batch", () => {
  const gen = (i: number, o: Partial<StudioClip>) =>
    mk(i, { text_src: `line${i}`, gen_state: "done", takes: [], text_pick: null, text_b: null, ...o });
  const batch = [
    gen(0, { status: "needs_review", reason: "review" }),
    gen(1, { status: "needs_review", reason: "review", flag: "mismatch", cer: 0.4 }),
    gen(2, { status: null, reason: null, gen_state: "failed", gen_error: "tts_failed: 500", end_s: 0 }),
    gen(3, { status: "approved" }),
    gen(4, { status: "rejected" }),
  ];

  test("filters are All, Needs review, Mismatch, Failed, Approved, Rejected", async () => {
    vi.mocked(api.getVideoClips).mockResolvedValue(batch);
    render(<StudioReview datasetId="d1" videoId="v1" />);
    await screen.findByRole("button", { name: "Needs review (2)" });
    const names = screen.getAllByRole("button", { name: /\(\d+\)$/ }).map((b) => b.getAttribute("aria-label"));
    expect(names).toEqual(["All (5)", "Needs review (2)", "Mismatch (1)", "Failed (1)", "Approved (1)", "Rejected (1)"]);
  });

  test("mismatch clips come first and open in a generated card", async () => {
    vi.mocked(api.getVideoClips).mockResolvedValue(batch);
    render(<StudioReview datasetId="d1" videoId="v1" />);
    await screen.findByRole("button", { name: "Needs review (2)" });
    const tiles = screen.getAllByRole("list", { name: "Clips" })[0].querySelectorAll("[data-clip]");
    expect(Array.from(tiles).map((t) => t.getAttribute("data-clip"))).toEqual(["v1_1", "v1_0"]);
    expect(screen.getByLabelText("Original line").textContent).toBe("line1");
  });

  test("a decided mismatch clip is not in Needs review but stays under Mismatch", async () => {
    vi.mocked(api.getVideoClips).mockResolvedValue([
      ...batch,
      gen(5, { status: "approved", flag: "mismatch", cer: 0.3 }),
    ]);
    render(<StudioReview datasetId="d1" videoId="v1" />);
    await screen.findByRole("button", { name: "Needs review (2)" });
    expect(screen.getByRole("button", { name: "Mismatch (2)" })).toBeTruthy();
  });

  test("the Failed filter opens the failed line with its error and no audio", async () => {
    vi.mocked(api.getVideoClips).mockResolvedValue(batch);
    const { container } = render(<StudioReview datasetId="d1" videoId="v1" />);
    fireEvent.click(await screen.findByRole("button", { name: "Failed (1)" }));
    expect(await screen.findByText(/tts_failed: 500/)).toBeTruthy();
    expect(container.querySelector("audio")).toBeNull();
  });
});
