import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import * as api from "../api";
import { ReviewCard, wordDiff } from "../components/ReviewCard";
import { NO_TIMES_HINT } from "../components/trimModel";
import type { ReviewClip } from "../types";

vi.mock("../api", async (orig) => {
  const real = await orig<typeof import("../api")>();
  return { ...real, getClipWords: vi.fn().mockResolvedValue({ words: [] }), patchClip: vi.fn() };
});

// jsdom has no Web Audio or canvas: the waveform is drawn in the browser only.
vi.mock("../components/Waveform", () => ({
  Waveform: ({ children }: { children?: React.ReactNode }) => <div data-testid="waveform">{children}</div>,
}));

const base: ReviewClip = {
  dataset_id: "ds1",
  id: "v1_0003",
  video_id: "v1",
  idx: 3,
  start_s: 12,
  end_s: 16.5,
  dnsmos: 3.4,
  speaker_sim: 0.8,
  drop_reason: null,
  text_a: "আমি ভাত খাই",
  text_b: "আমি ভাত খেয়েছি",
  cer: 0.12,
  text_en: null,
  text_translated: null,
  text_final: "আমি ভাত খাই।",
  text_source: "stt",
  status: "flagged",
  no_punct: 0,
  flag: null,
  text_pick: null,
  score_a: null,
  score_b: null,
  reason: "cer",
};

function setup(clip: ReviewClip = base) {
  const props = {
    clip,
    onApprove: vi.fn(),
    onReject: vi.fn(),
    onNext: vi.fn(),
    onPrev: vi.fn(),
    onEdit: vi.fn(),
  };
  render(<ReviewCard {...props} />);
  return props;
}

afterEach(() => {
  vi.useRealTimers();
});

// approve/reject/save settle asynchronously, so let their state updates land inside act
const press = (target: Element, init: KeyboardEventInit) =>
  act(async () => {
    fireEvent.keyDown(target, init);
  });

test("Enter approves", async () => {
  const p = setup();
  await press(document.body, { key: "Enter" });
  expect(p.onApprove).toHaveBeenCalledWith("আমি ভাত খাই।");
});

test("R rejects", async () => {
  const p = setup();
  await press(document.body, { key: "r" });
  expect(p.onReject).toHaveBeenCalledTimes(1);
});

test("J and K navigate", () => {
  const p = setup();
  fireEvent.keyDown(document.body, { key: "j" });
  fireEvent.keyDown(document.body, { key: "k" });
  fireEvent.keyDown(document.body, { key: "J" });
  expect(p.onNext).toHaveBeenCalledTimes(2);
  expect(p.onPrev).toHaveBeenCalledTimes(1);
});

test("keys ignored while typing in the text box", async () => {
  const p = setup();
  const box = screen.getByRole("textbox", { name: /final text/i });
  box.focus();
  for (const key of ["Enter", "r", "j", "k", " "]) await press(box, { key });
  expect(p.onApprove).not.toHaveBeenCalled();
  expect(p.onReject).not.toHaveBeenCalled();
  expect(p.onNext).not.toHaveBeenCalled();
  expect(p.onPrev).not.toHaveBeenCalled();
  await press(box, { key: "Enter", ctrlKey: true });
  expect(p.onApprove).toHaveBeenCalledTimes(1);
});

test("edit is saved after debounce", async () => {
  vi.useFakeTimers();
  const p = setup();
  const box = screen.getByRole("textbox", { name: /final text/i });
  fireEvent.change(box, { target: { value: "আমি ভাত" } });
  fireEvent.change(box, { target: { value: "আমি ভাত খেয়েছি।" } });
  act(() => {
    vi.advanceTimersByTime(499);
  });
  expect(p.onEdit).not.toHaveBeenCalled();
  await act(async () => {
    vi.advanceTimersByTime(1);
  });
  expect(p.onEdit).toHaveBeenCalledTimes(1);
  expect(p.onEdit).toHaveBeenCalledWith("আমি ভাত খেয়েছি।");
});

test("translated clip shows English and translation", () => {
  setup({
    ...base,
    reason: "translated",
    status: "needs_review",
    text_source: "translated",
    text_en: "I eat rice.",
    text_translated: "আমি ভাত খাই।",
  });
  expect(screen.getByText("I eat rice.")).toBeInTheDocument();
  expect(screen.getByLabelText(/LLM translation/i)).toHaveTextContent("আমি ভাত খাই।");
});

test("approve error is shown inline", async () => {
  const p = setup({ ...base, text_final: "", text_a: "" });
  p.onApprove.mockRejectedValueOnce(new Error("cannot approve a clip with empty text"));
  await press(document.body, { key: "Enter" });
  expect(screen.getByRole("alert")).toHaveTextContent("cannot approve a clip with empty text");
});

test("word diff marks tokens only in A and only in B", () => {
  const { a, b } = wordDiff("আমি ভাত খাই", "আমি ভাত খেয়েছি");
  expect(a).toEqual([
    { text: "আমি", changed: false },
    { text: "ভাত", changed: false },
    { text: "খাই", changed: true },
  ]);
  expect(b.filter((t) => t.changed).map((t) => t.text)).toEqual(["খেয়েছি"]);
});

test("a clip without text_pick shows no swap buttons and no in-use marker", () => {
  setup();
  expect(screen.queryByRole("button", { name: "Use model A text" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Use model B text" })).toBeNull();
  expect(screen.queryByText("in use")).toBeNull();
});

test("Use model B is disabled when model B has no text", () => {
  setup({ ...base, text_pick: "a", text_b: null });
  expect((screen.getByRole("button", { name: "Use model B text" }) as HTMLButtonElement).disabled).toBe(true);
  expect((screen.getByRole("button", { name: "Use model A text" }) as HTMLButtonElement).disabled).toBe(false);
});

test("a new-pipeline clip with no final text shows the picked model's text", () => {
  setup({ ...base, text_final: null, text_pick: "b" });
  expect(screen.getByRole("textbox")).toHaveValue("আমি ভাত খেয়েছি");
});

test("a legacy clip with no final text still shows text_a", () => {
  setup({ ...base, text_final: null, text_pick: null });
  expect(screen.getByRole("textbox")).toHaveValue("আমি ভাত খাই");
});

test("the title shows the original-video times when the clip has them", () => {
  setup({ ...base, orig_start_s: 100, orig_end_s: 105 });
  expect(screen.getByRole("heading", { level: 2 }).textContent).toContain("1:40");
  expect(screen.getByRole("heading", { level: 2 }).textContent).toContain("1:45");
});


// --- trimming (spec 2026-12-03-ytds-review-trim) ---

const trimClip: ReviewClip = { ...base, start_s: 10, end_s: 20, text_final: "এক দুই তিন।" };
const timed = [
  { text: "এক", start: 10.2, end: 10.6 },
  { text: "দুই", start: 11.0, end: 11.4 },
  { text: "তিন।", start: 12.0, end: 12.5 },
];
const length = () => screen.getByText("Length").nextElementSibling!.textContent;

async function cutAtWord(word: string, action: "End here" | "Start here") {
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: word }));
  });
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: action }));
  });
}

test("arrow keys move the selected handle; Shift moves further; Esc deselects", async () => {
  setup(trimClip);
  expect(length()).toBe("10.0 s");
  fireEvent.click(screen.getByRole("button", { name: "End handle" }));
  for (let i = 0; i < 5; i++) await press(document.body, { key: "ArrowLeft" });
  expect(length()).toBe("9.9 s");
  await press(document.body, { key: "ArrowLeft", shiftKey: true });
  expect(length()).toBe("9.8 s");
  await press(document.body, { key: "Escape" });
  await press(document.body, { key: "ArrowLeft" });
  expect(length()).toBe("9.8 s");
});

test("End here with matching word times trims the text and moves the end handle", async () => {
  vi.mocked(api.getClipWords).mockResolvedValueOnce({ words: timed });
  setup(trimClip);
  await waitFor(() => expect(api.getClipWords).toHaveBeenCalledWith("ds1", "v1_0003"));
  await cutAtWord("দুই", "End here");
  expect(screen.getByRole("textbox")).toHaveValue("এক দুই");
  expect(length()).toBe("1.5 s");
  expect(screen.queryByText(NO_TIMES_HINT)).toBeNull();
});

test("End here without matching word times trims only the text and shows the hint", async () => {
  vi.mocked(api.getClipWords).mockResolvedValueOnce({ words: timed.slice(0, 2) });
  setup(trimClip);
  await waitFor(() => expect(api.getClipWords).toHaveBeenCalled());
  await cutAtWord("দুই", "End here");
  expect(screen.getByRole("textbox")).toHaveValue("এক দুই");
  expect(length()).toBe("10.0 s");
  expect(screen.getByText(NO_TIMES_HINT)).toBeInTheDocument();
});

test("Save cut sends the bounds and text in one PATCH; Reset sends reset", async () => {
  vi.mocked(api.getClipWords).mockResolvedValueOnce({ words: timed });
  vi.mocked(api.patchClip).mockImplementation(async (_d, _id, patch) =>
    patch.reset
      ? { ...trimClip }
      : { ...trimClip, start_s: 10, end_s: 11.5, text_final: "এক দুই", cut_from_start_s: 10, cut_from_end_s: 20,
          cut_from_text: "এক দুই তিন।" });
  setup(trimClip);
  await waitFor(() => expect(api.getClipWords).toHaveBeenCalled());
  await cutAtWord("দুই", "End here");
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Save cut" }));
  });
  expect(api.patchClip).toHaveBeenCalledWith("ds1", "v1_0003", { start_s: 10, end_s: 11.5, text_final: "এক দুই" });
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Reset" }));
  });
  expect(api.patchClip).toHaveBeenLastCalledWith("ds1", "v1_0003", { reset: true });
  expect(screen.getByRole("textbox")).toHaveValue("এক দুই তিন।");
  expect(length()).toBe("10.0 s");
});

test("Approve with an unsaved cut sends the bounds with the approval", async () => {
  vi.mocked(api.getClipWords).mockResolvedValueOnce({ words: timed });
  const p = setup(trimClip);
  await waitFor(() => expect(api.getClipWords).toHaveBeenCalled());
  await cutAtWord("দুই", "End here");
  await press(document.body, { key: "Enter" });
  expect(p.onApprove).toHaveBeenCalledWith("এক দুই", { start_s: 10, end_s: 11.5 });
});


test("a word cut is not autosaved on its own: the original text must reach the server as cut_from_text", async () => {
  vi.mocked(api.getClipWords).mockResolvedValueOnce({ words: timed.slice(0, 2) });
  vi.mocked(api.patchClip).mockClear();
  const p = setup(trimClip);
  await waitFor(() => expect(api.getClipWords).toHaveBeenCalled());
  await cutAtWord("দুই", "End here");
  await act(async () => {
    await new Promise((r) => setTimeout(r, 700));
  });
  expect(p.onEdit).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "End handle" }));
  await press(document.body, { key: "ArrowLeft", shiftKey: true });
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Save cut" }));
  });
  expect(api.patchClip).toHaveBeenCalledWith("ds1", "v1_0003", { start_s: 10, end_s: 19.9, text_final: "এক দুই" });
});

test("leaving the clip with an unsaved cut saves the cut", async () => {
  vi.mocked(api.getClipWords).mockResolvedValueOnce({ words: timed });
  vi.mocked(api.patchClip).mockReset().mockResolvedValue({ ...trimClip } as never);
  const clip = { ...trimClip };
  const props = { clip, onApprove: vi.fn(), onReject: vi.fn(), onNext: vi.fn(), onPrev: vi.fn(), onEdit: vi.fn() };
  const { unmount } = render(<ReviewCard {...props} />);
  await waitFor(() => expect(api.getClipWords).toHaveBeenCalled());
  await cutAtWord("দুই", "End here");
  unmount();
  expect(api.patchClip).toHaveBeenCalledWith("ds1", "v1_0003", { start_s: 10, end_s: 11.5, text_final: "এক দুই" });
  expect(props.onEdit).not.toHaveBeenCalled();
});
