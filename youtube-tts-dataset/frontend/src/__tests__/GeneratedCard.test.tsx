import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import * as api from "../api";
import { GeneratedCard } from "../components/GeneratedCard";
import type { ReviewClip } from "../types";

vi.mock("../api", async (orig) => {
  const real = await orig<typeof import("../api")>();
  return {
    ...real,
    patchClip: vi.fn(),
    regenerateClip: vi.fn(),
    chooseTake: vi.fn(),
    getSubscription: vi.fn(),
  };
});
vi.mock("../components/Waveform", () => ({
  Waveform: ({ children }: { children?: React.ReactNode }) => <div data-testid="waveform">{children}</div>,
}));

const base: ReviewClip = {
  dataset_id: "ds1", id: "b1_0002", video_id: "b1", idx: 2, start_s: 0, end_s: 3.2, dnsmos: null, speaker_sim: null,
  drop_reason: null, text_a: "আমি ভাত", text_b: null, cer: 0.2, text_en: null, text_translated: null,
  text_final: "আমি ভাত খাই।", text_source: "stt", status: "needs_review", no_punct: 0, flag: null, text_pick: null,
  score_a: null, score_b: null, reason: "review", orig_start_s: 0, orig_end_s: 3.2,
  text_src: "আমি ভাত খাই", text_auto: "আমি ভাত খাই", context_prev: "আপনি কেমন আছেন", conv: "c1", turn: 1,
  gen_state: "done", gen_error: null, checked: 1,
  takes: [
    { take: 1, seed: 11, chosen: false, cer: 0.05 },
    { take: 2, seed: 12, chosen: true, cer: 0.2 },
  ],
};

function setup(over: Partial<ReviewClip> = {}) {
  const props = { clip: { ...base, ...over }, datasetId: "ds1", onApprove: vi.fn(), onReject: vi.fn(), onChanged: vi.fn() };
  render(<GeneratedCard {...props} />);
  return props;
}

beforeEach(() => {
  vi.mocked(api.getSubscription).mockResolvedValue({ remaining: 5000, limit: 10000, used: 5000, reset_unix: 0, tier: "creator" });
});
afterEach(() => vi.restoreAllMocks());

test("shows the context, the original line and what Scribe heard with the missing word struck through", () => {
  setup();
  expect(screen.getByText(/Customer:/).textContent).toContain("আপনি কেমন আছেন");
  expect(screen.getByLabelText("Original line").textContent).toBe("আমি ভাত খাই");
  const heard = screen.getByLabelText("What Scribe heard");
  expect(heard.textContent).toContain("আমি ভাত");
  expect(heard.querySelector("del")?.textContent).toBe("খাই");
  expect(screen.getByText("CER 20%")).toBeTruthy();
});

test("an extra heard word is underlined", () => {
  setup({ text_a: "আমি ভাত খাই খুব" });
  expect(screen.getByLabelText("What Scribe heard").querySelector("ins")?.textContent).toBe("খুব");
});

test.each([
  [{ flag: "mismatch" as const }, "Mismatch"],
  [{ flag: "not_checked" as const, cer: null }, "Not checked"],
  [{ flag: "script_guard" as const }, "Script guard"],
])("badge %#", (over, label) => {
  setup(over);
  expect(screen.getByText(label)).toBeTruthy();
});

test("a failed line shows Failed and its error, has no audio and offers Regenerate", () => {
  const { container } = render(
    <GeneratedCard clip={{ ...base, gen_state: "failed", gen_error: "tts_failed: 500", status: null as never, takes: [] }}
      datasetId="ds1" onApprove={vi.fn()} onReject={vi.fn()} onChanged={vi.fn()} />,
  );
  expect(screen.getByText("Failed")).toBeTruthy();
  expect(screen.getByText(/tts_failed: 500/)).toBeTruthy();
  expect(container.querySelector("audio")).toBeNull();
  expect(screen.getByRole("button", { name: /Regenerate/ })).toBeTruthy();
});

test("Regenerate confirms with the credits and sends resetText", async () => {
  const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
  const updated = { ...base, text_a: "আমি ভাত খাই" };
  vi.mocked(api.regenerateClip).mockResolvedValue(updated);
  const p = setup();
  fireEvent.click(screen.getByLabelText("Reset text from new take"));
  fireEvent.click(screen.getByRole("button", { name: "Regenerate (11 credits)" }));
  await waitFor(() => expect(api.regenerateClip).toHaveBeenCalledWith("ds1", "b1_0002", true));
  expect(confirm).toHaveBeenCalledWith("Regenerate this line for 11 credits? 5000 credits left.");
  await waitFor(() => expect(p.onChanged).toHaveBeenCalledWith(updated));
});

test("declining the confirmation spends nothing", async () => {
  vi.spyOn(window, "confirm").mockReturnValue(false);
  setup();
  fireEvent.click(screen.getByRole("button", { name: /Regenerate/ }));
  await waitFor(() => expect(window.confirm).toHaveBeenCalled());
  expect(api.regenerateClip).not.toHaveBeenCalled();
});

test("a 402 shows Out of ElevenLabs credits.", async () => {
  vi.spyOn(window, "confirm").mockReturnValue(true);
  vi.mocked(api.regenerateClip).mockRejectedValue(
    new api.ApiError(402, { detail: { error: "out_of_credits", message: "the key has no characters left" } }),
  );
  setup();
  fireEvent.click(screen.getByRole("button", { name: /Regenerate/ }));
  expect((await screen.findByRole("alert")).textContent).toContain("Out of ElevenLabs credits.");
});

test("a 409 batch_busy shows the server message", async () => {
  vi.spyOn(window, "confirm").mockReturnValue(true);
  vi.mocked(api.regenerateClip).mockRejectedValue(
    new api.ApiError(409, { detail: { error: "batch_busy", message: "the batch is generating: wait for it to stop" } }),
  );
  setup();
  fireEvent.click(screen.getByRole("button", { name: /Regenerate/ }));
  expect((await screen.findByRole("alert")).textContent).toContain("the batch is generating: wait for it to stop");
});

test("the take switcher steps through takes and Use this take calls chooseTake", async () => {
  const chosen = { ...base, cer: 0.05 };
  vi.mocked(api.chooseTake).mockResolvedValue(chosen);
  const p = setup();
  expect(screen.getByText("Take 2 of 2")).toBeTruthy();
  expect((screen.getByRole("button", { name: "Use this take" }) as HTMLButtonElement).disabled).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Previous take" }));
  expect(screen.getByText("Take 1 of 2")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Use this take" }));
  await waitFor(() => expect(api.chooseTake).toHaveBeenCalledWith("ds1", "b1_0002", 1));
  await waitFor(() => expect(p.onChanged).toHaveBeenCalledWith(chosen));
});

test("Approve sends the edited dataset text", async () => {
  const p = setup();
  fireEvent.change(screen.getByLabelText(/Dataset text/), { target: { value: "আমি ভাত খাই!" } });
  fireEvent.click(screen.getByRole("button", { name: /Approve/ }));
  await waitFor(() => expect(p.onApprove).toHaveBeenCalledWith("আমি ভাত খাই!"));
});

test("the dataset text autosaves after a pause", async () => {
  vi.mocked(api.patchClip).mockResolvedValue({ ...base, text_final: "x" });
  const p = setup();
  fireEvent.change(screen.getByLabelText(/Dataset text/), { target: { value: "x" } });
  await waitFor(() => expect(api.patchClip).toHaveBeenCalledWith("ds1", "b1_0002", { text_final: "x" }));
  await waitFor(() => expect(p.onChanged).toHaveBeenCalledWith({ id: "b1_0002", text_final: "x" }));
});

test("an edit typed just before Use this take is saved first", async () => {
  const calls: string[] = [];
  vi.mocked(api.patchClip).mockImplementation(async () => { calls.push("patch"); return { ...base, text_final: "x" }; });
  vi.mocked(api.chooseTake).mockImplementation(async () => { calls.push("take"); return base; });
  setup();
  fireEvent.click(screen.getByRole("button", { name: "Previous take" }));
  fireEvent.change(screen.getByLabelText(/Dataset text/), { target: { value: "x" } });
  fireEvent.click(screen.getByRole("button", { name: "Use this take" }));
  await waitFor(() => expect(calls).toEqual(["patch", "take"]));
  expect(api.patchClip).toHaveBeenCalledWith("ds1", "b1_0002", { text_final: "x" });
});

test("the take switcher plays the viewed take", () => {
  const { container } = render(
    <GeneratedCard clip={base} datasetId="ds1" onApprove={vi.fn()} onReject={vi.fn()} onChanged={vi.fn()} />,
  );
  const src = () => container.querySelector("audio")?.getAttribute("src") ?? "";
  expect(src()).toBe("/api/datasets/ds1/clips/b1_0002/audio?span=orig");
  fireEvent.click(screen.getByRole("button", { name: "Previous take" }));
  expect(src()).toBe("/api/datasets/ds1/clips/b1_0002/audio?take=1");
  fireEvent.click(screen.getByRole("button", { name: "Next take" }));
  expect(src()).toBe("/api/datasets/ds1/clips/b1_0002/audio?span=orig");
});
