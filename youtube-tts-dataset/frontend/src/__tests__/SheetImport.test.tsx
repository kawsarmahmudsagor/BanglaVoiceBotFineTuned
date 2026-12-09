import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { vi } from "vitest";
import * as api from "../api";
import { SheetImport } from "../studio/SheetImport";
import type { SheetPlan, StudioVideo, Subscription } from "../types";

vi.mock("../api", async (orig) => {
  const real = await orig<typeof import("../api")>();
  return { ...real, uploadSheet: vi.fn(), getPlan: vi.fn(), getSubscription: vi.fn(), startBatch: vi.fn() };
});

const plan: SheetPlan = {
  conversations: [
    { conv: "Order", lines: 3, chars: 100, dup: 1, cut: 0 },
    { conv: "Refund", lines: 2, chars: 100, dup: 0, cut: 2 },
  ],
  lines: 5,
  chars: 200,
  pilot: { conv: "Order", lines: 3, chars: 100 },
};
const sub = (remaining: number): Subscription => ({ remaining, limit: 1000, used: 1000 - remaining, reset_unix: 1796000000, tier: "creator" });
const batch = (over: Partial<StudioVideo> = {}): StudioVideo => ({
  id: "b1", title: "sheet.xlsx", url: "", source: "sheet", status: "awaiting_cut", error: null, warning: null,
  duration_s: 0, media_ready: false, cuts: null, removed: null, stages: {} as StudioVideo["stages"],
  clips: { total: 0, kept: 0, flagged: 0, dropped: 0 },
  tts: { side: "seller", credit_cap: null, chars_used: 0, pause_reason: null, pilot: false, parent: null, stability: null, lines: { total: 0, done: 0, failed: 0, skipped: 0 } },
  ...over,
});

beforeEach(() => {
  vi.mocked(api.getPlan).mockResolvedValue(plan);
  vi.mocked(api.getSubscription).mockResolvedValue(sub(150));
  vi.mocked(api.startBatch).mockResolvedValue({ video_id: "b1", credit_cap: 150 });
  vi.mocked(api.uploadSheet).mockResolvedValue({ video_id: "b1" });
});
afterEach(() => vi.clearAllMocks());

const file = () => new File(["x"], "orders.xlsx");
const choose = (f: File) => fireEvent.change(screen.getByLabelText("Choose a sheet"), { target: { files: [f] } });

test("without a batch it offers the sheet drop zone with Seller selected", async () => {
  const onUploaded = vi.fn();
  render(<SheetImport datasetId="d1" video={null} onUploaded={onUploaded} onStarted={() => {}} />);
  expect((screen.getByRole("radio", { name: "Seller (বিক্রেতা)" }) as HTMLInputElement).checked).toBe(true);
  const f = file();
  choose(f);
  await waitFor(() => expect(api.uploadSheet).toHaveBeenCalledWith("d1", f, "seller", expect.any(Function)));
  await waitFor(() => expect(onUploaded).toHaveBeenCalledWith("b1"));
});

test("the Customer side is sent as side=customer", async () => {
  render(<SheetImport datasetId="d1" video={null} onUploaded={() => {}} onStarted={() => {}} />);
  fireEvent.click(screen.getByRole("radio", { name: "Customer" }));
  const f = file();
  choose(f);
  await waitFor(() => expect(api.uploadSheet).toHaveBeenCalledWith("d1", f, "customer", expect.any(Function)));
});

test("a duplicate sheet opens the existing batch", async () => {
  const onUploaded = vi.fn();
  vi.mocked(api.uploadSheet).mockRejectedValue(new api.UploadError(409, "already imported", "old1"));
  render(<SheetImport datasetId="d1" video={null} onUploaded={onUploaded} onStarted={() => {}} />);
  choose(file());
  await waitFor(() => expect(onUploaded).toHaveBeenCalledWith("old1"));
});

test("an upload error is shown", async () => {
  vi.mocked(api.uploadSheet).mockRejectedValue(new api.UploadError(400, "no sheet has a Seller column", undefined));
  render(<SheetImport datasetId="d1" video={null} onUploaded={() => {}} onStarted={() => {}} />);
  choose(file());
  expect((await screen.findByRole("alert")).textContent).toContain("no sheet has a Seller column");
});

test("the plan lists conversations, totals and credits", async () => {
  render(<SheetImport datasetId="d1" video={batch()} onUploaded={() => {}} onStarted={() => {}} />);
  expect(await screen.findByText("Order")).toBeTruthy();
  expect(screen.getByText("Refund")).toBeTruthy();
  expect(screen.getByText("5 lines · 200 characters planned")).toBeTruthy();
  expect((await screen.findByText(/^Credits left: 150 · resets /)).textContent).toMatch(/resets \S/);
  expect(api.getPlan).toHaveBeenCalledWith("d1", "b1");
  expect(screen.getByRole("button", { name: "Generate pilot (100 credits)" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Generate all (200 credits)" })).toBeTruthy();
});

test("the cap defaults to the smaller of the plan and the credits, is clamped, and warns", async () => {
  render(<SheetImport datasetId="d1" video={batch()} onUploaded={() => {}} onStarted={() => {}} />);
  const cap = (await screen.findByLabelText("Credit cap")) as HTMLInputElement;
  await waitFor(() => expect(cap.value).toBe("150"));
  expect(screen.getByText("Generation stops after about 3 lines.")).toBeTruthy();
  fireEvent.change(cap, { target: { value: "9999" } });
  expect(cap.value).toBe("150");
  fireEvent.change(cap, { target: { value: "100" } });
  expect(screen.getByText("Generation stops after about 2 lines.")).toBeTruthy();
});

test("no warning when the plan fits the credits", async () => {
  vi.mocked(api.getSubscription).mockResolvedValue(sub(5000));
  render(<SheetImport datasetId="d1" video={batch()} onUploaded={() => {}} onStarted={() => {}} />);
  const cap = (await screen.findByLabelText("Credit cap")) as HTMLInputElement;
  await waitFor(() => expect(cap.value).toBe("200"));
  expect(screen.queryByText(/Generation stops/)).toBeNull();
});

test("Generate all and Generate pilot send the cap, stability and pilot flag", async () => {
  const onStarted = vi.fn();
  render(<SheetImport datasetId="d1" video={batch()} onUploaded={() => {}} onStarted={onStarted} />);
  await screen.findByRole("button", { name: "Generate all (200 credits)" });
  await waitFor(() => expect((screen.getByLabelText("Credit cap") as HTMLInputElement).value).toBe("150"));
  expect((screen.getByRole("radio", { name: "Natural" }) as HTMLInputElement).checked).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Generate pilot (100 credits)" }));
  await waitFor(() => expect(api.startBatch).toHaveBeenCalledWith("d1", "b1", { credit_cap: 150, stability: 0.5, pilot: true }));
  fireEvent.click(screen.getByRole("radio", { name: "Robust" }));
  fireEvent.click(screen.getByRole("button", { name: "Generate all (200 credits)" }));
  await waitFor(() => expect(api.startBatch).toHaveBeenLastCalledWith("d1", "b1", { credit_cap: 150, stability: 1, pilot: false }));
  await waitFor(() => expect(onStarted).toHaveBeenCalledWith("b1"));
});

test("a second sheet is not accepted while one uploads", async () => {
  vi.mocked(api.uploadSheet).mockReturnValue(new Promise(() => {}));
  render(<SheetImport datasetId="d1" video={null} onUploaded={() => {}} onStarted={() => {}} />);
  choose(file());
  await waitFor(() => expect((screen.getByLabelText("Choose a sheet") as HTMLInputElement).disabled).toBe(true));
  choose(file());
  expect(api.uploadSheet).toHaveBeenCalledTimes(1);
});

test("a done pilot without a stability falls back to Natural", async () => {
  const pilot = batch({ id: "p1", status: "done", tts: { ...batch().tts!, pilot: true, parent: "b1", credit_cap: 80, stability: null } });
  render(<SheetImport datasetId="d1" video={pilot} onUploaded={() => {}} onStarted={() => {}} />);
  fireEvent.click(screen.getByRole("button", { name: "Generate all with these settings" }));
  await waitFor(() => expect(api.startBatch).toHaveBeenCalledWith("d1", "b1", { credit_cap: 150, stability: 0.5, pilot: false }));
});

test("a failed start shows its error", async () => {
  vi.mocked(api.startBatch).mockRejectedValue(new api.ApiError(409, { detail: "batch is already running" }));
  render(<SheetImport datasetId="d1" video={batch()} onUploaded={() => {}} onStarted={() => {}} />);
  fireEvent.click(await screen.findByRole("button", { name: "Generate all (200 credits)" }));
  expect((await screen.findByRole("alert")).textContent).toContain("batch is already running");
});

test("a rejected key says what to fix and still allows a cap", async () => {
  vi.mocked(api.getSubscription).mockRejectedValue(new api.ApiError(400, { detail: { error: "tts_key_rejected", message: "ElevenLabs rejected the key" } }));
  render(<SheetImport datasetId="d1" video={batch()} onUploaded={() => {}} onStarted={() => {}} />);
  expect((await screen.findByRole("alert")).textContent).toContain("ElevenLabs rejected the key");
  expect((screen.getByLabelText("Credit cap") as HTMLInputElement).value).toBe("200");
});

test("a done pilot offers Generate all with these settings, starting the parent", async () => {
  const onStarted = vi.fn();
  const pilot = batch({
    id: "p1", status: "done",
    tts: { side: "seller", credit_cap: 120, chars_used: 100, pause_reason: null, pilot: true, parent: "b1", stability: 1, lines: { total: 3, done: 3, failed: 0, skipped: 0 } },
  });
  render(<SheetImport datasetId="d1" video={pilot} onUploaded={() => {}} onStarted={onStarted} />);
  fireEvent.click(screen.getByRole("button", { name: "Generate all with these settings" }));
  // the cap covers the rest of the sheet (the parent's plan), up to the credits left; not the pilot's cap
  await waitFor(() => expect(api.startBatch).toHaveBeenCalledWith("d1", "b1", { credit_cap: 150, stability: 1, pilot: false }));
  await waitFor(() => expect(onStarted).toHaveBeenCalledWith("b1"));
  expect(api.getPlan).toHaveBeenCalledWith("d1", "b1");
});

test("with credits to spare, Generate all with these settings caps at the parent's plan", async () => {
  vi.mocked(api.getSubscription).mockResolvedValue(sub(5000));
  const pilot = batch({ id: "p1", status: "done", tts: { ...batch().tts!, pilot: true, parent: "b1", credit_cap: 80, stability: 0 } });
  render(<SheetImport datasetId="d1" video={pilot} onUploaded={() => {}} onStarted={() => {}} />);
  fireEvent.click(screen.getByRole("button", { name: "Generate all with these settings" }));
  await waitFor(() => expect(api.startBatch).toHaveBeenCalledWith("d1", "b1", { credit_cap: 200, stability: 0, pilot: false }));
});

test("clearing the cap keeps the field empty and disables the generate buttons", async () => {
  render(<SheetImport datasetId="d1" video={batch()} onUploaded={() => {}} onStarted={() => {}} />);
  const cap = (await screen.findByLabelText("Credit cap")) as HTMLInputElement;
  fireEvent.change(cap, { target: { value: "" } });
  expect(cap.value).toBe("");
  const all = screen.getByRole("button", { name: "Generate all (200 credits)" }) as HTMLButtonElement;
  const pilot = screen.getByRole("button", { name: "Generate pilot (100 credits)" }) as HTMLButtonElement;
  expect(all.disabled).toBe(true);
  expect(pilot.disabled).toBe(true);
  fireEvent.click(all);
  expect(api.startBatch).not.toHaveBeenCalled();
  fireEvent.change(cap, { target: { value: "120" } });
  expect(all.disabled).toBe(false);
  fireEvent.click(all);
  await waitFor(() => expect(api.startBatch).toHaveBeenCalledWith("d1", "b1", { credit_cap: 120, stability: 0.5, pilot: false }));
});

test("no credits left says so and blocks generating", async () => {
  vi.mocked(api.getSubscription).mockResolvedValue(sub(0));
  render(<SheetImport datasetId="d1" video={batch()} onUploaded={() => {}} onStarted={() => {}} />);
  expect(await screen.findByText("No credits left.")).toBeTruthy();
  expect((screen.getByRole("button", { name: "Generate all (200 credits)" }) as HTMLButtonElement).disabled).toBe(true);
});

test("the drop zone takes an .xlsx sheet or a .txt transcript", async () => {
  render(<SheetImport datasetId="d1" video={null} onUploaded={() => {}} onStarted={() => {}} />);
  expect(screen.getByText(/Drop an \.xlsx sheet or a \.txt transcript/)).toBeTruthy();
  expect((screen.getByLabelText("Choose a sheet") as HTMLInputElement).accept).toBe(".xlsx,.txt");
  expect(screen.getByText("Text files: every line is spoken")).toBeTruthy();
  const f = new File(["এক।"], "s.txt");
  choose(f);
  await waitFor(() => expect(api.uploadSheet).toHaveBeenCalledWith("d1", f, "seller", expect.any(Function)));
});

test("a transcript's pilot is its first lines", async () => {
  vi.mocked(api.getPlan).mockResolvedValue({
    conversations: [{ conv: "s.txt", lines: 97, chars: 15472, dup: 0, cut: 0 }], lines: 97, chars: 15472,
    pilot: { conv: "s.txt", lines: 10, chars: 640 },
  });
  vi.mocked(api.getSubscription).mockResolvedValue(sub(19617));
  render(<SheetImport datasetId="d1" video={batch({ title: "s.txt", source: "transcript", tts: { ...batch().tts!, side: null } })} onUploaded={() => {}} onStarted={() => {}} />);
  expect(await screen.findByRole("button", { name: "Generate pilot (first 10 lines, 640 credits)" })).toBeTruthy();
  expect(screen.getByText(/The pilot generates the first 10 lines/).textContent).not.toMatch(/sheet/);
});

test("a done transcript pilot talks about the transcript, not a sheet", async () => {
  const pilot = batch({ id: "p1", title: "s.txt (pilot)", source: "transcript", status: "done",
    tts: { ...batch().tts!, side: null, pilot: true, parent: "b1", credit_cap: 80, stability: 0.5 } });
  vi.mocked(api.getPlan).mockResolvedValue({ ...plan, chars: 0, lines: 0 });
  render(<SheetImport datasetId="d1" video={pilot} onUploaded={() => {}} onStarted={() => {}} />);
  expect(screen.getByText("Pilot finished. Review its clips, then generate the rest of the transcript.")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Generate all with these settings" }));
  expect((await screen.findByRole("alert")).textContent).toBe("Nothing left to generate in this transcript.");
});
