import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { vi } from "vitest";
import * as api from "../api";
import { TopBar } from "../studio/TopBar";

vi.mock("../api", async (orig) => ({ ...(await orig<typeof import("../api")>()), getVoices: vi.fn() }));
vi.mock("../components/SystemLoad", () => ({ SystemLoad: () => null }));

const voices = [
  { id: "fake_lina", name: "Lina_ATN_news (fake)", category: "cloned", languages: ["bn"] },
  { id: "fake_premade", name: "Rachel", category: "premade", languages: ["en"] },
];

function setup() {
  const onCreate = vi.fn().mockResolvedValue(undefined);
  render(
    <TopBar datasets={[]} datasetId={null} onSelectDataset={() => {}} onCreateDataset={onCreate} onExport={() => {}}
      canExport={false} railOpen={false} onToggleRail={() => {}} />,
  );
  fireEvent.click(screen.getByRole("button", { name: "New dataset" }));
  fireEvent.change(screen.getByLabelText("Name"), { target: { value: " Lina " } });
  return onCreate;
}

beforeEach(() => {
  vi.mocked(api.getVoices).mockReset();
});

test("a YouTube dataset submits as before and never loads voices", async () => {
  const onCreate = setup();
  expect((screen.getByLabelText("YouTube / local video") as HTMLInputElement).checked).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Create dataset" }));
  await waitFor(() => expect(onCreate).toHaveBeenCalledWith({ name: "Lina", speaker: "", kind: "youtube" }));
  expect(api.getVoices).not.toHaveBeenCalled();
});

test("an ElevenLabs dataset submits the voice and model", async () => {
  vi.mocked(api.getVoices).mockResolvedValue(voices);
  const onCreate = setup();
  fireEvent.click(screen.getByLabelText("ElevenLabs voice"));
  const voice = (await screen.findByLabelText("Voice")) as HTMLSelectElement;
  await waitFor(() => expect(voice.value).toBe("fake_lina"));
  expect((screen.getByLabelText("Model") as HTMLSelectElement).value).toBe("eleven_v3");
  fireEvent.click(screen.getByRole("button", { name: "Create dataset" }));
  await waitFor(() =>
    expect(onCreate).toHaveBeenCalledWith({
      name: "Lina", speaker: "", kind: "elevenlabs", voice_id: "fake_lina", voice_name: "Lina_ATN_news (fake)",
      tts_model: "eleven_v3",
    }),
  );
});

test("the chosen model and voice are submitted", async () => {
  vi.mocked(api.getVoices).mockResolvedValue(voices);
  const onCreate = setup();
  fireEvent.click(screen.getByLabelText("ElevenLabs voice"));
  const voice = await screen.findByLabelText("Voice");
  await waitFor(() => expect((voice as HTMLSelectElement).value).toBe("fake_lina"));
  fireEvent.change(voice, { target: { value: "fake_premade" } });
  fireEvent.change(screen.getByLabelText("Model"), { target: { value: "eleven_v4" } });
  fireEvent.click(screen.getByRole("button", { name: "Create dataset" }));
  await waitFor(() =>
    expect(onCreate).toHaveBeenCalledWith(expect.objectContaining({ voice_id: "fake_premade", voice_name: "Rachel", tts_model: "eleven_v4" })),
  );
});

test("Eleven v4 Turbo is a model choice", async () => {
  vi.mocked(api.getVoices).mockResolvedValue(voices);
  const onCreate = setup();
  fireEvent.click(screen.getByLabelText("ElevenLabs voice"));
  const voice = await screen.findByLabelText("Voice");
  await waitFor(() => expect((voice as HTMLSelectElement).value).toBe("fake_lina"));
  const model = screen.getByLabelText("Model") as HTMLSelectElement;
  expect(Array.from(model.options).map((o) => [o.value, o.textContent])).toEqual([
    ["eleven_v3", "Eleven v3"], ["eleven_v4", "Eleven v4"], ["eleven_v4_turbo", "Eleven v4 Turbo"]]);
  fireEvent.change(model, { target: { value: "eleven_v4_turbo" } });
  fireEvent.click(screen.getByRole("button", { name: "Create dataset" }));
  await waitFor(() => expect(onCreate).toHaveBeenCalledWith(expect.objectContaining({ tts_model: "eleven_v4_turbo" })));
});

test("a voices error shows the key message and disables Create", async () => {
  vi.mocked(api.getVoices).mockRejectedValue(new api.ApiError(400, { detail: { error: "tts_key_missing", message: "x" } }));
  const onCreate = setup();
  fireEvent.click(screen.getByLabelText("ElevenLabs voice"));
  expect((await screen.findByRole("alert")).textContent).toContain("Set ELEVENLABS_TTS_KEY in youtube-tts-dataset/.env and restart.");
  expect((screen.getByRole("button", { name: "Create dataset" }) as HTMLButtonElement).disabled).toBe(true);
  expect(onCreate).not.toHaveBeenCalled();
});

test("a rejected key says the key was rejected", async () => {
  vi.mocked(api.getVoices).mockRejectedValue(new api.ApiError(400, { detail: { error: "tts_key_rejected", message: "x" } }));
  setup();
  fireEvent.click(screen.getByLabelText("ElevenLabs voice"));
  expect((await screen.findByRole("alert")).textContent).toBe(
    "ElevenLabs rejected the key. Check ELEVENLABS_TTS_KEY in youtube-tts-dataset/.env and restart.",
  );
});
