import { describe, it, expect } from "vitest";
import { averageMetrics, latencyParts } from "./latency";
import type { Metrics } from "./protocol";

const spans = (stt: number | null, ttft: number, perceived: number) => ({ silence_wait_ms: null, stt_ms: stt,
  diar_wait_ms: null, retrieval_ms: null, llm_ttft_ms: ttft, filter_ms: 0, tts_first_audio_ms: 200, first_sentence_ms: null, tts_synth_first_ms: null, playback_ms: 10,
  perceived_ms: perceived, llm_total_ms: 1000, total_ms: 3000 });
const turn = (stt: number | null, ttft: number, perceived: number, synth?: number): Metrics => ({ turn_id: 1,
  source: stt == null ? "text" : "voice", interrupted: false, marks: {}, spans: spans(stt, ttft, perceived),
  ...(synth != null ? { tts: { synth_ms: synth, audio_s: 2, sentences: 1 } } : {}) });

describe("latencyParts", () => {
  it("shows the wait for the first sentence inside TTS first audio", () => {
    const m = turn(300, 400, 1000);
    m.spans = { ...m.spans, first_sentence_ms: 150, tts_synth_first_ms: 50 };
    expect(latencyParts(m).find(p => p.label === "TTS")?.value).toBe("0.20 s first audio (0.15 s waiting for the 1st sentence)");
  });
});

describe("averageMetrics", () => {
  it("is null with no turns", () => expect(averageMetrics([])).toBeNull());
  it("averages each span over the turns that have it", () => {
    const a = averageMetrics([turn(300, 400, 1000, 1000), turn(500, 600, 2000), turn(null, 500, 1500, 3000)])!;
    expect(a.spans.stt_ms).toBe(400);            // the typed turn has no STT time
    expect(a.spans.llm_ttft_ms).toBe(500);
    expect(a.spans.perceived_ms).toBe(1500);
    expect(a.tts?.synth_ms).toBe(2000);
    const parts = Object.fromEntries(latencyParts(a).map(p => [p.label, p.value]));
    expect(parts).toMatchObject({ STT: "0.40 s", LLM: "0.50 s first token, 1.00 s total",
      TTS: "0.20 s first audio, 2.00 s synth", Response: "1.50 s" });
  });
});
