import { describe, it, expect } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { ChatTranscript } from "./ChatTranscript";

describe("ChatTranscript tool calls", () => {
  it("lists each call with its arguments and result", () => {
    const html = renderToStaticMarkup(<ChatTranscript partial={null} messages={[{ id: 1, role: "assistant", text: "ok",
      streaming: false, interrupted: false,
      tools: [{ name: "get_delivery_quote", arguments: { area: "মিরপুর" }, result: { charge: 60 }, ms: 3 }] }]} />);
    expect(html).toContain("Tool calls (1)");
    expect(html).toContain("get_delivery_quote");
    expect(html).toContain("{&quot;area&quot;:&quot;মিরপুর&quot;}");
    expect(html).toContain("{&quot;charge&quot;:60}");
  });
});

describe("ChatTranscript latency", () => {
  it("shows STT, LLM and TTS times in seconds under a reply", () => {
    const spans = { silence_wait_ms: 600, stt_ms: 320, diar_wait_ms: null, retrieval_ms: null, llm_ttft_ms: 410,
      filter_ms: 0, tts_first_audio_ms: 250, first_sentence_ms: 150, tts_synth_first_ms: 100, playback_ms: 20, perceived_ms: 1600, llm_total_ms: 1200, total_ms: 5000 };
    const html = renderToStaticMarkup(<ChatTranscript partial={null} messages={[{ id: 1, role: "assistant", text: "ok",
      streaming: false, interrupted: false,
      metrics: { turn_id: 1, source: "voice", interrupted: false, marks: {}, spans,
        tts: { synth_ms: 2100, audio_s: 4.5, sentences: 2 } } }]} />);
    expect(html).toContain("<b>STT</b> 0.32 s");
    expect(html).toContain("<b>LLM</b> 0.41 s first token, 1.20 s total");
    expect(html).toContain("<b>TTS</b> 0.25 s first audio, 2.10 s synth");
    expect(html).toContain("<b>Response</b> 1.60 s");
    expect(html).not.toContain("RAG");
  });
});
