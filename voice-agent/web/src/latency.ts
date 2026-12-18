import type { Metrics } from "./protocol";

/** 1234 -> "1.23 s"; null -> null. */
export function secs(ms: number | null | undefined): string | null {
  return ms == null ? null : `${(ms / 1000).toFixed(2)} s`;
}

export interface LatencyPart { label: string; value: string; title: string }

/** The mean of each span over the turns that have it (null where none has it); TTS totals likewise. */
export function averageMetrics(list: Metrics[]): Metrics | null {
  if (list.length === 0) return null;
  const mean = (xs: (number | null | undefined)[]) => {
    const v = xs.filter((x): x is number => x != null);
    return v.length ? Math.round(v.reduce((a, b) => a + b, 0) / v.length) : null;
  };
  const keys = Object.keys(list[list.length - 1].spans) as (keyof Metrics["spans"])[];
  const spans = Object.fromEntries(keys.map(k => [k, mean(list.map(m => m.spans[k]))])) as Metrics["spans"];
  const withTts = list.filter(m => m.tts);
  const synth = mean(withTts.map(m => m.tts!.synth_ms));
  const tts = synth == null ? undefined : { synth_ms: synth, sentences: withTts.length,
    audio_s: withTts.reduce((a, m) => a + m.tts!.audio_s, 0) / withTts.length };
  return { turn_id: list[list.length - 1].turn_id, source: "voice", interrupted: false, marks: {}, spans, ...(tts ? { tts } : {}) };
}

/** One turn's STT / LLM / TTS / response times, in seconds, for the chat's latency line. */
export function latencyParts(m: Metrics): LatencyPart[] {
  const s = m.spans;
  const out: LatencyPart[] = [];
  const stt = secs(s.stt_ms);
  if (stt) out.push({ label: "STT", value: stt, title: "end of speech recording to final transcript" });
  const rag = secs(s.retrieval_ms);
  if (rag) out.push({ label: "RAG", value: rag, title: "knowledge retrieval" });
  const ttft = secs(s.llm_ttft_ms), llm = secs(s.llm_total_ms);
  if (ttft || llm) out.push({ label: "LLM", value: [ttft && `${ttft} first token`, llm && `${llm} total`].filter(Boolean).join(", "),
    title: "LLM time to first token, and until the reply finished streaming" });
  const first = secs(s.tts_first_audio_ms), synth = secs(m.tts?.synth_ms), wait = secs(s.first_sentence_ms);
  const firstText = first && (wait ? `${first} first audio (${wait} waiting for the 1st sentence)` : `${first} first audio`);
  if (first || synth) out.push({ label: "TTS", value: [firstText, synth && `${synth} synth`].filter(Boolean).join(", "),
    title: m.tts ? `time to the first audio, and all ${m.tts.sentences} sentence(s) synthesized (${m.tts.audio_s.toFixed(2)} s of audio)`
      : "time to the first audio" });
  const resp = secs(s.perceived_ms);
  if (resp) out.push({ label: "Response", value: resp, title: "end of your speech (or send) until the bot was heard" });
  return out;
}
