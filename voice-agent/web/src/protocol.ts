export type WordAlignState = "off" | "loading" | "ready" | "error";
export type DiarMode = "ultra_low_latency" | "very_low_latency" | "low_latency";
export type DiarState = "off" | "loading" | "ready" | "error";
export type Status = "idle" | "listening" | "thinking" | "speaking";
export interface OutputFormat { sample_rate: number; channels: number; encoding: "pcm_s16le" }
export type BargeInMode = "off" | "onset" | "words";
export interface Defaults { system_prompt: string; temperature: number; top_p: number; max_tokens: number; voice: string; rag_template: string;
  /** Forced word alignment for TTS engines without word timings (absent: an older server). */
  word_align?: boolean;
  barge_in_mode?: BargeInMode; barge_in_min_ms?: number;
  /** Reference voice id and F5 sampling steps of a worker TTS model (null: none yet). */
  tts_ref?: string | null; nfe_step?: number | null;
  /** F5's bf16 + torch.compile path (false: fp32 eager, the old path); null: not a worker model; absent: older server. */
  f5_fast?: boolean | null;
  diarization?: boolean; diar_mode?: DiarMode; diar_wait_ms?: number;
  /** Tool calling with the server's mock shop (absent: an older server). */
  tools?: boolean;
  /** The Jev pipeline: early lookups and written quick lines (absent: an older server). */
  jev?: boolean;
  /** The short spoken lines of the Jev pipeline (absent: an older server). */
  quick_replies?: boolean;
  /** Reasoning effort of a cloud LLM (used only when ServerConfig.llm_reasoning is true). */
  reasoning?: Reasoning }
export type Reasoning = "off" | "low" | "medium" | "high";
export type Role = "stt_final" | "stt_realtime" | "tts" | "llm";
export interface CatalogEntry { slug: string; kind: "stt" | "tts" | "llm"; role: "final" | "realtime" | null; device: "cpu" | "cuda";
  vram_mb: number; runtime: "inprocess" | "worker"; streaming: boolean;
  /** TTS engine family (f5 | chatterbox | cosyvoice); absent on an older server. */
  family?: string;
  /** Display name: base models "Base · …"; runs their MLOps name then "(r-…)". Absent on an older server. */
  label?: string | null }
/** seconds: clip length (null until a docs clip downloads); warning: set for an F5 clip over 12 s (F5 garbles it). */
export interface TtsRef { id: string; label: string; seconds?: number | null; warning?: string | null;
  /** "model": a voice the run ships (Chatterbox voices/<speaker>.pt), shown as Voice; "clip": a reference clip. */
  kind?: "model" | "clip" }
/** v2 fields (stt_final … llm_vram_mb) are absent when the server runs without a model catalog. */
export interface ServerConfig { llm_backend: "transformers" | "llamacpp"; audio_io: "browser" | "server"; model_label: string;
  voices: string[]; output_format: OutputFormat | null; defaults: Defaults;
  stt_final?: string; stt_realtime?: string; tts?: string; gpu_total_mb?: number; llm_vram_mb?: number; barge_words_available?: boolean;
  diarization_available?: boolean;
  /** Catalog slug of the LLM in use and whether it can be switched (absent: no llm role on this server). */
  llm?: string; llm_switchable?: boolean;
  /** The LLM in use takes a reasoning effort (cloud models through OpenRouter). */
  llm_reasoning?: boolean;
  /** Features this server refuses, with the reason (keys: word_align, barge_in_words). */
  unsupported?: Record<string, string>;
  /** The server loaded a mock shop, so tools can be switched on; seller_prompt: the seller LLM's training prompt. */
  /** The server can run the Jev pipeline (mock shop and OpenRouter key). */
  jev_available?: boolean;
  tools_available?: boolean; seller_prompt?: string; seller_rag_template?: string;
  /** The Sellora chat LLM's training prompt and its knowledge-base RAG template (no tools). */
  sellora_prompt?: string; sellora_rag_template?: string;
  /** The Sonya test prompt for strong cloud LLMs (voicebot.shop.sonya). */
  sonya_prompt?: string }
/** One tool call of a reply: arguments as the model sent them (the raw text when not JSON), the shop's result. */
export interface ToolCall { name: string; arguments: unknown; result: unknown; ms: number }
export interface RagSettings { enabled: boolean; top_k: number; min_score: number; max_context_chars: number;
  chunk_size: number; chunk_overlap: number; embedder: string }
export interface RagEmbedder { slug: string; available: boolean; reason?: string }
export interface RagCollection { embedder: string; dim: number | null; state: "indexed" | "needs re-index" | "indexing";
  chunk_size: number; chunk_overlap: number }
export interface RagDocument { doc_id: string; name: string; ext: string; size: number; state: string; chunks: number }
export interface RagSource { name: string; chunk: number; score: number; preview: string }
export const SPANS = ["silence_wait_ms", "stt_ms", "diar_wait_ms", "retrieval_ms", "llm_ttft_ms", "filter_ms", "tts_first_audio_ms",
  "first_sentence_ms", "tts_synth_first_ms", "playback_ms", "perceived_ms", "llm_total_ms", "total_ms"] as const;
export type SpanName = (typeof SPANS)[number];
export interface Metrics { turn_id: number; source: "voice" | "text"; interrupted: boolean;
  marks: Record<string, number | null>; spans: Record<SpanName, number | null>;
  /** The turn's TTS totals (absent: an older server, or no sentence was synthesized). */
  tts?: { synth_ms: number; audio_s: number; sentences: number } }
export type ServerEvent = ({ type: "config" } & ServerConfig) | { type: "status"; state: Status }
  | { type: "user_transcript"; text: string; turn_id: number | null; speaker?: number | "unknown"; ignored?: boolean }
  | { type: "diarization"; state: DiarState; message?: string }
  | { type: "assistant_delta"; text: string }
  /** The call greeting starts (its reference clip plays; no user message, no LLM). */
  | { type: "assistant_start"; turn_id: number }
  /** One sentence of the reply; at_s is where its audio starts in the reply (null: no browser playback). */
  | { type: "assistant_segment"; turn_id: number; text: string; at_s: number | null }
  /** After a sentence is synthesized: when each of its words starts (null: spread them up to end_s). */
  | { type: "assistant_words"; turn_id: number; word_s: number[] | null; end_s: number }
  | { type: "word_align"; state: WordAlignState; message?: string } | { type: "assistant_done"; text: string; interrupted: boolean; heard: string | null }
  | { type: "barge_in"; turn_id: number }
  | ({ type: "metrics" } & Metrics) | { type: "error"; code: string; message: string }
  | { type: "catalog"; entries: CatalogEntry[] }
  | { type: "model_status"; role: Role; slug: string; state: "loading" | "ready" | "failed"; message?: string; load_ms?: number }
  | { type: "user_partial"; text: string }
  | { type: "rag_config"; settings: RagSettings; embedders: RagEmbedder[]; collection: RagCollection | null; error?: string }
  | { type: "rag_status"; documents: RagDocument[]; indexing: { done: number; total: number } | null }
  | { type: "rag_sources"; turn_id: number; sources: RagSource[] }
  | ({ type: "tool_call"; turn_id: number } & ToolCall);
export type ClientCommand = { type: "start_listening" } | { type: "stop_listening" } | { type: "stop_speaking" }
  | { type: "start_call" }
  | { type: "send_text"; text: string } | ({ type: "update_settings" } & Partial<Defaults>) | { type: "clear" }
  | { type: "playback_started"; turn_id: number }
  | { type: "playback_cut"; turn_id: number; heard: string } | { type: "select_model"; role: Role; slug: string }
  | ({ type: "update_rag" } & Partial<RagSettings>);
