import type { DateTimeString, UUID } from './common';

/** How long an OpenRouter model may reason before answering. Lower = faster replies. */
export type ReasoningEffort = 'none' | 'minimal' | 'low' | 'medium' | 'high';

/** off: every voice is answered; diarization: by the sound of the voice; isolation: the voice nearest the mic. */
export type SpeakerFilter = 'off' | 'diarization' | 'isolation';

/** Lightweight OpenRouter models offered for quick replies. */
export type QuickLineModel =
  | 'google/gemini-3.5-flash-lite'
  | 'google/gemini-2.5-flash-lite'
  | 'anthropic/claude-haiku-5.5';

export type EmbeddingMigrationStatus = 'running' | 'succeeded' | 'failed';

/** Effective values (saved value, else the env/code default) plus `*_is_default` flags. */
export interface AgentConfig {
  assistant_name: string;
  agency_name: string;
  /** Where the agent sends customers for details it doesn't have. */
  agency_phone: string;
  agency_address: string;
  prompt_identity_rules: string;
  prompt_is_default: boolean;
  greeting_inbound: string;
  greeting_inbound_is_default: boolean;
  greeting_coldcall: string;
  greeting_coldcall_is_default: boolean;
  /** A scheduled call to a lead with a booked viewing; greeting_coldcall is the rest. */
  greeting_followup: string;
  greeting_followup_is_default: boolean;

  /** Voice catalog slugs; null = the voice service's default. */
  llm_model: string | null;
  temperature: number | null;
  max_output_tokens: number | null;
  /** Only for LLMs whose catalog entry has `reasoning`. The saved value; null = the server default below. */
  reasoning_effort: ReasoningEffort | null;
  reasoning_effort_default: ReasoningEffort;
  /** The key itself is never returned. */
  has_api_key: boolean;
  /** False when SETTINGS_ENCRYPTION_KEY is unset: saving a key returns 400. */
  encryption_available: boolean;

  stt_model: string | null;
  tts_model: string | null;
  /** A reference voice id of tts_model (see VoiceRef). */
  tts_ref: string | null;
  tts_fast: boolean | null;
  tts_nfe_step: number | null;
  /** Comma-separated voice names whose স is spoken as শ; null = the service default. */
  tts_sh_voices: string | null;

  /** The caller may interrupt the agent. */
  barge_in_enabled: boolean;
  /** How the customer is told from other voices in the room. */
  speaker_filter: SpeakerFilter;
  /** The Jev pipeline: early searches and model-written quick replies. Off = the main LLM alone. */
  jev_enabled: boolean;
  /** A short line before the answer while a search or booking step runs. Off = silence until the answer. */
  quick_replies_enabled: boolean;
  /** Writes those lines; null = the service default. */
  quick_line_model: QuickLineModel | null;

  rag_enabled: boolean;
  rag_top_k: number;
  rag_similarity_threshold: number;
  embedding_model: string;
  chunk_size: number;
  chunk_overlap: number;
  embedding_migration_status: EmbeddingMigrationStatus | null;
  embedding_migration_target: string | null;
  embedding_migration_error: string | null;
  /** Sources the agent may search; empty = all ready sources. */
  rag_source_ids: UUID[];
  /** False = no OpenRouter key for embeddings, so the knowledge base can't work. */
  embedding_ready: boolean;

  updated_at: DateTimeString | null;
  /** The save went through but could not be fully checked (the voice service is down). */
  warning?: string | null;
}

/**
 * Only the fields sent are changed; null (or a blank string) resets a field to its default.
 * `api_key` is write-only: omitted/null keeps the saved key, "" clears it.
 * Null is ignored for barge_in_enabled, speaker_filter, jev_enabled, quick_replies_enabled, rag_enabled, rag_top_k, rag_similarity_threshold, chunk_size, chunk_overlap.
 */
export interface AgentConfigUpdate {
  assistant_name?: string | null;
  agency_name?: string | null;
  agency_phone?: string | null;
  agency_address?: string | null;
  prompt_identity_rules?: string | null;
  greeting_inbound?: string | null;
  greeting_coldcall?: string | null;
  greeting_followup?: string | null;

  llm_model?: string | null;
  /** 0..2 */
  temperature?: number | null;
  /** 1..32768 */
  max_output_tokens?: number | null;
  reasoning_effort?: ReasoningEffort | null;
  api_key?: string | null;

  stt_model?: string | null;
  /** Changing it without `tts_ref` resets `tts_ref` on the server. */
  tts_model?: string | null;
  tts_ref?: string | null;
  tts_fast?: boolean | null;
  /** 8..64 */
  tts_nfe_step?: number | null;
  tts_sh_voices?: string | null;

  barge_in_enabled?: boolean | null;
  speaker_filter?: SpeakerFilter | null;
  jev_enabled?: boolean | null;
  quick_replies_enabled?: boolean | null;
  quick_line_model?: QuickLineModel | null;

  rag_enabled?: boolean | null;
  /** 1..20 */
  rag_top_k?: number | null;
  /** 0..1 */
  rag_similarity_threshold?: number | null;
  /** 64..4096 */
  chunk_size?: number | null;
  /** 0..1024, must be smaller than chunk_size. */
  chunk_overlap?: number | null;
  /** Replaces the source scope; [] = all sources. */
  rag_source_ids?: UUID[] | null;
}

export interface ModelOption {
  id: string;
  label: string;
}

/** Picker suggestions for the knowledge base. Voice models come from the voice catalog. */
export interface AgentConfigOptions {
  embedding_models: ModelOption[];
  /** Allowed `{placeholders}` per template field. */
  placeholders: Record<string, string[]>;
}

export interface MigrateEmbeddingRequest {
  embedding_model: string;
}

export type VoiceModelKind = 'stt' | 'tts' | 'llm';

/** One model of the voice service's catalog (GET /api/voice/catalog). */
export interface VoiceCatalogEntry {
  slug: string;
  kind: VoiceModelKind;
  label: string;
  family: string;
  vram_mb: number;
  /** LLMs only: takes a reasoning effort. */
  reasoning: boolean;
}

/** A reference voice of a TTS model (GET /api/voice/refs). */
export interface VoiceRef {
  id: string;
  label: string;
  /** Clip length; null until a docs clip is downloaded or for a built-in voice. */
  seconds: number | null;
  /** Set for an F5 clip over 12 s (it garbles the speech); the text to show. */
  warning: string | null;
  kind: 'model' | 'clip';
}

export interface VoiceSlot {
  id: number;
  state: string;
  version: number;
}

/** GET /api/voice/status. */
export interface VoiceStatus {
  slots: VoiceSlot[];
  /** True while an LLM switch waits for calls to end: new calls get busy. */
  draining: boolean;
  version: number;
  /** The version being applied; null = every slot runs the latest settings. */
  pending_version: number | null;
  last_error: string | null;
  /** How many calls fit at once with the chosen models. */
  slot_limit: number;
}

/** The unsaved TTS choice to audition. `tts_model` must be a concrete slug. */
export interface VoicePreviewDraft {
  tts_model: string;
  tts_ref: string | null;
  tts_fast: boolean | null;
  tts_nfe_step: number | null;
  tts_sh_voices: string | null;
}

export interface VoicePreviewRequest {
  /** Empty = the service's sample line. At most 300 characters. */
  text?: string | null;
  draft: VoicePreviewDraft;
}
