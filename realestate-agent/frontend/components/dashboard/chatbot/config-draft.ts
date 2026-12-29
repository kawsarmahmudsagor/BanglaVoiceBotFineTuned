import type {
  AgentConfig,
  AgentConfigUpdate,
  QuickLineModel,
  ReasoningEffort,
  SpeakerFilter,
  UUID,
  VoiceCatalogEntry,
} from '@/lib/api-client';

/**
 * What the Chatbot form holds while it is being edited. Numbers stay strings until Save parses
 * them, so a half-typed value never jumps. Template fields are `null` when they will be reset to
 * the built-in default on save.
 */
export interface ConfigDraft {
  assistant_name: string;
  agency_name: string;
  agency_phone: string;
  agency_address: string;
  prompt_identity_rules: string;
  greeting_inbound: string | null;
  greeting_coldcall: string | null;
  greeting_followup: string | null;

  /** '' = the voice service's default model, for every model field below. */
  llm_model: string;
  temperature: string;
  max_output_tokens: string;
  /** '' = the server default. */
  reasoning_effort: ReasoningEffort | '';
  /** Write-only: null keeps the saved key, '' removes it, anything else replaces it. */
  api_key: string | null;

  stt_model: string;
  tts_model: string;
  /** A reference voice id of tts_model. */
  tts_ref: string;
  /** null = the service default. */
  tts_fast: boolean | null;
  tts_nfe_step: string;
  /** Comma-separated voice names whose স is spoken as শ. */
  tts_sh_voices: string;

  barge_in_enabled: boolean;
  speaker_filter: SpeakerFilter;
  jev_enabled: boolean;
  quick_replies_enabled: boolean;
  /** '' = the service default. */
  quick_line_model: QuickLineModel | '';

  rag_enabled: boolean;
  rag_top_k: number;
  rag_similarity_threshold: number;
  chunk_size: string;
  chunk_overlap: string;
  rag_source_ids: UUID[];
}

export type DraftKey = keyof ConfigDraft;

/** Which tab each field is on, so a refused value can switch to it. */
export const FIELD_TAB: Record<DraftKey, ChatbotTab> = {
  assistant_name: 'agent',
  agency_name: 'agent',
  agency_phone: 'agent',
  agency_address: 'agent',
  prompt_identity_rules: 'agent',
  greeting_inbound: 'agent',
  greeting_coldcall: 'agent',
  greeting_followup: 'agent',
  llm_model: 'model',
  temperature: 'model',
  max_output_tokens: 'model',
  reasoning_effort: 'model',
  api_key: 'model',
  stt_model: 'model',
  tts_model: 'model',
  tts_ref: 'model',
  tts_fast: 'model',
  tts_nfe_step: 'model',
  tts_sh_voices: 'model',
  barge_in_enabled: 'model',
  speaker_filter: 'model',
  jev_enabled: 'model',
  quick_replies_enabled: 'model',
  quick_line_model: 'model',
  rag_enabled: 'knowledge',
  rag_top_k: 'knowledge',
  rag_similarity_threshold: 'knowledge',
  chunk_size: 'knowledge',
  chunk_overlap: 'knowledge',
  rag_source_ids: 'knowledge',
};

export type ChatbotTab = 'agent' | 'model' | 'knowledge';
export const CHATBOT_TABS: ChatbotTab[] = ['agent', 'model', 'knowledge'];

export function draftFrom(config: AgentConfig): ConfigDraft {
  return {
    assistant_name: config.assistant_name,
    agency_name: config.agency_name,
    agency_phone: config.agency_phone,
    agency_address: config.agency_address,
    prompt_identity_rules: config.prompt_identity_rules,
    greeting_inbound: config.greeting_inbound,
    greeting_coldcall: config.greeting_coldcall,
    greeting_followup: config.greeting_followup,
    llm_model: config.llm_model ?? '',
    temperature: config.temperature === null ? '' : String(config.temperature),
    max_output_tokens: config.max_output_tokens === null ? '' : String(config.max_output_tokens),
    reasoning_effort: config.reasoning_effort ?? '',
    api_key: null,
    stt_model: config.stt_model ?? '',
    tts_model: config.tts_model ?? '',
    tts_ref: config.tts_ref ?? '',
    tts_fast: config.tts_fast,
    tts_nfe_step: config.tts_nfe_step === null ? '' : String(config.tts_nfe_step),
    tts_sh_voices: config.tts_sh_voices ?? '',
    barge_in_enabled: config.barge_in_enabled,
    speaker_filter: config.speaker_filter,
    jev_enabled: config.jev_enabled,
    quick_replies_enabled: config.quick_replies_enabled,
    quick_line_model: config.quick_line_model ?? '',
    rag_enabled: config.rag_enabled,
    rag_top_k: config.rag_top_k,
    rag_similarity_threshold: config.rag_similarity_threshold,
    chunk_size: String(config.chunk_size),
    chunk_overlap: String(config.chunk_overlap),
    rag_source_ids: [...config.rag_source_ids],
  };
}

function same(a: unknown, b: unknown): boolean {
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((v) => b.includes(v));
  }
  return a === b;
}

/** The fields whose draft value differs from what is saved. */
export function changedKeys(draft: ConfigDraft, saved: AgentConfig): DraftKey[] {
  const base = draftFrom(saved);
  return (Object.keys(draft) as DraftKey[]).filter((key) => !same(draft[key], base[key]));
}

/** Takes a newer saved config (a poll, a prompt reset) without losing fields being edited:
 * a field still equal to the old saved value follows the new one. */
export function rebase(draft: ConfigDraft, oldSaved: AgentConfig, newSaved: AgentConfig) {
  const before = draftFrom(oldSaved);
  const after = draftFrom(newSaved);
  const next = { ...draft };
  for (const key of Object.keys(draft) as DraftKey[]) {
    if (same(draft[key], before[key])) {
      (next as Record<DraftKey, unknown>)[key] = after[key];
    }
  }
  return next;
}

/** Picking another TTS model drops the reference voice: a clip belongs to one model (the server
 * does the same). Going back to the saved model brings the saved reference back. */
export function changeTtsModel(draft: ConfigDraft, saved: AgentConfig, model: string): ConfigDraft {
  const keep = model === (saved.tts_model ?? '');
  return { ...draft, tts_model: model, tts_ref: keep ? (saved.tts_ref ?? '') : '' };
}

/** Whether the chosen LLM takes a reasoning effort. False for a model the catalog doesn't know,
 * and for the service default (the catalog doesn't say which model that is). */
export function llmSupportsReasoning(
  catalog: VoiceCatalogEntry[] | undefined,
  slug: string
): boolean {
  return Boolean(
    slug && catalog?.some((entry) => entry.kind === 'llm' && entry.slug === slug && entry.reasoning)
  );
}

export type FieldErrors = Partial<Record<DraftKey, string>>;

/** The F5 step counts the voice service accepts for a preview and a call. */
export const NFE_STEP_MIN = 8;
export const NFE_STEP_MAX = 64;

function wholeIn(text: string, min: number, max: number): number | null {
  if (!/^\s*\d+\s*$/.test(text)) return null;
  const value = Number.parseInt(text, 10);
  return value >= min && value <= max ? value : null;
}

/** The PATCH body for the changed fields, or the per-field reasons it can't be sent. */
export function buildUpdate(
  draft: ConfigDraft,
  saved: AgentConfig
): { payload: AgentConfigUpdate } | { errors: FieldErrors } {
  const payload: AgentConfigUpdate = {};
  const errors: FieldErrors = {};

  for (const key of changedKeys(draft, saved)) {
    switch (key) {
      case 'assistant_name':
      case 'agency_name': {
        const value = draft[key].trim();
        if (!value) errors[key] = 'Enter a name, or put back the saved one.';
        else payload[key] = value;
        break;
      }
      case 'agency_phone':
      case 'agency_address':
        // Blank = back to the default.
        payload[key] = draft[key].trim() || null;
        break;
      case 'prompt_identity_rules':
        if (!draft.prompt_identity_rules.trim()) {
          errors[key] = 'The instructions can’t be empty. Use “Reset to default” instead.';
        } else payload[key] = draft.prompt_identity_rules;
        break;
      case 'greeting_inbound':
      case 'greeting_coldcall':
      case 'greeting_followup':
        // null or blank = back to the default.
        payload[key] = draft[key]?.trim() ? draft[key] : null;
        break;
      case 'llm_model':
      case 'stt_model':
      case 'tts_model':
      case 'tts_ref':
      case 'tts_sh_voices':
        // Blank = back to the voice service's default.
        payload[key] = draft[key].trim() || null;
        break;
      case 'tts_nfe_step': {
        const text = draft.tts_nfe_step.trim();
        if (!text) payload.tts_nfe_step = null;
        else {
          const value = wholeIn(text, NFE_STEP_MIN, NFE_STEP_MAX);
          if (value === null) {
            errors.tts_nfe_step = `Use a whole number from ${NFE_STEP_MIN} to ${NFE_STEP_MAX}, or leave it blank.`;
          } else payload.tts_nfe_step = value;
        }
        break;
      }
      case 'temperature': {
        const text = draft.temperature.trim();
        if (!text) payload.temperature = null;
        else {
          const value = Number(text);
          if (!Number.isFinite(value) || value < 0 || value > 2) {
            errors.temperature = 'Use a number from 0 to 2, or leave it blank.';
          } else payload.temperature = value;
        }
        break;
      }
      case 'max_output_tokens': {
        const text = draft.max_output_tokens.trim();
        if (!text) payload.max_output_tokens = null;
        else {
          const value = wholeIn(text, 1, 32768);
          if (value === null) errors.max_output_tokens = 'Use a whole number from 1 to 32,768.';
          else payload.max_output_tokens = value;
        }
        break;
      }
      case 'reasoning_effort':
        payload.reasoning_effort = draft.reasoning_effort || null;
        break;
      case 'api_key':
        payload.api_key = draft.api_key;
        break;
      case 'chunk_size': {
        const value = wholeIn(draft.chunk_size, 64, 4096);
        if (value === null) errors.chunk_size = 'Use a whole number from 64 to 4,096.';
        else payload.chunk_size = value;
        break;
      }
      case 'chunk_overlap': {
        const value = wholeIn(draft.chunk_overlap, 0, 1024);
        if (value === null) errors.chunk_overlap = 'Use a whole number from 0 to 1,024.';
        else payload.chunk_overlap = value;
        break;
      }
      default:
        (payload as Record<string, unknown>)[key] = draft[key];
    }
  }

  const size = wholeIn(draft.chunk_size, 64, 4096);
  const overlap = wholeIn(draft.chunk_overlap, 0, 1024);
  if (size !== null && overlap !== null && overlap >= size && !errors.chunk_overlap) {
    errors.chunk_overlap = 'The overlap must be smaller than the chunk size.';
  }

  return Object.keys(errors).length ? { errors } : { payload };
}

/** Maps a server refusal ("greeting_inbound: Unknown placeholder {x}", or several joined by
 * "; ") onto the fields it names. Unmatched text comes back as `rest`. */
export function parseServerErrors(message: string): { errors: FieldErrors; rest: string | null } {
  const errors: FieldErrors = {};
  const rest: string[] = [];
  for (const part of message.split('; ')) {
    const match = /^([a-z_]+)(?:\.\d+)?: ([\s\S]+)$/.exec(part.trim());
    if (match && match[1] in FIELD_TAB) errors[match[1] as DraftKey] = match[2];
    else if (part.trim()) rest.push(part.trim());
  }
  return { errors, rest: rest.length ? rest.join(' ') : null };
}
