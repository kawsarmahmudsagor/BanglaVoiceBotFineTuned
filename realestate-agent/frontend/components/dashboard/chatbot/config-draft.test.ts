import { describe, expect, it } from 'vitest';
import type { AgentConfig, VoiceCatalogEntry } from '@/lib/api-client';
import { buildUpdate, changeTtsModel, draftFrom, llmSupportsReasoning } from './config-draft';

const config: AgentConfig = {
  assistant_name: 'Sam',
  agency_name: 'Agency',
  agency_phone: '000',
  agency_address: 'Road 1',
  prompt_identity_rules: 'rules',
  prompt_is_default: true,
  greeting_inbound: 'hi',
  greeting_inbound_is_default: true,
  greeting_coldcall: 'hello',
  greeting_coldcall_is_default: true,
  greeting_followup: 'again',
  greeting_followup_is_default: true,
  llm_model: 'gpt-6-luna',
  temperature: null,
  max_output_tokens: null,
  reasoning_effort: null,
  reasoning_effort_default: 'minimal',
  has_api_key: false,
  encryption_available: true,
  stt_model: 'indicconformer-bn',
  tts_model: 'f5-farhan',
  tts_ref: 'run:farhan-1',
  tts_fast: null,
  tts_nfe_step: null,
  tts_sh_voices: null,
  barge_in_enabled: true,
  speaker_filter: 'diarization',
  jev_enabled: false,
  quick_replies_enabled: true,
  quick_line_model: null,
  rag_enabled: true,
  rag_top_k: 4,
  rag_similarity_threshold: 0.3,
  embedding_model: 'e',
  chunk_size: 512,
  chunk_overlap: 64,
  embedding_migration_status: null,
  embedding_migration_target: null,
  embedding_migration_error: null,
  rag_source_ids: [],
  embedding_ready: true,
  updated_at: null,
};

const catalog: VoiceCatalogEntry[] = [
  {
    slug: 'gpt-6-luna',
    kind: 'llm',
    label: 'GPT-6 Luna',
    family: 'openrouter',
    vram_mb: 0,
    reasoning: true,
  },
  {
    slug: 'gemma-4',
    kind: 'llm',
    label: 'Gemma 4',
    family: 'gemma',
    vram_mb: 9000,
    reasoning: false,
  },
  {
    slug: 'f5-farhan',
    kind: 'tts',
    label: 'F5 Farhan',
    family: 'f5',
    vram_mb: 4000,
    reasoning: false,
  },
];

describe('changeTtsModel', () => {
  it('changing tts_model clears tts_ref', () => {
    const draft = draftFrom(config);
    const next = changeTtsModel(draft, config, 'chatterbox-bn');
    expect(next.tts_model).toBe('chatterbox-bn');
    expect(next.tts_ref).toBe('');
  });

  it('going back to the saved tts_model brings the saved tts_ref back', () => {
    const draft = changeTtsModel(draftFrom(config), config, 'chatterbox-bn');
    expect(changeTtsModel(draft, config, 'f5-farhan').tts_ref).toBe('run:farhan-1');
  });
});

describe('buildUpdate', () => {
  it('draft to payload has no provider fields', () => {
    const draft = {
      ...changeTtsModel(draftFrom(config), config, 'chatterbox-bn'),
      llm_model: 'gemma-4',
      stt_model: '',
      tts_nfe_step: '24',
      tts_fast: false,
    };
    const built = buildUpdate(draft, config);
    expect('payload' in built).toBe(true);
    if (!('payload' in built)) return;
    expect(built.payload).toEqual({
      llm_model: 'gemma-4',
      stt_model: null,
      tts_model: 'chatterbox-bn',
      tts_ref: null,
      tts_fast: false,
      tts_nfe_step: 24,
    });
    const keys = Object.keys(built.payload).join(' ');
    expect(keys).not.toMatch(/provider|elevenlabs|deepgram|quick_/);
  });

  it('refuses a step count outside 8 to 64', () => {
    const built = buildUpdate({ ...draftFrom(config), tts_nfe_step: '3' }, config);
    expect('errors' in built && built.errors.tts_nfe_step).toBeTruthy();
  });
});

describe('llmSupportsReasoning', () => {
  it('reasoning hidden for non-reasoning llm', () => {
    expect(llmSupportsReasoning(catalog, 'gemma-4')).toBe(false);
    expect(llmSupportsReasoning(catalog, 'gpt-6-luna')).toBe(true);
  });

  it('is hidden when the model is not in the catalog or not chosen', () => {
    expect(llmSupportsReasoning(catalog, 'missing')).toBe(false);
    expect(llmSupportsReasoning(catalog, '')).toBe(false);
    expect(llmSupportsReasoning(undefined, 'gpt-6-luna')).toBe(false);
  });
});
