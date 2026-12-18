'use client';

import { FormField } from '@/components/dashboard/form-field';
import { SecretKeyField } from '@/components/dashboard/secret-key-field';
import { SectionCard } from '@/components/dashboard/section-card';
import { Input } from '@/components/ui/input';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import type { ReasoningEffort, VoiceCatalogEntry } from '@/lib/api-client';
import { llmSupportsReasoning } from './config-draft';
import { ModelSelect, SERVICE_DEFAULT } from './model-select';
import type { ConfigDraftApi } from './use-config-draft';

const REASONING_EFFORTS: ReasoningEffort[] = ['none', 'minimal', 'low', 'medium', 'high'];

export function LlmSection({
  form,
  catalog,
}: {
  form: ConfigDraftApi;
  catalog: VoiceCatalogEntry[] | undefined;
}) {
  const { draft, saved, errors, set } = form;
  const reasoning = llmSupportsReasoning(catalog, draft.llm_model);

  return (
    <SectionCard
      title="Language model"
      description="The model that writes the agent's replies in chats and on calls."
    >
      <div className="grid gap-4 sm:grid-cols-2">
        <FormField id="llm_model" label="Model" error={errors.llm_model}>
          {(control) => (
            <ModelSelect
              id={control.id}
              kind="llm"
              catalog={catalog}
              value={draft.llm_model}
              onChange={(slug) => set('llm_model', slug)}
              invalid={control['aria-invalid']}
              describedBy={control['aria-describedby']}
            />
          )}
        </FormField>

        {reasoning && (
          <FormField
            id="reasoning_effort"
            label="Reasoning effort"
            error={errors.reasoning_effort}
            hint="How long the model thinks before replying. Lower answers faster; voice calls rarely need more than minimal."
          >
            {(control) => (
              <Select
                value={draft.reasoning_effort || SERVICE_DEFAULT}
                onValueChange={(value) =>
                  set(
                    'reasoning_effort',
                    value === SERVICE_DEFAULT ? '' : (value as ReasoningEffort)
                  )
                }
              >
                <SelectTrigger {...control} className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value={SERVICE_DEFAULT}>
                    Server default ({saved.reasoning_effort_default})
                  </SelectItem>
                  {REASONING_EFFORTS.map((effort) => (
                    <SelectItem key={effort} value={effort}>
                      {effort}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </FormField>
        )}

        <FormField
          id="temperature"
          label="Temperature"
          error={errors.temperature}
          hint="0 to 2. Lower is more predictable; empty uses the model's default."
        >
          {(control) => (
            <Input
              {...control}
              type="number"
              inputMode="decimal"
              min={0}
              max={2}
              step={0.1}
              value={draft.temperature}
              onChange={(e) => set('temperature', e.target.value)}
              placeholder="Model default"
            />
          )}
        </FormField>

        <FormField
          id="max_output_tokens"
          label="Longest reply (tokens)"
          error={errors.max_output_tokens}
          hint="Caps each reply. Voice replies should stay short; empty means no cap."
        >
          {(control) => (
            <Input
              {...control}
              type="number"
              inputMode="numeric"
              min={1}
              max={32768}
              step={1}
              value={draft.max_output_tokens}
              onChange={(e) => set('max_output_tokens', e.target.value)}
              placeholder="No cap"
            />
          )}
        </FormField>

        <div className="sm:col-span-2">
          <SecretKeyField
            id="api_key"
            label="OpenRouter API key"
            stored={saved.has_api_key}
            value={draft.api_key}
            onChange={(value) => set('api_key', value)}
            emptyPlaceholder="Not set: uses OPENROUTER_API_KEY from the server"
            disabled={!saved.encryption_available && !saved.has_api_key}
            hint={
              errors.api_key ? (
                <span className="text-destructive">{errors.api_key}</span>
              ) : !saved.encryption_available ? (
                <span className="text-warning">
                  The server has no SETTINGS_ENCRYPTION_KEY, so a key can’t be saved here. The key
                  from the server environment is used.
                </span>
              ) : (
                'Stored encrypted and never shown again. Also used for knowledge base embeddings.'
              )
            }
          />
        </div>
      </div>
    </SectionCard>
  );
}
