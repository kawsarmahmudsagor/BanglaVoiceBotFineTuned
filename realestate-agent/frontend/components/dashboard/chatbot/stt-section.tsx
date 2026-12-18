'use client';

import { FormField } from '@/components/dashboard/form-field';
import { SectionCard } from '@/components/dashboard/section-card';
import type { VoiceCatalogEntry } from '@/lib/api-client';
import { ModelSelect } from './model-select';
import type { ConfigDraftApi } from './use-config-draft';

/** The speech recognition model: what turns the caller's voice into text. */
export function SttSection({
  form,
  catalog,
}: {
  form: ConfigDraftApi;
  catalog: VoiceCatalogEntry[] | undefined;
}) {
  const { draft, errors, set } = form;
  return (
    <SectionCard
      title="Speech recognition"
      description="Turns what the caller says into text. Models come from the voice service."
    >
      <FormField
        id="stt_model"
        label="Model"
        error={errors.stt_model}
        hint="Applies to the next call; a call in progress keeps its model."
      >
        {(control) => (
          <ModelSelect
            id={control.id}
            kind="stt"
            catalog={catalog}
            value={draft.stt_model}
            onChange={(slug) => set('stt_model', slug)}
            invalid={control['aria-invalid']}
            describedBy={control['aria-describedby']}
          />
        )}
      </FormField>
    </SectionCard>
  );
}
