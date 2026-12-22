import { SectionCard } from '@/components/dashboard/section-card';
import { SwitchRow } from '@/components/dashboard/switch-row';
import type { ConfigDraftApi } from './use-config-draft';

/** How the agent behaves while someone is talking on a call. */
export function CallSection({ form }: { form: ConfigDraftApi }) {
  const { draft, set } = form;
  return (
    <SectionCard
      title="Call behaviour"
      description="How the agent reacts to voices on a call. Applies from the next call; no restart needed."
    >
      <div className="divide-border divide-y">
        <SwitchRow
          label="Let customers interrupt (barge-in)"
          description="The agent stops talking when the customer starts. Off: it always finishes its sentence first."
          checked={draft.barge_in_enabled}
          onCheckedChange={(checked) => set('barge_in_enabled', checked)}
        />
        <SwitchRow
          label="Answer only the customer (speaker diarization)"
          description="The first person to speak is the customer; other voices nearby are ignored and can’t interrupt. If someone else speaks three times in a row, the agent answers them instead."
          checked={draft.diarization_enabled}
          onCheckedChange={(checked) => set('diarization_enabled', checked)}
        />
      </div>
    </SectionCard>
  );
}
