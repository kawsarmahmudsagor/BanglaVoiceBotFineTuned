import { FormField } from '@/components/dashboard/form-field';
import { SectionCard } from '@/components/dashboard/section-card';
import { SwitchRow } from '@/components/dashboard/switch-row';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import type { SpeakerFilter } from '@/lib/api-client';
import type { ConfigDraftApi } from './use-config-draft';

const SPEAKER_FILTERS: { value: SpeakerFilter; label: string; hint: string }[] = [
  { value: 'off', label: 'Off', hint: 'The agent answers every voice it hears.' },
  {
    value: 'diarization',
    label: 'Speaker diarization',
    hint: 'Goes by the sound of the voice: the first person to speak is the customer. Best when someone else is about as close to the mic. Uses about 1 GB of GPU memory.',
  },
  {
    value: 'isolation',
    label: 'Speaker isolation (nearest voice)',
    hint: 'Goes by loudness: the customer is the voice closest to the mic, and much quieter voices or a TV are left out. Best in a noisy room; it can’t tell apart two people who are equally loud.',
  },
];

/** How the agent behaves while someone is talking on a call. */
export function CallSection({ form }: { form: ConfigDraftApi }) {
  const { draft, set } = form;
  const filter = SPEAKER_FILTERS.find((f) => f.value === draft.speaker_filter);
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
        <div className="grid gap-2 py-3">
          <FormField id="speaker_filter" label="Ignore other voices" hint={filter?.hint}>
            {(control) => (
              <Select
                value={draft.speaker_filter}
                onValueChange={(value) => set('speaker_filter', value as SpeakerFilter)}
              >
                <SelectTrigger {...control} className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {SPEAKER_FILTERS.map((f) => (
                    <SelectItem key={f.value} value={f.value}>
                      {f.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </FormField>
          {draft.speaker_filter !== 'off' && (
            <p className="text-muted-foreground text-sm">
              Other voices get no reply and can’t interrupt. If someone else speaks three times in a
              row, the agent answers them instead.
            </p>
          )}
        </div>
      </div>
    </SectionCard>
  );
}
