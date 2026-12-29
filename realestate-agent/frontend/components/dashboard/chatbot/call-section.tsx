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
import type { QuickLineModel, SpeakerFilter } from '@/lib/api-client';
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

/** The first one is the service default (saved as ''). */
const QUICK_LINE_MODELS: { value: QuickLineModel; label: string }[] = [
  { value: 'google/gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash Lite (fastest, recommended)' },
  { value: 'google/gemini-2.5-flash-lite', label: 'Gemini 2.5 Flash Lite (cheapest)' },
  { value: 'anthropic/claude-haiku-5.5', label: 'Claude Haiku 5.5 (slower)' },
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
        <SwitchRow
          label="Quick replies"
          description="A short line such as “জি, একটু দেখছি” while the agent searches or books. Off: it stays silent until the answer is ready."
          checked={draft.quick_replies_enabled}
          onCheckedChange={(checked) => set('quick_replies_enabled', checked)}
        />
        <SwitchRow
          label="Jev pipeline (faster lookups, written quick replies)"
          description="On: a small model (Jev) starts clear searches early, and a lightweight model writes quick replies that fit what the customer said. Uses OpenRouter for each message. Off: the main model alone; quick replies are fixed phrases."
          checked={draft.jev_enabled}
          onCheckedChange={(checked) => set('jev_enabled', checked)}
        />
        {draft.jev_enabled && (
          <div className="grid gap-2 py-3">
            <FormField
              id="quick_line_model"
              label="Quick reply model"
              hint="Writes the quick replies and prepares search details."
            >
              {(control) => (
                <Select
                  value={draft.quick_line_model || QUICK_LINE_MODELS[0].value}
                  onValueChange={(value) => set('quick_line_model', value as QuickLineModel)}
                >
                  <SelectTrigger {...control} className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {QUICK_LINE_MODELS.map((m) => (
                      <SelectItem key={m.value} value={m.value}>
                        {m.label}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
            </FormField>
          </div>
        )}
      </div>
    </SectionCard>
  );
}
