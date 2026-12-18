'use client';

import { useEffect, useRef, useState } from 'react';
import { Loader2Icon, PlayIcon, SquareIcon } from 'lucide-react';
import { FormField } from '@/components/dashboard/form-field';
import { SectionCard } from '@/components/dashboard/section-card';
import { SwitchRow } from '@/components/dashboard/switch-row';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { useLoad } from '@/hooks/useLoad';
import {
  type VoiceCatalogEntry,
  type VoicePreviewDraft,
  type VoiceRef,
  api,
} from '@/lib/api-client';
import { NFE_STEP_MAX, NFE_STEP_MIN, changeTtsModel } from './config-draft';
import { ModelSelect, SERVICE_DEFAULT } from './model-select';
import type { ConfigDraftApi } from './use-config-draft';

/** The speech model, its reference voice and the F5 knobs, with a preview of the unsaved choice. */
export function VoiceSection({
  form,
  catalog,
  catalogVersion,
}: {
  form: ConfigDraftApi;
  catalog: VoiceCatalogEntry[] | undefined;
  /** Bumped by a rescan, so the reference voices are listed again. */
  catalogVersion: number;
}) {
  const { draft, saved, errors, set, update } = form;
  const model = draft.tts_model;

  // A model that is not chosen has no reference list: "service default" names no model here.
  const refs = useLoad(
    async () => (model ? await api.voice.refs(model) : []),
    [model, catalogVersion],
    {
      fallbackError: 'Could not list the reference voices.',
    }
  );
  const refList = refs.data ?? [];
  const selected = refList.find((ref) => ref.id === draft.tts_ref);

  return (
    <SectionCard
      title="Voice"
      description="The speech model and the voice the agent speaks with on calls. Applies from the next call; no restart needed."
    >
      <div className="grid gap-4 sm:grid-cols-2">
        <FormField
          id="tts_model"
          label="Model"
          error={errors.tts_model}
          hint="Changing the model clears the reference voice."
        >
          {(control) => (
            <ModelSelect
              id={control.id}
              kind="tts"
              catalog={catalog}
              value={model}
              onChange={(slug) => update((prev) => changeTtsModel(prev, saved, slug))}
              invalid={control['aria-invalid']}
              describedBy={control['aria-describedby']}
            />
          )}
        </FormField>

        <FormField
          id="tts_ref"
          label="Reference voice"
          error={errors.tts_ref ?? (refs.error && model ? refs.error : undefined)}
          hint={
            selected?.warning ? (
              <span className="text-warning">⚠ {selected.warning}</span>
            ) : model ? (
              'The voice the model copies. Clips over 12 s are marked ⚠.'
            ) : (
              'Choose a model first to list its voices.'
            )
          }
        >
          {(control) => (
            <Select
              value={draft.tts_ref || SERVICE_DEFAULT}
              onValueChange={(value) => set('tts_ref', value === SERVICE_DEFAULT ? '' : value)}
              disabled={!model}
            >
              <SelectTrigger {...control} className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={SERVICE_DEFAULT}>Service default</SelectItem>
                {draft.tts_ref && !selected && (
                  <SelectItem value={draft.tts_ref}>{draft.tts_ref}</SelectItem>
                )}
                {refList.map((ref) => (
                  <SelectItem key={ref.id} value={ref.id}>
                    {refLabel(ref)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </FormField>

        <FormField
          id="tts_nfe_step"
          label="Quality steps"
          error={errors.tts_nfe_step}
          hint={`${NFE_STEP_MIN} to ${NFE_STEP_MAX}. Fewer is faster; empty uses the service default.`}
        >
          {(control) => (
            <Input
              {...control}
              type="number"
              inputMode="numeric"
              min={NFE_STEP_MIN}
              max={NFE_STEP_MAX}
              step={1}
              value={draft.tts_nfe_step}
              onChange={(e) => set('tts_nfe_step', e.target.value)}
              placeholder="Service default"
            />
          )}
        </FormField>

        <FormField
          id="tts_sh_voices"
          label="স spoken as শ"
          error={errors.tts_sh_voices}
          hint="Comma-separated voice names whose স is respelled for the model. Empty uses the service default."
        >
          {(control) => (
            <Input
              {...control}
              value={draft.tts_sh_voices}
              onChange={(e) => set('tts_sh_voices', e.target.value)}
              placeholder="Service default"
              autoComplete="off"
              spellCheck={false}
            />
          )}
        </FormField>

        <div className="sm:col-span-2">
          <SwitchRow
            label="Fast synthesis"
            description={
              draft.tts_fast === null
                ? 'Faster first audio with the same quality. Following the service default.'
                : 'Faster first audio with the same quality.'
            }
            checked={draft.tts_fast ?? true}
            onCheckedChange={(checked) => set('tts_fast', checked)}
          />
        </div>

        <VoicePreview
          className="sm:col-span-2"
          draft={
            model
              ? {
                  tts_model: model,
                  tts_ref: draft.tts_ref || null,
                  tts_fast: draft.tts_fast,
                  tts_nfe_step: previewSteps(draft.tts_nfe_step),
                  tts_sh_voices: draft.tts_sh_voices.trim() || null,
                }
              : null
          }
        />
      </div>
    </SectionCard>
  );
}

function refLabel(ref: VoiceRef): string {
  const seconds = ref.seconds === null ? '' : ` (${ref.seconds.toFixed(1)} s)`;
  return `${ref.warning ? '⚠ ' : ''}${ref.label}${seconds}`;
}

/** The steps to preview: a valid number, else the default (the form shows the error on Save). */
function previewSteps(text: string): number | null {
  const value = Number.parseInt(text, 10);
  return /^\s*\d+\s*$/.test(text) && value >= NFE_STEP_MIN && value <= NFE_STEP_MAX ? value : null;
}

/** Plays the service's sample line in the current, possibly unsaved, TTS choice. A clip is kept
 * per draft and replayed from memory. Needs a concrete model and an idle call slot. */
function VoicePreview({
  draft,
  className,
}: {
  draft: VoicePreviewDraft | null;
  className?: string;
}) {
  const [loading, setLoading] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const clipsRef = useRef(new Map<string, string>());
  const key = draft ? JSON.stringify(draft) : '';

  useEffect(() => {
    const clips = clipsRef.current;
    return () => {
      audioRef.current?.pause();
      for (const url of clips.values()) URL.revokeObjectURL(url);
      clips.clear();
    };
  }, []);

  // A changed choice makes the old message stale.
  useEffect(() => setError(null), [key]);

  function stop() {
    audioRef.current?.pause();
    audioRef.current = null;
    setPlaying(false);
  }

  async function play() {
    if (!draft) return;
    if (playing) {
      stop();
      return;
    }
    setError(null);
    let url = clipsRef.current.get(key);
    if (!url) {
      setLoading(true);
      try {
        url = URL.createObjectURL(await api.voice.preview({ draft }));
        clipsRef.current.set(key, url);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'The preview failed.');
        return;
      } finally {
        setLoading(false);
      }
    }
    const audio = new Audio(url);
    audioRef.current = audio;
    audio.onended = () => setPlaying(false);
    try {
      await audio.play();
      setPlaying(true);
    } catch {
      setError('Your browser blocked playback. Click the button again.');
    }
  }

  const Icon = loading ? Loader2Icon : playing ? SquareIcon : PlayIcon;
  return (
    <div className={className}>
      <div className="grid gap-2 rounded-lg border border-dashed p-3 sm:p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="grid gap-0.5">
            <p className="text-sm font-medium">Preview</p>
            <p className="text-muted-foreground text-xs">
              {draft
                ? 'A short sample line with the choices above, saved or not. It needs a free call slot.'
                : 'Choose a model above to preview it.'}
            </p>
          </div>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={!draft || loading}
            onClick={() => void play()}
            aria-pressed={playing}
          >
            <Icon className={loading ? 'animate-spin' : undefined} />
            {playing ? 'Stop' : 'Play'}
          </Button>
        </div>
        {error && (
          <p role="alert" className="text-destructive text-xs">
            {error}
          </p>
        )}
      </div>
    </div>
  );
}
