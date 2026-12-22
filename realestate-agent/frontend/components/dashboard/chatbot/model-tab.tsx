'use client';

import { useState } from 'react';
import { Loader2Icon, RefreshCwIcon } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { useLoad } from '@/hooks/useLoad';
import { api } from '@/lib/api-client';
import { CallSection } from './call-section';
import { LlmSection } from './llm-section';
import { SttSection } from './stt-section';
import type { ConfigDraftApi } from './use-config-draft';
import { VoiceSection } from './voice-section';
import { VoiceStatusStrip } from './voice-status-strip';

/** Model choices are global (every chat and call) and come from the voice service's catalog:
 * the shipped models plus the training runs it finds. */
export function ModelTab({ form }: { form: ConfigDraftApi }) {
  const catalog = useLoad(() => api.voice.catalog(), [], {
    fallbackError: 'Could not load the model list.',
  });
  const [rescanning, setRescanning] = useState(false);
  const [catalogVersion, setCatalogVersion] = useState(0);

  async function rescan() {
    setRescanning(true);
    try {
      catalog.setData(await api.voice.rescan());
      setCatalogVersion((version) => version + 1);
    } catch (err) {
      toast.error('Could not rescan the training runs', {
        description: err instanceof Error ? err.message : undefined,
      });
    } finally {
      setRescanning(false);
    }
  }

  return (
    <div className="grid gap-4 sm:gap-6">
      <VoiceStatusStrip />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className={catalog.error ? 'text-destructive text-sm' : 'text-muted-foreground text-sm'}>
          {catalog.error ??
            'Choices apply to every chat and call. New training runs show up after a rescan.'}
        </p>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => void rescan()}
          disabled={rescanning}
        >
          {rescanning ? <Loader2Icon className="animate-spin" /> : <RefreshCwIcon />}
          Rescan runs
        </Button>
      </div>

      <LlmSection form={form} catalog={catalog.data} />
      <SttSection form={form} catalog={catalog.data} />
      <VoiceSection form={form} catalog={catalog.data} catalogVersion={catalogVersion} />
      <CallSection form={form} />
    </div>
  );
}
