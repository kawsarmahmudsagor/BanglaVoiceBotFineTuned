'use client';

import { useLoad } from '@/hooks/useLoad';
import { api } from '@/lib/api-client';

const POLL_MS = 5000;
/** The service runs at most this many calls at once; a lower limit is worth a hint. */
const MAX_SLOTS = 3;

/** What the voice service is doing: its call slots, a settings change still being applied, and
 * how many calls the chosen models leave room for. Polls every 5 s. */
export function VoiceStatusStrip() {
  const status = useLoad(() => api.voice.status(), [], {
    pollMs: POLL_MS,
    fallbackError: 'Could not read the voice service status.',
  });
  const data = status.data;

  return (
    <div
      className="bg-card grid gap-1 rounded-lg border px-4 py-3 text-sm"
      role="status"
      aria-live="polite"
    >
      {status.loading ? (
        <p className="text-muted-foreground">Checking the voice service…</p>
      ) : status.error || !data ? (
        <p className="text-destructive">{status.error}</p>
      ) : (
        <>
          <p className="flex flex-wrap gap-x-4 gap-y-1">
            <span className="font-medium">Voice service</span>
            <span className="text-muted-foreground">
              {data.slots.filter((slot) => slot.state === 'idle').length} of {data.slots.length}{' '}
              slots free
            </span>
            {data.pending_version !== null && (
              <span className="text-muted-foreground">Applying the saved settings…</span>
            )}
            {data.draining && (
              <span className="text-warning">
                Switching the language model: waiting for calls to end, new calls are refused.
              </span>
            )}
          </p>
          {data.slot_limit < MAX_SLOTS && (
            <p className="text-muted-foreground">এই মডেলে একসাথে {data.slot_limit}টি কল</p>
          )}
          {data.last_error && <p className="text-destructive">{data.last_error}</p>}
        </>
      )}
    </div>
  );
}
