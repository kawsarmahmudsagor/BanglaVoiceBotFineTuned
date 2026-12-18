/** What one try at starting the call came to: a voice slot was free, or the line was busy. */
export type SlotAttempt = 'connected' | 'busy';

export interface RetryOptions {
  /** Wait between two tries. */
  everyMs: number;
  /** How long a busy line is retried before the call counts as missed. */
  maxMs: number;
  /** The clock the window is measured on; Date.now by default. */
  now?: () => number;
  /** Aborting stops the retrying; the result then rejects with an Error('aborted'). */
  signal?: AbortSignal;
}

function wait(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new Error('aborted'));
    const done = () => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    };
    const onAbort = () => {
      clearTimeout(timer);
      reject(new Error('aborted'));
    };
    const timer = setTimeout(done, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Starts a call on the voice service, trying again while every slot is busy: the first try, then
 * one every `everyMs` until `maxMs` of wall-clock time since the first try is up ("missed"); a slow
 * try shortens the wait after it, so the window never stretches. A start that throws (the service
 * is down, the ticket was refused) is not a busy line and is not retried.
 */
export async function retryUntilSlot(
  start: () => Promise<SlotAttempt>,
  { everyMs, maxMs, signal, now = Date.now }: RetryOptions
): Promise<'connected' | 'missed'> {
  const began = now();
  for (;;) {
    if ((await start()) === 'connected') return 'connected';
    const left = maxMs - (now() - began);
    if (left <= 0) return 'missed';
    await wait(Math.min(everyMs, left), signal);
  }
}

/**
 * Whether a call whose start failed was missed meanwhile: while the page rings and retries a busy
 * line, the scheduler's sweep (or another tab) can mark the row missed first, and the ticket request
 * is then refused (409). That is a missed call, not a voice service that is down.
 */
export function wasMissed(status: string | null | undefined): boolean {
  return status === 'missed';
}
