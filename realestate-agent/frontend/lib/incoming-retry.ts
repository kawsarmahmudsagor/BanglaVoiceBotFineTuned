/** What one try at starting the call came to: a voice slot was free, or the line was busy. */
export type SlotAttempt = 'connected' | 'busy';

export interface RetryOptions {
  /** Wait between two tries. */
  everyMs: number;
  /** How long a busy line is retried before the call counts as missed. */
  maxMs: number;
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
 * one every `everyMs` until `maxMs` of waiting is up ("missed"). A start that throws (the service
 * is down, the ticket was refused) is not a busy line and is not retried.
 */
export async function retryUntilSlot(
  start: () => Promise<SlotAttempt>,
  { everyMs, maxMs, signal }: RetryOptions
): Promise<'connected' | 'missed'> {
  let waited = 0;
  for (;;) {
    if ((await start()) === 'connected') return 'connected';
    if (waited >= maxMs) return 'missed';
    await wait(everyMs, signal);
    waited += everyMs;
  }
}
