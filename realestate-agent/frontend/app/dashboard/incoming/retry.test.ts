import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { type SlotAttempt, retryUntilSlot, wasMissed } from '@/lib/incoming-retry';

const OPTIONS = { everyMs: 5000, maxMs: 60_000 };

describe('retryUntilSlot', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it('connects once a slot frees up', async () => {
    const results: SlotAttempt[] = ['busy', 'busy', 'busy', 'connected'];
    const start = vi.fn(async () => results.shift() ?? 'connected');
    const outcome = retryUntilSlot(start, OPTIONS);
    await vi.advanceTimersByTimeAsync(3 * 5000);
    expect(await outcome).toBe('connected');
    expect(start).toHaveBeenCalledTimes(4);
  });

  it('connects at once when a slot is free', async () => {
    const start = vi.fn(async (): Promise<SlotAttempt> => 'connected');
    expect(await retryUntilSlot(start, OPTIONS)).toBe('connected');
    expect(start).toHaveBeenCalledTimes(1);
  });

  it('gives up as missed after 60 s of busy: the first try plus one every 5 s', async () => {
    const start = vi.fn(async (): Promise<SlotAttempt> => 'busy');
    const outcome = retryUntilSlot(start, OPTIONS);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(await outcome).toBe('missed');
    expect(start).toHaveBeenCalledTimes(13);
  });

  it('counts the time a slow try takes: 60 s of wall clock, not 60 s of waiting', async () => {
    // Every try takes 4 s, so the 5 s waits shrink to fit and the window still ends at 60 s.
    const began = Date.now();
    const start = vi.fn(async (): Promise<SlotAttempt> => {
      await new Promise((resolve) => setTimeout(resolve, 4000));
      return 'busy';
    });
    const outcome = retryUntilSlot(start, OPTIONS).then((result) => ({
      result,
      elapsed: Date.now() - began,
    }));
    await vi.advanceTimersByTimeAsync(70_000);
    const { result, elapsed } = await outcome;
    expect(result).toBe('missed');
    expect(elapsed).toBeLessThanOrEqual(64_000);
    expect(start.mock.calls.length).toBeLessThan(13);
  });

  it('stops without a verdict when aborted', async () => {
    const abort = new AbortController();
    const start = vi.fn(async (): Promise<SlotAttempt> => 'busy');
    const outcome = retryUntilSlot(start, { ...OPTIONS, signal: abort.signal });
    const settled = expect(outcome).rejects.toThrow('aborted');
    await vi.advanceTimersByTimeAsync(5000);
    abort.abort();
    await settled;
    await vi.advanceTimersByTimeAsync(60_000);
    expect(start).toHaveBeenCalledTimes(2);
  });

  it('passes a failed start on', async () => {
    const start = vi.fn(async (): Promise<SlotAttempt> => {
      throw new Error('voice service down');
    });
    await expect(retryUntilSlot(start, OPTIONS)).rejects.toThrow('voice service down');
  });
});

describe('wasMissed', () => {
  it('reads a row the sweep already marked missed as a missed call', () => {
    expect(wasMissed('missed')).toBe(true);
    for (const status of ['dispatched', 'in_progress', 'completed', 'cancelled', null, undefined]) {
      expect(wasMissed(status)).toBe(false);
    }
  });
});
