import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { RevealGate } from './reveal-gate';

describe('RevealGate', () => {
  let shown: string[][];
  let gate: RevealGate<string>;

  beforeEach(() => {
    vi.useFakeTimers();
    shown = [];
    gate = new RevealGate<string>((items) => shown.push(items), 60_000, 'listening');
  });
  afterEach(() => vi.useRealTimers());

  it('shows cards when the agent starts speaking the reply', () => {
    gate.onState('thinking');
    gate.hold('cards');
    expect(shown).toEqual([]);
    gate.onState('speaking');
    expect(shown).toEqual([['cards']]);
  });

  it('shows cards that arrive during the "one moment" clip with the first sentence', () => {
    gate.onState('thinking');
    gate.onState('speaking'); // the clip, while the search still runs
    gate.hold('cards');
    expect(shown).toEqual([]);
    gate.onSentence();
    expect(shown).toEqual([['cards']]);
    gate.onSentence();
    gate.onState('listening');
    expect(shown).toHaveLength(1);
  });

  it('shows cards of a reply that ended without a sentence', () => {
    gate.onState('speaking');
    gate.hold('cards');
    gate.onState('listening');
    expect(shown).toEqual([['cards']]);
  });

  it('falls back to the timer, and a new call starts clean', () => {
    gate.hold('a');
    gate.hold('b');
    vi.advanceTimersByTime(60_000);
    expect(shown).toEqual([['a', 'b']]);
    gate.hold('old call');
    gate.clear();
    vi.advanceTimersByTime(60_000);
    expect(shown).toHaveLength(1);
  });
});
