import { describe, expect, it, vi } from 'vitest';
import type { ApartmentCardData, ShortlistResult } from '@/lib/voice-events';
import { dismissMerged, mergeCardResults } from './card-results';

const card = { id: 'p1' } as ApartmentCardData;
const result = (id: number, revealedAt: number): ShortlistResult => ({
  id,
  cards: [card],
  revealedAt,
});

describe('mergeCardResults', () => {
  it('interleaves searches and single-listing focuses by when they were revealed', () => {
    const merged = mergeCardResults([result(1, 100), result(2, 300)], [result(1, 200)]);
    expect(merged.map((r) => r.revealedAt)).toEqual([100, 200, 300]);
  });

  it('gives every result its own id, even when both hooks count from 1', () => {
    const merged = mergeCardResults([result(1, 100)], [result(1, 100)]);
    expect(new Set(merged.map((r) => r.id)).size).toBe(2);
  });

  it('keeps ids stable as results are added or dismissed', () => {
    const first = mergeCardResults([result(1, 100)], [result(1, 200)]);
    const later = mergeCardResults([result(1, 100), result(2, 300)], []);
    expect(later.find((r) => r.revealedAt === 100)?.id).toBe(
      first.find((r) => r.revealedAt === 100)?.id
    );
  });
});

describe('dismissMerged', () => {
  it('routes the dismissal to the hook the result came from', () => {
    const shortlist = vi.fn();
    const focus = vi.fn();
    const [a, b] = mergeCardResults([result(7, 100)], [result(7, 200)]);
    dismissMerged(a.id, shortlist, focus);
    expect(shortlist).toHaveBeenCalledWith(7);
    expect(focus).not.toHaveBeenCalled();
    dismissMerged(b.id, shortlist, focus);
    expect(focus).toHaveBeenCalledWith(7);
  });
});
