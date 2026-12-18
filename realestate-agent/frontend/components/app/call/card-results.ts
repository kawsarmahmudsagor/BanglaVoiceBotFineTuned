import type { ShortlistResult } from '@/lib/voice-events';

// The two hooks count their results from 1 each; the merged list tells them apart by parity, which
// also keeps an id the same when results are added or dismissed around it.
const SHORTLIST = 0;
const FOCUS = 1;

const mergedId = (id: number, source: 0 | 1) => id * 2 + source;

/** Search results and single-listing focuses as one list in the order they were revealed. */
export function mergeCardResults(
  shortlist: ShortlistResult[],
  focus: ShortlistResult[]
): ShortlistResult[] {
  return [
    ...shortlist.map((r) => ({ ...r, id: mergedId(r.id, SHORTLIST) })),
    ...focus.map((r) => ({ ...r, id: mergedId(r.id, FOCUS) })),
  ].sort((a, b) => a.revealedAt - b.revealedAt || a.id - b.id);
}

/** Dismisses a merged result in the hook it came from. */
export function dismissMerged(
  id: number,
  dismissShortlist: (id: number) => void,
  dismissFocus: (id: number) => void
): void {
  if (id % 2 === SHORTLIST) dismissShortlist(id / 2);
  else dismissFocus((id - 1) / 2);
}
