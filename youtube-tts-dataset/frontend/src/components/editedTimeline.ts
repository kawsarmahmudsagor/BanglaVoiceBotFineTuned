import { mergeRanges } from "./RangeEditor";

type Range = [number, number];
const MIN_RANGE_S = 0.05;

/** The parts of the media that remain after the deleted ranges are removed (sorted, clamped, merged). */
export function keptParts(duration: number, deleted: Range[]): Range[] {
  const out: Range[] = [];
  let cur = 0;
  for (const [s, e] of mergeRanges(deleted)) {
    const a = Math.max(0, s);
    const b = Math.min(duration, e);
    if (b <= a) continue;
    if (a > cur) out.push([cur, a]);
    cur = Math.max(cur, b);
  }
  if (cur < duration) out.push([cur, duration]);
  return out;
}

/** Virtual (edited-video) time to original time. At a join this gives the start of the next kept part. */
export function virtualToOrig(kept: Range[], v: number): number {
  if (kept.length === 0) return 0;
  let acc = 0;
  for (const [s, e] of kept) {
    if (v < acc + (e - s)) return s + Math.max(0, v - acc);
    acc += e - s;
  }
  return kept[kept.length - 1][1];
}

/** Original time to virtual time. A time inside a deleted range maps to the join it falls on. */
export function origToVirtual(kept: Range[], t: number): number {
  let acc = 0;
  for (const [s, e] of kept) {
    if (t < s) return acc;
    if (t <= e) return acc + (t - s);
    acc += e - s;
  }
  return acc;
}

export function editSummary(duration: number, deleted: Range[]) {
  const kept = keptParts(duration, deleted);
  const remaining = kept.reduce((n, [s, e]) => n + (e - s), 0);
  return { deleted: Math.max(0, duration - remaining), remaining, joins: Math.max(0, kept.length - 1) };
}

/** Timeline segments between split points. */
export function segmentsOf(duration: number, splits: number[]): Range[] {
  const pts = [...new Set(splits.filter((p) => p > 0 && p < duration))].sort((a, b) => a - b);
  const bounds = [0, ...pts, duration];
  return bounds.slice(0, -1).map((a, i) => [a, bounds[i + 1]] as Range);
}

/** Removes the span `cut` from the deleted ranges (used to restore a segment). */
export function subtractRange(ranges: Range[], cut: Range): Range[] {
  const out: Range[] = [];
  for (const [s, e] of mergeRanges(ranges)) {
    if (e <= cut[0] || s >= cut[1]) {
      out.push([s, e]);
      continue;
    }
    if (s < cut[0]) out.push([s, cut[0]]);
    if (e > cut[1]) out.push([cut[1], e]);
  }
  return out.filter(([s, e]) => e - s >= MIN_RANGE_S); // no invisible slivers
}
