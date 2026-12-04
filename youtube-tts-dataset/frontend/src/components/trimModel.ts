/** Trimming a clip in review (spec 2026-12-03-ytds-review-trim). Times are seconds on the clip timeline. */

export interface Span {
  start: number;
  end: number;
}

export interface TimedWord {
  text: string;
  start: number;
  end: number;
}

export const MIN_KEEP_S = 1.0;
export const STEP_S = 0.02;
export const BIG_STEP_S = 0.1;
export const END_PAD_S = 0.1;
export const START_PAD_S = 0.05;
export const NO_TIMES_HINT = "No word times for this clip — set the handle by ear.";

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const round = (v: number) => Math.round(v * 1000) / 1000;

/** Move one handle by `delta`, kept inside `orig` and at least MIN_KEEP_S from the other handle. */
export function nudge(span: Span, orig: Span, which: "start" | "end", delta: number): Span {
  // round to 1 ms first, then clamp: an original edge need not sit on a millisecond
  if (which === "start") return { ...span, start: clamp(round(span.start + delta), orig.start, span.end - MIN_KEEP_S) };
  return { ...span, end: clamp(round(span.end + delta), span.start + MIN_KEEP_S, orig.end) };
}

/** Place one handle at `t`, with the same limits as `nudge`. */
export function place(span: Span, orig: Span, which: "start" | "end", t: number): Span {
  return nudge(span, orig, which, t - span[which]);
}

export function textWords(text: string): string[] {
  return text.trim().split(/\s+/).filter(Boolean);
}

/** Text words line up with timed words only when the counts are equal. */
export function wordsMatch(text: string, words: TimedWord[]): boolean {
  return words.length > 0 && textWords(text).length === words.length;
}

/** Keep the words through `index` ("end") or from `index` on ("start"). */
export function cutText(text: string, index: number, which: "start" | "end"): string {
  const ws = textWords(text);
  return (which === "end" ? ws.slice(0, index + 1) : ws.slice(index)).join(" ");
}

/** Handle time for cutting at word `index`: a little after its end, or a little before its start. */
export function snapTime(words: TimedWord[], index: number, which: "start" | "end", orig: Span): number {
  const word = words[index];
  if (which === "end") {
    const next = words[index + 1];
    const t = Math.min(word.end + END_PAD_S, next ? Math.max(next.start, word.end) : Infinity);
    return clamp(round(t), orig.start, orig.end);
  }
  const prev = words[index - 1];
  const t = Math.max(word.start - START_PAD_S, prev ? Math.min(prev.end, word.start) : -Infinity);
  return clamp(round(t), orig.start, orig.end);
}
