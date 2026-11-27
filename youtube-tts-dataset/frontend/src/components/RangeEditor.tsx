import { useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { formatDuration } from "./ProgressRow";

type Range = [number, number];

/** Sorts ranges by start and merges overlapping or touching ones. */
export function mergeRanges(ranges: Range[]): Range[] {
  const sorted = ranges.map((r) => [...r] as Range).sort((a, b) => a[0] - b[0]);
  const out: Range[] = [];
  for (const [s, e] of sorted) {
    const last = out.at(-1);
    if (last && s <= last[1]) last[1] = Math.max(last[1], e);
    else out.push([s, e]);
  }
  return out;
}

/** The merged deleted range containing `t` (end excluded), or null. */
export function deletedAt(ranges: Range[], t: number): Range | null {
  return mergeRanges(ranges).find(([s, e]) => t >= s && t < e - 0.001) ?? null;
}

const round1 = (n: number) => Math.round(n * 10) / 10;
const PREVIEW_LEAD_S = 2; // Preview starts this long before a deleted range, so the join is heard

/** `ranges` are the parts to DELETE (CapCut style); everything else is processed as one recording. */
interface Props {
  duration: number;
  playhead: number;
  getTime?: () => number; // live player time; falls back to `playhead`
  ranges: Range[];
  onChange: (r: Range[]) => void;
  onSeek: (t: number) => void;
}

export function RangeEditor({ duration, playhead, getTime, ranges, onChange, onSeek }: Props) {
  const [pending, setPending] = useState<number | null>(null);
  const barRef = useRef<HTMLDivElement>(null);
  const clamp = (t: number) => Math.min(duration, Math.max(0, Number.isFinite(t) ? t : 0));
  const pct = (t: number) => (duration > 0 ? (clamp(t) / duration) * 100 : 0);

  function setEdge(i: number, edge: 0 | 1, t: number) {
    onChange(ranges.map((r, k) => (k === i ? ((edge === 0 ? [clamp(t), r[1]] : [r[0], clamp(t)]) as Range) : r)));
  }

  function markOut() {
    if (pending === null) return;
    const a = round1(pending);
    const b = round1(clamp(getTime ? getTime() : playhead));
    onChange([...ranges, a <= b ? [a, b] : [b, a]]);
    setPending(null);
  }

  function drag(i: number, edge: 0 | 1, e: ReactPointerEvent<HTMLElement>) {
    const bar = barRef.current;
    if (!bar) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    const move = (ev: PointerEvent) => {
      const box = bar.getBoundingClientRect();
      if (box.width <= 0) return;
      setEdge(i, edge, round1(((ev.clientX - box.left) / box.width) * duration));
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  }

  const deleted = mergeRanges(ranges).reduce(
    (n, [s, e]) => n + Math.max(0, Math.min(e, duration) - Math.max(s, 0)),
    0,
  );

  return (
    <div className="ranges">
      <div className="ranges__bar" ref={barRef} aria-hidden="true">
        {ranges.map(([s, e], i) => (
          <span key={i} className="ranges__span ranges__span--deleted" style={{ left: `${pct(s)}%`, width: `${Math.max(0, pct(e) - pct(s))}%` }}>
            <i className="ranges__edge ranges__edge--start" onPointerDown={(ev) => drag(i, 0, ev)} />
            <i className="ranges__edge ranges__edge--end" onPointerDown={(ev) => drag(i, 1, ev)} />
          </span>
        ))}
        <span className="ranges__head" style={{ left: `${pct(playhead)}%` }} />
      </div>
      <div className="ranges__actions">
        <button type="button" className="btn btn--small" onClick={() => setPending(round1(clamp(getTime ? getTime() : playhead)))}>
          Delete from
        </button>
        <button type="button" className="btn btn--small" disabled={pending === null} onClick={markOut}>
          Delete to
        </button>
        {pending !== null && <span className="muted">Deleting from {formatDuration(pending)}</span>}
        <span className="ranges__total">
          Deleted: {formatDuration(deleted)} · Remaining: {formatDuration(Math.max(0, duration - deleted))} of{" "}
          {formatDuration(duration)}
        </span>
      </div>
      <p className="muted">Mark the parts to remove. Everything else is split into 15–25 s clips.</p>
      <ul className="ranges__list">
        {ranges.map(([s, e], i) => (
          <li key={i} className="ranges__row">
            <span className="ranges__label">Deleted</span>
            <input
              className="input num"
              type="number"
              min={0}
              max={duration}
              step={0.1}
              aria-label={`Start of deleted range ${i + 1}`}
              value={s}
              onChange={(ev) => setEdge(i, 0, ev.target.valueAsNumber)}
            />
            <input
              className="input num"
              type="number"
              min={0}
              max={duration}
              step={0.1}
              aria-label={`End of deleted range ${i + 1}`}
              value={e}
              onChange={(ev) => setEdge(i, 1, ev.target.valueAsNumber)}
            />
            <button type="button" className="btn btn--small" onClick={() => onSeek(Math.max(0, s - PREVIEW_LEAD_S))}>
              Preview
            </button>
            <button type="button" className="btn btn--small" onClick={() => onChange(ranges.filter((_, k) => k !== i))}>
              Restore
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
