import { useEffect, useRef, useState } from "react";
import { deletedAt, mergeRanges } from "./RangeEditor";
import { formatDuration } from "./ProgressRow";
import { segmentsOf, subtractRange } from "./editedTimeline";

type Range = [number, number];
const EPS = 0.05;

interface Props {
  duration: number;
  playhead: number;
  getTime?: () => number; // live player time; falls back to `playhead`
  ranges: Range[]; // parts to DELETE (shared with the range editor)
  onRanges: (r: Range[]) => void;
  splits: number[];
  onSplits: (s: number[]) => void;
}

const isTyping = (t: EventTarget | null) => {
  const el = t as HTMLElement | null;
  return !!el && (["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName) || el.isContentEditable);
};

/** CapCut-style timeline: split at the playhead, then select a segment to delete or restore it. */
export function SegmentTimeline({ duration, playhead, getTime, ranges, onRanges, splits, onSplits }: Props) {
  const [sel, setSel] = useState<number | null>(null); // start time of the selected segment
  const segments = segmentsOf(duration, splits);
  const merged = mergeRanges(ranges);
  const pct = (t: number) => (duration > 0 ? (Math.min(duration, Math.max(0, t)) / duration) * 100 : 0);
  const covered = ([a, b]: Range) => merged.some(([s, e]) => s <= a + EPS && e >= b - EPS);
  const selected = segments.find(([a]) => a === sel) ?? null;
  const selectedDeleted = selected ? covered(selected) : false;

  function split() {
    const t = Math.round((getTime ? getTime() : playhead) * 100) / 100;
    if (t <= EPS || t >= duration - EPS) return;
    if (splits.some((s) => Math.abs(s - t) < EPS)) return;
    if (deletedAt(ranges, t)) return;
    onSplits([...splits, t].sort((a, b) => a - b));
  }

  function toggleSelected() {
    if (!selected) return;
    onRanges(selectedDeleted ? subtractRange(ranges, selected) : mergeRanges([...ranges, selected]));
  }

  const latest = useRef({ split, toggleSelected });
  latest.current = { split, toggleSelected };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || isTyping(e.target)) return;
      if (e.key === "s" || e.key === "S") {
        e.preventDefault();
        latest.current.split();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <div className="segs">
      <div className="ranges__actions">
        <button type="button" className="btn btn--small" onClick={split} title="Split at the playhead (S)">
          ✂ Split
        </button>
        <button type="button" className="btn btn--small" disabled={!selected} onClick={toggleSelected}>
          {selectedDeleted ? "Restore segment" : "Delete segment"}
        </button>
        <span className="muted">
          {selected ? `Segment ${formatDuration(selected[0])}–${formatDuration(selected[1])}` : "Click a segment to select it"}
        </span>
      </div>
      <div
        className="segs__bar"
        data-testid="segments"
        tabIndex={0}
        role="group"
        aria-label="Timeline segments"
        onKeyDown={(e) => {
          if (e.key === "Delete" || e.key === "Backspace") {
            e.preventDefault();
            latest.current.toggleSelected();
          }
        }}
      >
        {segments.map(([a, b]) => {
          const del = covered([a, b]);
          const cls = ["segs__seg", del ? "segs__seg--deleted" : "", a === sel ? "segs__seg--selected" : ""].join(" ").trim();
          return (
            <button
              key={a}
              type="button"
              className={cls}
              aria-pressed={a === sel}
              aria-label={`Segment ${formatDuration(a)} to ${formatDuration(b)}${del ? " (deleted)" : ""}`}
              style={{ left: `${pct(a)}%`, width: `${pct(b) - pct(a)}%` }}
              onClick={() => setSel(a)}
            />
          );
        })}
        {merged.map(([s, e], i) => (
          <span key={i} className="segs__del" style={{ left: `${pct(s)}%`, width: `${Math.max(0, pct(e) - pct(s))}%` }} />
        ))}
        <span className="ranges__head" style={{ left: `${pct(playhead)}%` }} />
      </div>
    </div>
  );
}
