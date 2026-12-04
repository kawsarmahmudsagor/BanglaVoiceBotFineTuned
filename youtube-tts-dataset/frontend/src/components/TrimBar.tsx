import type { PointerEvent as ReactPointerEvent } from "react";
import { place, type Span } from "./trimModel";

export type Handle = "start" | "end";

interface Props {
  /** The clip's span before any trim: the full width of the waveform. */
  orig: Span;
  /** The part kept. */
  span: Span;
  selected: Handle | null;
  onSelect: (h: Handle | null) => void;
  onChange: (span: Span) => void;
}

/** Start and end handles over the waveform; the trimmed-off parts are greyed. Arrow keys live in ReviewCard. */
export function TrimBar({ orig, span, selected, onSelect, onChange }: Props) {
  const total = orig.end - orig.start || 1;
  const pct = (t: number) => `${((t - orig.start) / total) * 100}%`;

  function drag(which: Handle, e: ReactPointerEvent<HTMLButtonElement>) {
    const box = e.currentTarget.parentElement?.getBoundingClientRect();
    if (!box || box.width <= 0) return;
    onSelect(which);
    let cur = span;
    const move = (ev: PointerEvent) => {
      const t = orig.start + ((ev.clientX - box.left) / box.width) * total;
      cur = place(cur, orig, which, t);
      onChange(cur);
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  }

  return (
    <div className="trim">
      <span className="trim__off" style={{ left: 0, width: pct(span.start) }} />
      <span className="trim__off" style={{ left: pct(span.end), right: 0 }} />
      {(["start", "end"] as const).map((h) => (
        <button key={h} type="button" className={`trim__handle${selected === h ? " trim__handle--on" : ""}`}
          style={{ left: pct(span[h]) }} aria-label={h === "start" ? "Start handle" : "End handle"}
          aria-pressed={selected === h} title="Drag, or select and use ← / → (Shift: 100 ms)"
          onClick={() => onSelect(h)} onPointerDown={(e) => drag(h, e)} />
      ))}
    </div>
  );
}
