import { useEffect, useRef } from "react";
import { ApiError } from "./api";
import type { ExportSummary } from "./types";

/** Export helpers shared by the dashboard Dataset page and the Studio export step. */

export function formatHours(h: number): string {
  if (!Number.isFinite(h) || h <= 0) return "0 min";
  return h < 1 ? `${(h * 60).toFixed(1)} min` : `${h.toFixed(2)} h`;
}

export function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

export function summaryText(s: ExportSummary): string[] {
  const lines = [`Exported ${plural(s.clips, "clip")}${s.hours > 0 ? ` (${formatHours(s.hours)})` : ""} to:`];
  const left = [
    s.process_error && `${s.process_error} could not be processed`,
    s.empty_text_excluded && `${s.empty_text_excluded} had no text`,
    s.validation_dropped && `${s.validation_dropped} failed the audio checks`,
  ].filter(Boolean);
  if (left.length) lines.push(`Left out: ${left.join(", ")}.`);
  if (s.unreviewed_translated_skipped)
    lines.push(`${plural(s.unreviewed_translated_skipped, "unreviewed clip")} left out.`);
  return lines;
}

export function unreviewedOf(e: unknown): number | null {
  if (!(e instanceof ApiError) || e.status !== 409) return null;
  const n = (e.body as { unreviewed?: unknown } | null)?.unreviewed;
  return typeof n === "number" ? n : null;
}

interface DialogProps {
  count: number;
  onSkip: () => void;
  onClose: () => void;
  /** Where "Review clips" goes. Without it, a link to the dashboard Review page. */
  onReview?: () => void;
}

export function UnreviewedDialog({ count, onSkip, onClose, onReview }: DialogProps) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (d && !d.open) d.showModal?.();
    d?.querySelector<HTMLElement>("[data-initial-focus]")?.focus();
  }, []);
  return (
    <dialog ref={ref} className="dialog" aria-labelledby="unrev-title" aria-describedby="unrev-body"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}>
      <h2 id="unrev-title">{plural(count, "clip")} not reviewed</h2>
      <p id="unrev-body">
        Clips are exported only after you approve them (and translated clips of older datasets only after
        review). Review them first, or export now without them.
      </p>
      <div className="dialog__actions">
        {onReview ? (
          <button type="button" className="btn btn--primary" onClick={onReview}>
            Review clips
          </button>
        ) : (
          <a className="btn btn--primary" href="#/review" onClick={onClose}>
            Review clips
          </a>
        )}
        <button type="button" className="btn" onClick={onSkip}>
          Export without them
        </button>
        <button type="button" className="btn" onClick={onClose} data-initial-focus>
          Cancel
        </button>
      </div>
    </dialog>
  );
}
