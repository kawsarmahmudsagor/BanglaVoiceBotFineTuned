import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { exportDataset, getVideoClips, patchClip } from "../api";
import { summaryText, unreviewedOf, UnreviewedDialog } from "../exportHelpers";
import type { ClipFlag, ReviewClip, StudioClip } from "../types";
import { useJobEvents } from "../useJobEvents";
import { Icon } from "./Icon";
import { GeneratedCard } from "./GeneratedCard";
import { ReviewCard, STATUS_LABEL } from "./ReviewCard";

type Filter = "needs" | "all" | "approved" | "rejected" | "dropped" | "mismatch" | "failed";

const FLAG_LABEL: Record<ClipFlag, string> = {
  incomplete_sentence: "Incomplete sentence",
  unsplit: "Not split by LLM",
  disagree: "Models disagree",
  mismatch: "Heard text differs from the line",
  not_checked: "Not checked",
  script_guard: "Script changed by the guard",
};
const DROP_LABEL: Record<string, string> = {
  bad_stt: "Broken transcript",
  length: "Too short or too long",
  dnsmos: "Low audio quality",
  other_speaker: "Another speaker",
};
const ATTENTION = ["flagged", "needs_review", "pending_llm"];

/** Generated batches: the flag stays on a clip after it is decided, so Needs review looks at the status only. */
const needsGenerated = (c: StudioClip) => c.status != null && ATTENTION.includes(c.status);

const PREDICATE: Record<Filter, (c: StudioClip) => boolean> = {
  needs: (c) => (c.status != null && ATTENTION.includes(c.status)) || c.flag != null,
  all: () => true,
  approved: (c) => c.status === "approved",
  rejected: (c) => c.status === "rejected",
  dropped: (c) => c.status === "dropped",
  mismatch: (c) => c.flag === "mismatch",
  failed: (c) => c.gen_state === "failed",
};
const LABEL: Record<Filter, string> = {
  needs: "Needs review",
  all: "All",
  approved: "Approved",
  rejected: "Rejected",
  dropped: "Dropped",
  mismatch: "Mismatch",
  failed: "Failed",
};
const ORDER: Filter[] = ["needs", "approved", "rejected", "dropped", "all"];
/** Generated (ElevenLabs) batches: Dropped is not a filter there; mismatched lines come first. */
const GENERATED_ORDER: Filter[] = ["all", "needs", "mismatch", "failed", "approved", "rejected"];

/** Seconds as m:ss.s (truncated to a tenth). */
export function formatOrig(s: number): string {
  const t = Math.floor(Math.max(0, s) * 10) / 10;
  const m = Math.floor(t / 60);
  return `${m}:${(t - m * 60).toFixed(1).padStart(4, "0")}`;
}

function toReviewClip(c: StudioClip): ReviewClip | null {
  if (c.status == null) return null;
  return { ...c, status: c.status, reason: c.reason ?? (c.flag === "disagree" ? "disagree" : "review") };
}

function errText(e: unknown) {
  return e instanceof Error ? e.message : String(e);
}

/** The text a tile previews: the final text, else the picked model's text. */
function previewText(c: StudioClip): string {
  return c.text_final ?? (c.text_pick === "b" ? c.text_b : c.text_a) ?? "";
}

export interface ReviewCounts {
  /** Approved clips of the video. */
  approved: number;
  /** Clips that can be reviewed (all but the dropped ones). */
  total: number;
}

interface Props {
  datasetId: string;
  videoId: string;
  /** Called with the approved/total counts whenever the loaded clips change. */
  onCounts?: (counts: ReviewCounts) => void;
  /** Title shown on the review card (falls back to the video id). */
  videoTitle?: string | null;
  /**
   * Show the export button, its progress and the unreviewed dialog here. The Studio passes false: its top bar
   * owns the export, so the review step does not show a second button.
   */
  inlineExport?: boolean;
}

/**
 * The clips of one video: filter chips with counts, the open clip's ReviewCard, and a grid of clip tiles.
 * Each clip is approved by hand; there is no bulk approve.
 */
export function StudioReview({ datasetId, videoId, onCounts, videoTitle, inlineExport = true }: Props) {
  const [clips, setClips] = useState<StudioClip[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [filter, setFilter] = useState<Filter | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [unreviewed, setUnreviewed] = useState<number | null>(null);
  const [starting, setStarting] = useState(false);
  // without the inline export the Studio owns it, so no second events socket here
  const { exportState, markExportStarted } = useJobEvents(inlineExport ? datasetId : null);
  const exportBtn = useRef<HTMLButtonElement>(null);
  const cardRef = useRef<HTMLDivElement>(null);
  const tilesRef = useRef<HTMLUListElement>(null);
  const scrollTo = useRef<"card" | "tile" | null>(null);

  const load = useCallback(() => {
    setLoadError(null);
    getVideoClips(datasetId, videoId).then(setClips, (e: unknown) => setLoadError(errText(e)));
  }, [datasetId, videoId]);
  useEffect(() => {
    setClips(null);
    load();
  }, [load]);

  const generated = (clips ?? []).some((c) => c.text_src != null);
  const order = generated ? GENERATED_ORDER : ORDER;
  const predicate = useMemo(
    () => (generated ? { ...PREDICATE, needs: needsGenerated } : PREDICATE),
    [generated],
  );
  const counts = useMemo(() => {
    const out = {} as Record<Filter, number>;
    for (const f of GENERATED_ORDER.concat(ORDER)) out[f] = (clips ?? []).filter(predicate[f]).length;
    return out;
  }, [clips, predicate]);
  const reviewable = clips ? clips.length - counts.dropped - counts.failed : 0;

  const countsRef = useRef(onCounts);
  countsRef.current = onCounts;
  useEffect(() => {
    if (clips) countsRef.current?.({ approved: counts.approved, total: reviewable });
  }, [clips, counts.approved, reviewable]);

  const active: Filter = filter ?? (counts.needs > 0 ? "needs" : "all");
  const shown = useMemo(() => {
    const rows = (clips ?? []).filter(predicate[active]);
    // stable sort: mismatched lines first, the sheet order otherwise
    return generated ? [...rows].sort((a, b) => Number(b.flag === "mismatch") - Number(a.flag === "mismatch")) : rows;
  }, [clips, active, generated, predicate]);
  const current = shown.find((c) => c.id === selected) ?? shown[0] ?? null;

  // keep what the reviewer looks at on screen: the card after a tile click, the tile after J/K
  useEffect(() => {
    const where = scrollTo.current;
    scrollTo.current = null;
    if (!where || !current) return;
    const el =
      where === "card" ? cardRef.current : tilesRef.current?.querySelector<HTMLElement>(`[data-clip="${current.id}"]`);
    el?.scrollIntoView?.({ block: "nearest" });
  }, [current]);

  function replace(updated: Partial<StudioClip> & { id: string }) {
    setClips((cs) => cs && cs.map((c) => (c.id === updated.id ? { ...c, ...updated } : c)));
  }
  /** A generated clip after Regenerate, a take choice or a saved cut: the server's clip replaces the row. */
  function replaceWhole(u: ReviewClip | { id: string; text_final: string | null }) {
    if ("start_s" in u) replace({ ...u, orig_start_s: u.start_s, orig_end_s: u.end_s });
    else replace(u);
  }
  // a trim moves the span: the original-video times move by the same amount
  const merge = (c: StudioClip, r: ReviewClip) => ({
    id: c.id,
    status: r.status,
    text_final: r.text_final,
    text_pick: r.text_pick,
    start_s: r.start_s,
    end_s: r.end_s,
    orig_start_s: c.orig_start_s + (r.start_s - c.start_s),
    orig_end_s: c.orig_end_s + (r.end_s - c.end_s),
    cut_from_start_s: r.cut_from_start_s ?? null,
    cut_from_end_s: r.cut_from_end_s ?? null,
    cut_from_text: r.cut_from_text ?? null,
  });
  function step(d: number) {
    if (!current) return;
    const i = shown.findIndex((c) => c.id === current.id);
    const n = shown[Math.min(shown.length - 1, Math.max(0, i + d))];
    if (n) {
      scrollTo.current = "tile";
      setSelected(n.id);
    }
  }
  function open(id: string) {
    scrollTo.current = "card";
    setSelected(id);
  }

  async function startExport(skip: boolean) {
    setUnreviewed(null);
    setExportError(null);
    setStarting(true);
    try {
      await exportDataset(datasetId, skip ? { skip_unreviewed_translated: true } : {});
      markExportStarted();
    } catch (e) {
      const n = unreviewedOf(e);
      if (n !== null) setUnreviewed(n);
      else setExportError(errText(e));
    } finally {
      setStarting(false);
    }
  }

  const running = exportState.status === "running";
  const pct = exportState.total > 0 ? Math.round((exportState.done / exportState.total) * 100) : 0;
  const failedLine = current?.gen_state === "failed";
  const readOnly = current != null && !failedLine && (current.status === "dropped" || current.status == null);
  const position = current ? shown.findIndex((c) => c.id === current.id) + 1 : 0;

  return (
    <section className="studio-review" data-video-id={videoId} aria-label="Review clips">
      <div className="studio-review__bar">
        <div className="studio-review__filters" role="group" aria-label="Filter clips">
          {order.map((f) => (
            <button key={f} type="button" className="chip" aria-pressed={f === active}
              aria-label={`${LABEL[f]} (${counts[f]})`} onClick={() => setFilter(f)}>
              <span>{LABEL[f]}</span>
              <span className="chip__count">{counts[f]}</span>
            </button>
          ))}
        </div>
        {inlineExport && (
          <button ref={exportBtn} type="button" className="btn btn--small studio-review__export"
            disabled={running || starting} onClick={() => void startExport(false)}>
            <Icon name="download" size={18} />
            Export dataset
          </button>
        )}
      </div>

      {clips !== null && reviewable > 0 && (
        <div className="studio-review__progress">
          <span className="bar bar--thin bar--ok" aria-hidden="true">
            <span className="bar__fill" style={{ width: `${Math.round((counts.approved / reviewable) * 100)}%` }} />
          </span>
          <span className="muted">
            <span className="num">{counts.approved}</span> of <span className="num">{reviewable}</span> approved
          </span>
        </div>
      )}

      {exportError && (
        <p className="notice notice--error" role="alert">
          {exportError}
        </p>
      )}
      {exportState.status !== "idle" && (
        <div className="ds-export__status" aria-live="polite">
          <div className="bar" role="progressbar" aria-label="Export progress" aria-valuemin={0} aria-valuemax={100}
            aria-valuenow={exportState.status === "done" ? 100 : pct}>
            <span className={`bar__fill${exportState.status === "failed" ? " bar__fill--failed" : ""}`}
              style={{ width: `${exportState.status === "done" ? 100 : pct}%` }} />
          </div>
          {running && (
            <p className="num">
              {exportState.total ? `Writing clip ${exportState.done} of ${exportState.total}` : "Preparing…"}
            </p>
          )}
          {exportState.status === "done" &&
            exportState.summary &&
            summaryText(exportState.summary).map((l, i) => (
              <p key={l}>
                {l}
                {i === 0 && <span className="ds-export__out">{exportState.summary!.out_dir}</span>}
              </p>
            ))}
          {exportState.status === "failed" && (
            <p className="notice--error" role="alert">
              Export failed: {exportState.error}
            </p>
          )}
        </div>
      )}
      {loadError && (
        <div className="banner" role="alert">
          <p>Could not load the clips: {loadError}</p>
          <button type="button" className="btn btn--small" onClick={load}>
            Try again
          </button>
        </div>
      )}
      {clips === null && !loadError && <p className="muted">Loading clips…</p>}
      {clips !== null && shown.length === 0 && (
        <div className="empty studio-review__empty">
          <Icon name="listChecks" size={28} />
          <p>No clips in this filter.</p>
        </div>
      )}

      {current && (
        <div className="studio-review__grid">
          <div className="studio-review__card" ref={cardRef}>
            <p className="studio-review__pos muted">
              Clip <span className="num">{position}</span> of <span className="num">{shown.length}</span>
              {active !== "all" && <> in {LABEL[active].toLowerCase()}</>}
            </p>
            {readOnly ? (
              <div className="panel rcard rcard--readonly">
                {current.status === "dropped" ? (
                  <p className="rcard__dropped">
                    <Icon name="x" size={18} />
                    <span>
                      Dropped:{" "}
                      <strong>{DROP_LABEL[current.drop_reason ?? ""] ?? current.drop_reason ?? "unknown reason"}</strong>
                    </span>
                  </p>
                ) : (
                  <p className="muted">Processing…</p>
                )}
                {current.text_a && (
                  <p lang="bn" className="rcard__readonly-text">
                    {current.text_a}
                  </p>
                )}
              </div>
            ) : current.text_src != null ? (
              <GeneratedCard key={current.id} datasetId={datasetId}
                clip={{ ...current, status: current.status ?? "needs_review", reason: current.reason ?? "review" }}
                onApprove={async (text, cut) =>
                  replaceWhole(await patchClip(datasetId, current.id, { text_final: text, status: "approved", ...cut }))}
                onReject={async () => replaceWhole(await patchClip(datasetId, current.id, { status: "rejected" }))}
                onChanged={replaceWhole} />
            ) : (
              <ReviewCard key={current.id} clip={toReviewClip(current)!} videoTitle={videoTitle}
                onApprove={async (text, cut) =>
                  replace(merge(current, await patchClip(datasetId, current.id,
                    { text_final: text, status: "approved", ...cut })))}
                onReject={async () =>
                  replace(merge(current, await patchClip(datasetId, current.id, { status: "rejected" })))}
                onEdit={async (text) => {
                  // only text_final: a late response must not write an older status back
                  const r = await patchClip(datasetId, current.id, { text_final: text });
                  replace({ id: current.id, text_final: r.text_final });
                }}
                onSwapped={(r) => replace(merge(current, r))}
                onNext={() => step(1)} onPrev={() => step(-1)} />
            )}
          </div>

          <ul className="studio-review__tiles" ref={tilesRef} aria-label="Clips">
            {shown.map((c) => {
              const text = previewText(c);
              return (
                <li key={c.id}>
                  <button type="button" className={`rtile${c.status ? ` rtile--${c.status}` : ""}`} data-clip={c.id}
                    aria-current={current.id === c.id} onClick={() => open(c.id)}>
                    <span className="rtile__top">
                      <span className="num rtile__time">{c.text_src != null ? `Line ${c.idx + 1}` : `${formatOrig(c.orig_start_s)}–${formatOrig(c.orig_end_s)}`}</span>
                      {c.text_pick && (
                        <span className={`rtile__model rtile__model--${c.text_pick}`}>
                          <span className="visually-hidden">Model </span>
                          {c.text_pick.toUpperCase()}
                        </span>
                      )}
                      {c.status && <span className={`pill pill--${c.status}`}>{STATUS_LABEL[c.status]}</span>}
                    </span>
                    <span className="rtile__text" lang="bn">
                      {text || <span className="muted">No text</span>}
                    </span>
                    {c.flag && (
                      <span className="rtile__flag">
                        <Icon name="alert" size={14} />
                        {FLAG_LABEL[c.flag]}
                      </span>
                    )}
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      )}

      {unreviewed !== null && (
        <UnreviewedDialog count={unreviewed}
          onClose={() => {
            setUnreviewed(null);
            exportBtn.current?.focus();
          }}
          onSkip={() => void startExport(true)} />
      )}
    </section>
  );
}
