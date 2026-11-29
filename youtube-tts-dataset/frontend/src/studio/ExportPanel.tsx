import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { exportDataset, getStats } from "../api";
import { Icon } from "../components/Icon";
import { formatHours, plural, summaryText, unreviewedOf, UnreviewedDialog } from "../exportHelpers";
import type { DatasetStats, DatasetSummary } from "../types";
import { useJobEvents } from "../useJobEvents";

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

interface Props {
  dataset: DatasetSummary;
  /** "Back to review" (also the dialog's "Review clips"). */
  onBack?: () => void;
}

/**
 * The Studio's Export step: dataset stats, then the same export flow as the dashboard Dataset page
 * (409 unreviewed asks first and can retry without them; progress arrives on the WebSocket).
 */
export function ExportPanel({ dataset, onBack }: Props) {
  const id = dataset.id;
  const { exportState, markExportStarted } = useJobEvents(id);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [statsError, setStatsError] = useState<string | null>(null);
  const [outDir, setOutDir] = useState("");
  const [starting, setStarting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [unreviewed, setUnreviewed] = useState<number | null>(null);
  const exportBtn = useRef<HTMLButtonElement>(null);

  const loadStats = useCallback(() => {
    setStatsError(null);
    getStats(id).then(setStats, (e: unknown) => setStatsError(errText(e)));
  }, [id]);

  useEffect(() => {
    setStats(null);
    setExportError(null);
    setUnreviewed(null);
    loadStats();
  }, [loadStats]);

  useEffect(() => {
    if (exportState.status === "done") loadStats();
  }, [exportState.status, loadStats]);

  async function startExport(skipUnreviewed: boolean) {
    setUnreviewed(null);
    setExportError(null);
    setStarting(true);
    try {
      await exportDataset(id, { out_dir: outDir.trim() || undefined, skip_unreviewed_translated: skipUnreviewed || undefined });
      markExportStarted();
    } catch (e) {
      const n = unreviewedOf(e);
      if (n !== null) setUnreviewed(n);
      else setExportError(errText(e));
    } finally {
      setStarting(false);
    }
  }

  // focus goes back to Export once the modal dialog is gone (it is inert while the dialog is open)
  const refocus = useRef(false);
  useEffect(() => {
    if (unreviewed === null && refocus.current) {
      refocus.current = false;
      exportBtn.current?.focus();
    }
  }, [unreviewed]);

  function closeDialog() {
    refocus.current = true;
    setUnreviewed(null);
  }

  const running = exportState.status === "running";
  const done = exportState.status === "done";
  const failed = exportState.status === "failed";
  const pct = done ? 100 : exportState.total > 0 ? Math.round((exportState.done / exportState.total) * 100) : 0;
  const waiting = stats?.dropped.unreviewed ?? 0;

  return (
    <section className="export" aria-labelledby="export-title">
      {onBack && (
        <button type="button" className="btn btn--ghost btn--small export__back" onClick={onBack}>
          <Icon name="chevronLeft" size={18} />
          Back to review
        </button>
      )}

      <header className="export__head">
        <span className="export__mark" aria-hidden="true">
          <Icon name="download" size={22} />
        </span>
        <div>
          <h2 id="export-title" className="export__title">
            Export the dataset
          </h2>
          <p className="muted export__lede">
            The kept clips of <span lang="bn" className="export__name">{dataset.name}</span> are written out
            with their text, split into train, val and test.
          </p>
        </div>
      </header>

      {statsError && (
        <div className="banner" role="alert">
          <Icon name="alert" />
          <p>Could not load the dataset stats: {statsError}</p>
          <button type="button" className="btn btn--small" onClick={loadStats}>
            Try again
          </button>
        </div>
      )}

      <dl className="export__stats" data-testid="export-stats" aria-busy={stats === null && !statsError}>
        <div className={`export__stat${stats && stats.clips_kept > 0 ? " export__stat--kept" : ""}`}>
          <dt>Clips kept</dt>
          <dd className="num">{stats ? stats.clips_kept : "–"}</dd>
        </div>
        <div className="export__stat">
          <dt>Audio</dt>
          <dd className="num">{stats ? formatHours(stats.hours_kept) : "–"}</dd>
        </div>
        <div className={`export__stat${waiting > 0 ? " export__stat--warn" : ""}`}>
          <dt>Not reviewed yet</dt>
          <dd className="num">{stats ? waiting : "–"}</dd>
        </div>
      </dl>
      {waiting > 0 && (
        <p className="notice export__hint">
          {plural(waiting, "clip")} still {waiting === 1 ? "waits" : "wait"} for review. Only approved clips are
          exported.
        </p>
      )}

      <form className="export__form" onSubmit={(e: FormEvent) => {
        e.preventDefault();
        void startExport(false);
      }}>
        <details className="exact export__folder">
          <summary>
            <Icon name="chevronRight" size={16} className="exact__chev" />
            Output folder
            <span className="muted export__folder-now">{outDir.trim() ? outDir.trim() : "default"}</span>
          </summary>
          <label className="field export__field">
            <span>
              Output folder{" "}
              <span className="field__hint">
                leave empty for <span lang="bn">{dataset.name}</span> in the default export folder (YTDS_EXPORT_DIR)
              </span>
            </span>
            <input className="input" value={outDir} onChange={(e) => setOutDir(e.target.value)} spellCheck={false}
              autoComplete="off" placeholder={`…\\var\\import\\${dataset.name}`}
              aria-describedby={exportError ? "studio-export-error" : undefined} />
          </label>
        </details>
        <div className="export__go">
          <p className="field__hint export__note">
            Replaces a previous export in the same folder. A folder that holds anything else is left alone.
          </p>
          <button ref={exportBtn} type="submit" className="btn btn--primary" disabled={running || starting}
            aria-busy={running || starting}>
            <Icon name="download" />
            Export dataset
          </button>
        </div>
      </form>

      {exportError && (
        <p id="studio-export-error" className="notice notice--error" role="alert">
          {exportError}
        </p>
      )}

      {exportState.status !== "idle" && (
        <div className={`export__status export__status--${exportState.status}`} aria-live="polite">
          <div className="export__status-row">
            <span className="export__status-label">
              {running ? "Exporting" : done ? "Export finished" : "Export failed"}
            </span>
            <span className="num muted">{`${pct}%`}</span>
          </div>
          <div className={`bar${done ? " bar--ok" : ""}`} role="progressbar" aria-label="Export progress"
            aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
            <span className={`bar__fill${failed ? " bar__fill--failed" : ""}`} style={{ width: `${pct}%` }} />
          </div>
          {running && (
            <p className="num muted">
              {exportState.total ? `Writing clip ${exportState.done} of ${exportState.total}` : "Preparing…"}
            </p>
          )}
          {done && exportState.summary && (
            <div className="export__summary">
              {summaryText(exportState.summary).map((l, i) => (
                <p key={l}>
                  {l}
                  {i === 0 && <span className="export__out num">{exportState.summary!.out_dir}</span>}
                </p>
              ))}
            </div>
          )}
          {failed && (
            <p className="notice notice--error" role="alert">
              Export failed: {exportState.error}
            </p>
          )}
        </div>
      )}

      {unreviewed !== null && (
        <UnreviewedDialog count={unreviewed} onClose={closeDialog} onSkip={() => void startExport(true)}
          onReview={onBack && (() => {
            setUnreviewed(null);
            onBack();
          })} />
      )}
    </section>
  );
}
