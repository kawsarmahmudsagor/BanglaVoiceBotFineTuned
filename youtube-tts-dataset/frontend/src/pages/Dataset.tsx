import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import { exportDataset, getStats } from "../api";
import { CardHead } from "../components/CardHead";
import { Icon } from "../components/Icon";
import { formatHours, plural, summaryText, unreviewedOf, UnreviewedDialog } from "../exportHelpers";
import type { DatasetStats, DatasetSummary } from "../types";
import { useJobEvents } from "../useJobEvents";

const DROP_LABEL: Record<string, string> = {
  dnsmos: "Low audio quality (DNSMOS)",
  other_speaker: "Another speaker",
  length: "Too short or too long",
  rejected: "Rejected in review",
  unreviewed: "Not reviewed yet",
  other: "Other",
};
// per-video column: dropped/rejected clips counted by drop_reason or status
const DROP_SHORT: Record<string, string> = {
  dnsmos: "low quality",
  other_speaker: "other speaker",
  length: "length",
  rejected: "rejected",
};
const DROP_ORDER = ["dnsmos", "other_speaker", "length", "rejected", "unreviewed"];
const SPLITS = ["train", "val", "test"] as const;

function dropText(dropped: Record<string, number>): string {
  const parts = Object.entries(dropped)
    .filter(([, n]) => n > 0)
    .map(([k, n]) => `${n} ${DROP_SHORT[k] ?? k}`);
  return parts.length ? parts.join(", ") : "none";
}

export function DatasetPage({ dataset }: { dataset: DatasetSummary | null }) {
  const id = dataset?.id ?? null;
  const { exportState, markExportStarted } = useJobEvents(id);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [statsError, setStatsError] = useState<string | null>(null);
  const [outDir, setOutDir] = useState("");
  const [starting, setStarting] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const [unreviewed, setUnreviewed] = useState<number | null>(null);
  const exportBtn = useRef<HTMLButtonElement>(null);

  const loadStats = useCallback(() => {
    if (!id) return;
    setStatsError(null);
    getStats(id).then(setStats, (e: unknown) => setStatsError(e instanceof Error ? e.message : String(e)));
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
    if (!id) return;
    setUnreviewed(null);
    setExportError(null);
    setStarting(true);
    try {
      await exportDataset(id, { out_dir: outDir.trim() || undefined, skip_unreviewed_translated: skipUnreviewed || undefined });
      markExportStarted();
    } catch (e) {
      const n = unreviewedOf(e);
      if (n !== null) setUnreviewed(n);
      else setExportError(e instanceof Error ? e.message : String(e));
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

  if (!dataset) {
    return (
      <div className="panel empty">
        <Icon name="database" size={28} />
        Pick a dataset above to see what it holds and export it.
      </div>
    );
  }

  const running = exportState.status === "running";
  const pct = exportState.total > 0 ? Math.round((exportState.done / exportState.total) * 100) : 0;
  const droppedKeys = stats
    ? [...DROP_ORDER, ...Object.keys(stats.dropped).filter((k) => !DROP_ORDER.includes(k))]
    : [];
  const maxDrop = stats ? Math.max(1, ...Object.values(stats.dropped)) : 1;
  const splitHours = stats ? SPLITS.reduce((n, s) => n + stats.splits[s].hours, 0) : 0;

  return (
    <>
      {statsError && (
        <div className="banner" role="alert">
          <Icon name="alert" />
          <p>Could not load the dataset stats: {statsError}</p>
          <button type="button" className="btn btn--small" onClick={loadStats}>
            Try again
          </button>
        </div>
      )}

      <div className="ds-grid">
        <section className="panel ds-kept" aria-labelledby="kept-title">
          <CardHead icon="check" id="kept-title">Kept for training</CardHead>
          <p className="overall__figure num">{stats ? formatHours(stats.hours_kept) : "–"}</p>
          <p className="muted ds-kept__clips">{stats ? plural(stats.clips_kept, "clip") : "Loading…"}</p>
        </section>

        <section className="panel" aria-labelledby="dropped-title">
          <CardHead icon="x" id="dropped-title">Not kept</CardHead>
          <ul className="drops">
            {droppedKeys.map((k) => {
              const n = stats?.dropped[k] ?? 0;
              return (
                <li key={k} className="drops__row">
                  <span>{DROP_LABEL[k] ?? k}</span>
                  <span className="drops__bar" aria-hidden="true">
                    <span style={{ width: `${(n / maxDrop) * 100}%` }} />
                  </span>
                  <span className="num">{n}</span>
                </li>
              );
            })}
          </ul>
        </section>

        <section className="panel ds-splits" aria-labelledby="splits-title">
          <CardHead icon="listChecks" id="splits-title">Split preview</CardHead>
          <div className="splitbar" aria-hidden="true">
            {SPLITS.map((s) => (
              <span key={s} className={`splitbar__part splitbar__part--${s}`}
                style={{ width: `${stats && splitHours > 0 ? (stats.splits[s].hours / splitHours) * 100 : 0}%` }} />
            ))}
          </div>
          <table className="table table--compact">
            <thead>
              <tr>
                <th scope="col">Split</th>
                <th scope="col">Clips</th>
                <th scope="col">Audio</th>
                <th scope="col">Share</th>
              </tr>
            </thead>
            <tbody>
              {SPLITS.map((s) => (
                <tr key={s}>
                  <th scope="row">
                    <span className={`swatch swatch--${s}`} aria-hidden="true" />
                    {s}
                  </th>
                  <td className="num">{stats?.splits[s].clips ?? "–"}</td>
                  <td className="num">{stats ? formatHours(stats.splits[s].hours) : "–"}</td>
                  <td className="num">{stats && splitHours > 0 ? `${Math.round((stats.splits[s].hours / splitHours) * 100)}%` : "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>

      <section className="panel ds-export" aria-labelledby="export-title">
        <CardHead icon="download" id="export-title">Export</CardHead>
        <form className="ds-export__form" onSubmit={(e: FormEvent) => {
          e.preventDefault();
          void startExport(false);
        }}>
          <label className="field ds-export__path">
            <span>
              Output folder{" "}
              <span className="field__hint">
                leave empty for <span lang="bn">{dataset.name}</span> in the default export folder (YTDS_EXPORT_DIR)
              </span>
            </span>
            <input className="input" value={outDir} onChange={(e) => setOutDir(e.target.value)} spellCheck={false}
              autoComplete="off" placeholder={`…\\var\\import\\${dataset.name}`}
              aria-describedby={exportError ? "export-error" : undefined} />
          </label>
          <button ref={exportBtn} type="submit" className="btn btn--primary" disabled={running || starting}>
            <Icon name="download" size={18} />
            {running ? "Exporting…" : starting ? "Starting…" : "Export"}
          </button>
        </form>
        <p className="field__hint ds-export__note">
          Replaces a previous export in the same folder. A folder that holds anything else is left alone.
        </p>
        {exportError && (
          <p id="export-error" className="notice notice--error" role="alert">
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
            {exportState.status === "done" && exportState.summary && (
              <>
                {summaryText(exportState.summary).map((l, i) => (
                  <p key={l}>
                    {l}
                    {i === 0 && <span className="ds-export__out">{exportState.summary!.out_dir}</span>}
                  </p>
                ))}
              </>
            )}
            {exportState.status === "failed" && (
              <p className="notice--error" role="alert">
                Export failed: {exportState.error}
              </p>
            )}
          </div>
        )}
      </section>

      <section className="card card--table" aria-labelledby="ds-videos-title">
        <CardHead icon="film" id="ds-videos-title"
          aside={stats ? <span className="card__count num">{stats.videos.length}</span> : undefined}>
          Videos
        </CardHead>
        <div className="table-wrap table-wrap--scroll">
          <table className="table">
            <thead>
              <tr>
                <th scope="col">Video</th>
                <th scope="col">Status</th>
                <th scope="col">Clips kept</th>
                <th scope="col">Audio kept</th>
                <th scope="col">Not kept</th>
              </tr>
            </thead>
            <tbody>
              {stats?.videos.map((v) => (
                <tr key={v.video_id}>
                  <td className="prow__title">
                    <span lang="bn">{v.title || v.video_id}</span>
                    <span className="prow__meta">{v.video_id}</span>
                  </td>
                  <td>
                    <span className={`pill pill--${v.status}`}>{v.status === "skipped" ? "stopped" : v.status}</span>
                  </td>
                  <td className="num kept">{v.clips_kept}</td>
                  <td className="num">{formatHours(v.hours_kept)}</td>
                  <td className="muted">{dropText(v.dropped)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {stats && stats.videos.length === 0 && (
            <p className="empty">
              <Icon name="film" size={28} />
              No videos yet. Add YouTube URLs on the Jobs page.
            </p>
          )}
        </div>
      </section>

      {unreviewed !== null && (
        <UnreviewedDialog count={unreviewed} onClose={closeDialog} onSkip={() => void startExport(true)} />
      )}
    </>
  );
}
