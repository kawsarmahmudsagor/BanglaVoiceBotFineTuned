import { useEffect, useRef, useState, type DragEvent, type FormEvent } from "react";
import { Icon } from "../components/Icon";
import { formatDuration } from "../components/ProgressRow";
import type { DatasetKind, Stage, StudioVideo, VideoState } from "../types";

export const STAGE_LABELS: Record<Stage, string> = {
  download: "Download",
  cut: "Cut ranges",
  separate: "Separate vocals",
  pieces: "Find speech pieces",
  transcribe_a: "Transcribe (model A)",
  transcribe_b: "Transcribe (model B)",
  punctuate_pieces: "Punctuate pieces",
  group: "Group into clips",
  quality: "Quality checks",
  select: "Pick best text",
  punctuate: "Punctuate clips",
  parse: "Read file",
  generate: "Generate voice",
  prepare: "Prepare audio",
  check: "Check speech",
  transliterate: "Transliterate",
};

export interface Upload {
  name: string;
  sent: number;
  total: number;
}

const STATUS_TEXT: Record<StudioVideo["status"], string> = {
  fetching: "Fetching",
  awaiting_cut: "Ready to edit",
  queued: "Queued",
  running: "Preparing",
  paused: "Paused",
  done: "Done",
  failed: "Failed",
  skipped: "Stopped",
};

interface Props {
  rows: StudioVideo[];
  selected: string | null;
  liveById: Map<string, VideoState>;
  /** Approved/total of one done video whose clips are loaded (the open one); others show their clip count. */
  reviewCounts?: { id: string; approved: number; total: number } | null;
  onSelect: (id: string) => void;
  /** Deletes a video (the caller confirms first). */
  onDelete?: (id: string) => void;
  /** False while no dataset is selected: the add card is disabled. */
  enabled: boolean;
  busy: boolean;
  /** Adds a YouTube URL; resolves true when the field should clear. */
  onAddUrl: (url: string) => Promise<boolean>;
  onUpload: (file: File) => void;
  upload: Upload | null;
  message: string | null;
  /** Drawer state (below 900px, or whenever the rail is collapsed). */
  open: boolean;
  /** From Prepare onward the rail leaves the layout and is reachable only as a drawer (top-bar "Videos"). */
  collapsed?: boolean;
  onClose: () => void;
  /** An ElevenLabs dataset lists sheet batches and adds sheets, not YouTube links. */
  kind?: DatasetKind;
  /** Opens the sheet import (ElevenLabs only). */
  onAddSheet?: () => void;
}

const pctOf = (done: number, total: number) => Math.min(100, Math.round((done / total) * 100));

/** The dataset's Studio videos, plus the add card (YouTube URL, or drop/choose a file). */
export function VideoRail({ rows, selected, liveById, reviewCounts, onSelect, onDelete, enabled, busy, onAddUrl, onUpload, upload, message, open, onClose, collapsed = false, kind = "youtube", onAddSheet }: Props) {
  const sheets = kind === "elevenlabs";
  const [url, setUrl] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const rail = useRef<HTMLElement>(null);

  useEffect(() => {
    if (!open) return;
    rail.current?.querySelector<HTMLElement>("button, input, [tabindex='0']")?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!enabled || !url.trim()) return;
    if (await onAddUrl(url.trim())) setUrl("");
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) onUpload(file);
  }

  return (
    <>
      {open && <button type="button" className="rail-scrim" aria-label="Close videos" tabIndex={-1} onClick={onClose} />}
      <aside id="studio-rail" ref={rail} className={`rail${open ? " rail--open" : ""}${collapsed ? " rail--collapsed" : ""}`}
        aria-label="Videos">
        <section className="rail__card" aria-labelledby="rail-videos-title">
          <div className="rail__head">
            <h2 className="rail__title" id="rail-videos-title">{sheets ? "Batches" : "Videos"}</h2>
            {rows.length > 0 && <span className="chip__count">{rows.length}</span>}
            <button type="button" className="btn btn--ghost btn--icon btn--small rail__close" aria-label="Close videos" onClick={onClose}>
              <Icon name="x" size={18} />
            </button>
          </div>
          {rows.length === 0 ? (
            <p className="rail__empty muted">{enabled ? (sheets ? "No batches yet." : "No videos yet.") : "Pick or create a dataset."}</p>
          ) : (
            <ul className="studio__list">
              {rows.map((r) => {
                const lv = liveById.get(r.id);
                const stage = lv?.currentStage;
                const p = stage ? lv?.progress[stage] : undefined;
                const pct = p && p.total > 0 ? pctOf(p.done, p.total) : null;
                const working = r.status === "running" || r.status === "fetching";
                const lines = r.tts?.lines ?? null;
                const linePct = lines && lines.total > 0 ? pctOf(lines.done, lines.total) : null;
                return (
                  <li key={r.id} className="studio__row">
                    <button
                      type="button"
                      className="studio__item"
                      aria-current={r.id === selected ? "true" : undefined}
                      onClick={() => onSelect(r.id)}
                    >
                      <span className="studio__title">
                        {lines && <Icon name={r.source === "transcript" ? "text" : "sheet"} size={14} />} {r.title || r.id}
                      </span>
                      <span className="studio__meta">
                        <span className={`pill pill--${r.status}`}>{sheets && r.status === "awaiting_cut" ? "Ready to generate" : STATUS_TEXT[r.status]}</span>
                        {lines ? (
                          <span className="studio__count num muted">{`${lines.done} / ${lines.total} lines`}</span>
                        ) : (
                          <span className="num muted">{formatDuration(r.duration_s)}</span>
                        )}
                        {r.status === "done" && !lines &&
                          (reviewCounts?.id === r.id ? (
                            <span className="studio__count studio__count--review" title="Approved clips of all reviewable clips">
                              <span className="num">{`${reviewCounts.approved}/${reviewCounts.total}`}</span> approved
                            </span>
                          ) : (
                            r.clips.kept > 0 && (
                              <span className="studio__count muted" title="Clips kept after the quality checks">
                                <span className="num">{r.clips.kept}</span> {r.clips.kept === 1 ? "clip" : "clips"}
                              </span>
                            )
                          ))}
                      </span>
                      {r.status === "running" && stage && (
                        <span className="studio__stage muted">
                          {STAGE_LABELS[stage]}
                          {pct !== null && <span className="num"> {pct}%</span>}
                        </span>
                      )}
                      {working && (
                        <span className="bar bar--thin" aria-hidden="true">
                          <span className="bar__fill" style={{ width: `${linePct ?? pct ?? 5}%` }} />
                        </span>
                      )}
                    </button>
                    {onDelete && (
                      <button
                        type="button"
                        className="btn btn--ghost btn--icon btn--small studio__delete"
                        aria-label={`Delete ${r.title || r.id}`}
                        title="Delete video"
                        disabled={busy}
                        onClick={() => onDelete(r.id)}
                      >
                        <Icon name="trash" size={16} />
                      </button>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {sheets ? (
          <section className="rail__card addcard" aria-label="Add a sheet or transcript">
            <h2 className="rail__title addcard__title">Add a sheet or transcript</h2>
            <button type="button" className="btn btn--primary" disabled={!enabled} onClick={onAddSheet}>
              <Icon name="plus" />
              Add a sheet or transcript
            </button>
          </section>
        ) : (
        <section className="rail__card addcard" aria-label="Add a video">
          <h2 className="rail__title addcard__title">Add videos</h2>
          <form className="studio__url" onSubmit={(e) => void submit(e)}>
            <div className="field">
              <span className="input-icon">
                <Icon name="link" size={18} />
                <input
                  className="input"
                  value={url}
                  placeholder="YouTube link"
                  aria-label="YouTube URL"
                  onChange={(e) => setUrl(e.target.value)}
                  disabled={!enabled}
                />
              </span>
            </div>
            <button type="submit" className="btn btn--primary" disabled={!enabled || busy || !url.trim()}>
              Add
            </button>
          </form>
          <div
            className={dragOver ? "dropzone dropzone--over" : "dropzone"}
            data-testid="dropzone"
            role="button"
            tabIndex={enabled ? 0 : -1}
            aria-disabled={!enabled || undefined}
            aria-label="Drop a video file or click to choose one"
            onClick={() => enabled && fileInput.current?.click()}
            onKeyDown={(e) => {
              if (enabled && (e.key === "Enter" || e.key === " ")) {
                e.preventDefault();
                fileInput.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
          >
            <Icon name="upload" />
            <span>
              Drop a video or audio file, or <span className="dropzone__choose">choose one</span>
            </span>
            <input
              ref={fileInput}
              type="file"
              accept="video/*,audio/*"
              className="visually-hidden"
              aria-label="Choose a video file"
              tabIndex={-1}
              onClick={(e) => e.stopPropagation()}
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = "";
                if (f) onUpload(f);
              }}
            />
          </div>
          {upload && (
            <div className="addcard__upload" aria-hidden="true">
              <span className="addcard__upname">{upload.name}</span>
              <span className="num">{upload.total > 0 ? pctOf(upload.sent, upload.total) : 0}%</span>
              <span className="bar bar--thin">
                <span className="bar__fill" style={{ width: `${upload.total > 0 ? pctOf(upload.sent, upload.total) : 5}%` }} />
              </span>
            </div>
          )}
          {message && (
            <p className="notice notice--error" role="alert">
              {message}
            </p>
          )}
        </section>
        )}
      </aside>
    </>
  );
}
