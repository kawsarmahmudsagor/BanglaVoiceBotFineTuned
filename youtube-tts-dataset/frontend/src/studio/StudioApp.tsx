import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  UploadError,
  addStudioUrl,
  createDataset,
  deleteVideo,
  listStudioVideos,
  resumeBatch,
  finishBatch,
  retryVideo,
  skipVideo,
  uploadStudioFile,
} from "../api";
import { Icon } from "../components/Icon";
import { formatDuration } from "../components/ProgressRow";
import { StudioReview, type ReviewCounts } from "../components/StudioReview";
import type { DatasetSummary, StudioVideo, VideoState } from "../types";
import { useDatasets } from "../useDatasets";
import { useJobEvents } from "../useJobEvents";
import { EditStage } from "./EditStage";
import { ExportPanel } from "./ExportPanel";
import { PrepareProgress } from "./PrepareProgress";
import { EL_PROGRESS_STEPS, prepareState } from "./progressModel";
import { SheetImport } from "./SheetImport";
import { StepHeader } from "./StepHeader";
import { stepOrder, studioStep, type CutView, type Step } from "./steps";
import { TopBar, type NewDatasetBody } from "./TopBar";
import { VideoRail, type Upload } from "./VideoRail";

const POLL_MS = 5000;

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const duplicateId = (e: unknown): string | null => {
  if (!(e instanceof ApiError) || e.status !== 409) return null;
  const d = (e.body as { detail?: { video_id?: string } } | null)?.detail;
  return typeof d?.video_id === "string" ? d.video_id : null;
};

function Progress({ done, total, label }: { done?: number; total?: number; label: string }) {
  const known = total !== undefined && total > 0;
  const pct = known ? Math.min(100, Math.round(((done ?? 0) / total) * 100)) : undefined;
  return (
    <div className="bar" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
      <span className="bar__fill" style={{ width: `${pct ?? 5}%` }} />
    </div>
  );
}

export interface StudioWorkspaceProps {
  dataset: DatasetSummary | null;
  datasets: DatasetSummary[];
  onSelectDataset: (id: string | null) => void;
  onDatasetCreated: (id: string) => void | Promise<void>;
  /** The dataset list failed to load: shown as a banner with a retry. */
  loadError?: string | null;
  onRetryLoad?: () => void;
}

/** The whole Studio for one dataset: top bar, step header, video rail and the stage for the selected video. */
export function StudioWorkspace({ dataset, datasets, onSelectDataset, onDatasetCreated, loadError, onRetryLoad }: StudioWorkspaceProps) {
  const datasetId = dataset?.id ?? null;
  const { videos: live } = useJobEvents(datasetId);
  const [rows, setRows] = useState<StudioVideo[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [view, setView] = useState<CutView>("edit");
  const [wantExport, setWantExport] = useState(false);
  const [busy, setBusy] = useState(false);
  const [acting, setActing] = useState(false); // Stop / Retry / Resume in flight
  const [message, setMessage] = useState<string | null>(null);
  const [upload, setUpload] = useState<Upload | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [railOpen, setRailOpen] = useState(false);
  const [adding, setAdding] = useState(false); // the sheet import is open for a new sheet (ElevenLabs)
  // approved/total of the open done video, reported by StudioReview once its clips are loaded
  const [reviewCounts, setReviewCounts] = useState<(ReviewCounts & { id: string }) | null>(null);

  const seq = useRef(0);
  const datasetRef = useRef<string | null>(datasetId);
  datasetRef.current = datasetId;

  const reload = useCallback(async () => {
    if (!datasetId) return;
    const mine = ++seq.current;
    try {
      const list = await listStudioVideos(datasetId);
      if (mine === seq.current && datasetRef.current === datasetId) setRows(list);
    } catch (e) {
      if (mine === seq.current && datasetRef.current === datasetId) setMessage(errText(e));
    }
  }, [datasetId]);

  useEffect(() => {
    seq.current += 1; // drop in-flight lists of the previous dataset
    setRows([]);
    setSelected(null);
    setView("edit");
    setWantExport(false);
    setMessage(null);
    setUpload(null);
    setActionError(null);
    setReviewCounts(null);
    setAdding(false);
    void reload();
  }, [reload]);

  // Refresh when a stage finishes or a video completes (seen as a change in the live snapshot).
  const liveSig = live.map((v) => `${v.id}:${v.status}:${Object.values(v.stages).filter(Boolean).length}`).join("|");
  const firstSig = useRef(true);
  useEffect(() => {
    if (firstSig.current) {
      firstSig.current = false;
      return;
    }
    void reload();
  }, [liveSig, reload]);

  const active = rows.some((r) => r.status === "fetching" || r.status === "queued" || r.status === "running");
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => void reload(), POLL_MS);
    return () => clearInterval(t);
  }, [active, reload]);

  // Open the newest video by default.
  useEffect(() => {
    if (selected === null && !upload && !adding && rows.length > 0) setSelected(rows[rows.length - 1].id);
  }, [rows, selected, upload, adding]);

  const liveById = useMemo(() => new Map<string, VideoState>(live.map((v) => [v.id, v])), [live]);
  const current = rows.find((r) => r.id === selected) ?? null;
  const lastDone = [...rows].reverse().find((r) => r.status === "done") ?? null;
  const kind = dataset?.kind ?? "youtube";
  const step = studioStep(current, upload !== null, view, wantExport, kind);

  const closeRail = useCallback(() => setRailOpen(false), []);
  // From Prepare onward the video gets the full width; the list stays reachable as a drawer.
  const railCollapsed = current !== null && (step === "prepare" || step === "generate" || step === "review" || step === "export");

  function selectVideo(id: string) {
    setSelected(id);
    setAdding(false);
    setView("edit");
    setWantExport(false);
    setActionError(null);
    setRailOpen(false);
  }

  function addSheet() {
    setSelected(null);
    setAdding(true);
    setWantExport(false);
    setActionError(null);
    setRailOpen(false);
  }

  /** A sheet was uploaded or a batch started: show it once the list has it. */
  async function openBatch(id: string) {
    await reload();
    selectVideo(id);
  }

  function openExport() {
    const target = current?.status === "done" ? current : lastDone;
    if (!target) return;
    if (target.id !== selected) selectVideo(target.id);
    setWantExport(true);
  }

  async function createNew({ name, speaker, kind: newKind, ...voice }: NewDatasetBody) {
    const r = await createDataset({
      name,
      speaker: speaker || undefined,
      urls: "",
      allow_empty: true,
      // a YouTube dataset is sent as before: the kind is the backend's default
      ...(newKind === "elevenlabs" ? { kind: newKind, ...voice } : {}),
    });
    await onDatasetCreated(r.dataset_id);
  }

  async function removeVideo(id: string) {
    if (!datasetId) return;
    const row = rows.find((r) => r.id === id);
    const name = row?.title || id;
    const running = row && (row.status === "running" || row.status === "queued");
    const ask = running
      ? `"${name}" is still being prepared. Stop it and delete the video and its clips?`
      : `Delete "${name}" and its clips from this dataset?`;
    if (!window.confirm(ask)) return;
    setBusy(true);
    setMessage(null);
    try {
      await deleteVideo(datasetId, id);
      if (selected === id) {
        setSelected(null);
        setView("edit");
        setWantExport(false);
        setActionError(null);
      }
      await reload();
    } catch (err) {
      setMessage(errText(err));
    } finally {
      setBusy(false);
    }
  }

  async function addUrl(url: string): Promise<boolean> {
    if (!datasetId) return false;
    setBusy(true);
    setMessage(null);
    try {
      const r = await addStudioUrl(datasetId, url);
      selectVideo(r.video_id);
      await reload();
      return true;
    } catch (err) {
      const dup = duplicateId(err);
      if (dup) {
        selectVideo(dup);
        await reload();
        return true;
      }
      setMessage(errText(err));
      return false;
    } finally {
      setBusy(false);
    }
  }

  async function doUpload(file: File) {
    if (!datasetId) return;
    const forDataset = datasetId;
    const stale = () => datasetRef.current !== forDataset;
    setMessage(null);
    setSelected(null);
    setWantExport(false);
    setView("edit");
    setRailOpen(false);
    setUpload({ name: file.name, sent: 0, total: file.size });
    try {
      const r = await uploadStudioFile(forDataset, file, (sent, total) => {
        if (!stale()) setUpload({ name: file.name, sent, total });
      });
      if (!stale()) setSelected(r.video_id);
    } catch (err) {
      if (stale()) return;
      if (err instanceof UploadError && err.status === 409 && err.video_id) setSelected(err.video_id);
      else setMessage(errText(err));
    } finally {
      if (!stale()) {
        setUpload(null);
        await reload();
      }
    }
  }

  async function act(fn: () => Promise<unknown>) {
    setActionError(null);
    setActing(true);
    try {
      await fn();
    } catch (err) {
      setActionError(errText(err));
    }
    try {
      await reload();
    } finally {
      setActing(false);
    }
  }

  const go: Partial<Record<Step, () => void>> = {};
  if (current?.status === "awaiting_cut") {
    go.edit = () => setView("edit");
    go.preview = () => setView("preview");
  }
  if (current?.status === "done") {
    go.review = () => setWantExport(false);
    go.export = () => setWantExport(true);
  }

  function renderStage() {
    if (!dataset) {
      return (
        <div className="empty stage-pad">
          <Icon name="database" size={28} />
          <p>Create or select a dataset first.</p>
        </div>
      );
    }
    if (upload && !current) {
      return (
        <div className="stage-pad import">
          <h2 className="stage__title">Uploading {upload.name}</h2>
          <Progress done={upload.sent} total={upload.total} label="Upload progress" />
          <p className="muted num">
            {(upload.sent / 1048576).toFixed(1)} / {(upload.total / 1048576).toFixed(1)} MB
          </p>
        </div>
      );
    }
    if (kind === "elevenlabs" && !current) {
      return (
        <div className="stage-pad">
          <SheetImport datasetId={dataset.id} video={null} onUploaded={(id) => void openBatch(id)} onStarted={(id) => void openBatch(id)} />
        </div>
      );
    }
    if (!current) {
      return (
        <div className="empty stage-pad">
          <Icon name="film" size={28} />
          <p>Paste a YouTube link or drop a video to start.</p>
          <button type="button" className="btn only-narrow" onClick={() => setRailOpen(true)}>
            <Icon name="plus" />
            Add a video
          </button>
        </div>
      );
    }
    const lv = liveById.get(current.id);
    const id = current.id;
    return (
      <>
        <header className="stage__head">
          <h2 className="stage__title">{current.title || current.id}</h2>
          <span className="stage__meta muted">
            {current.source === "transcript" ? (
              `Transcript${current.tts?.pilot ? " · Pilot" : ""}`
            ) : current.source === "sheet" ? (
              `Script sheet${current.tts?.side ? ` · ${current.tts.side === "seller" ? "Seller" : "Customer"}` : ""}${current.tts?.pilot ? " · Pilot" : ""}`
            ) : (
              <>
                <span className="num">{formatDuration(current.duration_s)}</span>
                {" · "}
                {current.source === "youtube" ? "YouTube" : "Uploaded file"}
              </>
            )}
          </span>
        </header>
        {current.warning && <p className="notice">{current.warning}</p>}
        {step === "import" && kind === "elevenlabs" && (
          <SheetImport datasetId={dataset.id} video={current} onUploaded={(id) => void openBatch(id)} onStarted={(id) => void openBatch(id)} />
        )}
        {step === "import" && kind !== "elevenlabs" && (
          <div className="import">
            <p className="muted">Fetching the video…</p>
            <Progress done={lv?.progress.download?.done} total={lv?.progress.download?.total} label="Download progress" />
          </div>
        )}
        {(step === "edit" || step === "preview") && (
          <EditStage
            key={id}
            datasetId={dataset.id}
            video={current}
            view={view}
            onView={setView}
            onStarted={() => {
              setView("edit");
              void reload();
            }}
          />
        )}
        {step === "generate" && (
          <PrepareProgress
            video={prepareState(dataset.id, current, lv)}
            steps={EL_PROGRESS_STEPS}
            tts={current.tts}
            busy={acting}
            onStop={() => void act(() => skipVideo(dataset.id, id))}
            onRetry={() => void act(() => retryVideo(dataset.id, id))}
            onResume={(cap) => void act(() => resumeBatch(dataset.id, id, cap))}
            onFinish={() => void act(() => finishBatch(dataset.id, id))}
          />
        )}
        {step === "prepare" && (
          <PrepareProgress
            video={prepareState(dataset.id, current, lv)}
            busy={acting}
            onStop={() => void act(() => skipVideo(dataset.id, id))}
            onRetry={() => void act(() => retryVideo(dataset.id, id))}
          />
        )}
        {step === "review" && current.tts?.pilot && rows.find((r) => r.id === current.tts?.parent)?.status === "awaiting_cut" && (
          <SheetImport datasetId={dataset.id} video={current} onUploaded={() => {}} onStarted={(id) => void openBatch(id)} />
        )}
        {step === "review" && (
          <StudioReview
            key={id}
            datasetId={dataset.id}
            videoId={id}
            onCounts={(c) => setReviewCounts({ id, ...c })}
            videoTitle={current.title}
            inlineExport={false}
          />
        )}
        {step === "export" && <ExportPanel dataset={dataset} onBack={() => setWantExport(false)} />}
        {actionError && (
          <p className="notice notice--error" role="alert">
            {actionError}
          </p>
        )}
      </>
    );
  }

  return (
    <div className={railCollapsed ? "studio-app studio-app--railless" : "studio-app"}>
      <TopBar
        datasets={datasets}
        datasetId={datasetId}
        onSelectDataset={onSelectDataset}
        onCreateDataset={createNew}
        onExport={openExport}
        canExport={lastDone !== null}
        railOpen={railOpen}
        railCollapsed={railCollapsed}
        onToggleRail={() => setRailOpen((o) => !o)}
      />
      <StepHeader current={step} order={stepOrder(kind)} onGo={go} />
      {loadError && (
        <div className="banner studio-banner" role="alert">
          <Icon name="alert" />
          <p>Could not reach the backend: {loadError}</p>
          {onRetryLoad && (
            <button type="button" className="btn btn--small" onClick={onRetryLoad}>
              Try again
            </button>
          )}
        </div>
      )}
      <div className={railCollapsed ? "studio studio--wide" : "studio"}>
        <VideoRail
          rows={rows}
          selected={selected}
          liveById={liveById}
          reviewCounts={reviewCounts}
          onSelect={selectVideo}
          onDelete={(id) => void removeVideo(id)}
          enabled={dataset !== null}
          busy={busy}
          onAddUrl={addUrl}
          onUpload={(f) => void doUpload(f)}
          upload={upload}
          message={message}
          open={railOpen}
          onClose={closeRail}
          collapsed={railCollapsed}
          kind={kind}
          onAddSheet={addSheet}
        />
        <main className={`stage stage--${step}`} aria-label="Stage">
          {renderStage()}
        </main>
      </div>
    </div>
  );
}

/** The standalone Studio app at /studio. */
export function StudioApp() {
  const { datasets, dataset, selectDataset, reloadDatasets, onDatasetCreated, loadError } = useDatasets();
  return (
    <StudioWorkspace
      dataset={dataset}
      datasets={datasets}
      onSelectDataset={selectDataset}
      onDatasetCreated={onDatasetCreated}
      loadError={loadError}
      onRetryLoad={() => void reloadDatasets()}
    />
  );
}
