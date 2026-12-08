import { useEffect, useRef, useState, type DragEvent } from "react";
import { ApiError, UploadError, getPlan, getSubscription, startBatch, uploadSheet } from "../api";
import { Icon } from "../components/Icon";
import type { SheetPlan, StudioVideo, Subscription } from "../types";

const STABILITY = [
  { label: "Creative", value: 0 },
  { label: "Natural", value: 0.5 },
  { label: "Robust", value: 1 },
] as const;
const DEFAULT_STABILITY = 0.5;

/** The pilot's stability is not on the batch row, so the pilot start leaves it here for "Generate all with these settings". */
const stabilityKey = (batchId: string) => `ytds.stability.${batchId}`;

/** A backend 400 carries {error, message}: show the message, which says what to fix. */
function errText(e: unknown): string {
  if (e instanceof ApiError) {
    const detail = (e.body as { detail?: { message?: unknown } } | null)?.detail;
    if (detail && typeof detail === "object" && typeof detail.message === "string") return detail.message;
  }
  return e instanceof Error ? e.message : String(e);
}

interface Props {
  datasetId: string;
  /** The open batch; null while no sheet is open (shows the upload). */
  video: StudioVideo | null;
  /** A sheet was uploaded (or already in the dataset): its batch id. */
  onUploaded: (videoId: string) => void;
  /** A batch started: its id (a pilot is a new batch). */
  onStarted: (videoId: string) => void;
}

/** The import step of an ElevenLabs dataset: upload a sheet, check what it will cost, start the batch. */
export function SheetImport({ datasetId, video, onUploaded, onStarted }: Props) {
  if (!video) return <SheetUpload datasetId={datasetId} onUploaded={onUploaded} />;
  if (video.tts?.pilot && video.tts.parent && video.status === "done") {
    return <PilotDone datasetId={datasetId} pilot={video} onStarted={onStarted} />;
  }
  if (video.status === "awaiting_cut") return <PlanPanel datasetId={datasetId} video={video} onStarted={onStarted} />;
  return (
    <div className="import">
      <p className="muted">Reading the sheet…</p>
    </div>
  );
}

function SheetUpload({ datasetId, onUploaded }: { datasetId: string; onUploaded: (videoId: string) => void }) {
  const [side, setSide] = useState<"seller" | "customer">("seller");
  const [dragOver, setDragOver] = useState(false);
  const [sent, setSent] = useState<{ name: string; pct: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  async function send(file: File) {
    setError(null);
    setSent({ name: file.name, pct: 0 });
    try {
      const r = await uploadSheet(datasetId, file, side, (done, total) =>
        setSent({ name: file.name, pct: total > 0 ? Math.round((done / total) * 100) : 0 }),
      );
      onUploaded(r.video_id);
    } catch (e) {
      if (e instanceof UploadError && e.status === 409 && e.video_id) onUploaded(e.video_id);
      else setError(errText(e));
    } finally {
      setSent(null);
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) void send(file);
  }

  return (
    <div className="import sheet-import">
      <h3 className="stage__title">Import a script sheet</h3>
      <fieldset className="sheet-import__side">
        <legend>Side to generate</legend>
        <label>
          <input type="radio" name="sheet-side" checked={side === "seller"} onChange={() => setSide("seller")} />
          Seller (বিক্রেতা)
        </label>
        <label>
          <input type="radio" name="sheet-side" checked={side === "customer"} onChange={() => setSide("customer")} />
          Customer
        </label>
      </fieldset>
      <div
        className={dragOver ? "dropzone dropzone--over" : "dropzone"}
        role="button"
        tabIndex={0}
        aria-label="Drop a sheet file or click to choose one"
        onClick={() => input.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            input.current?.click();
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
          Drop an .xlsx sheet, or <span className="dropzone__choose">choose one</span>
        </span>
        <input
          ref={input}
          type="file"
          accept=".xlsx"
          className="visually-hidden"
          aria-label="Choose a sheet"
          tabIndex={-1}
          onClick={(e) => e.stopPropagation()}
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) void send(f);
          }}
        />
      </div>
      {sent && (
        <p className="muted num" role="status">
          Uploading {sent.name}… {sent.pct}%
        </p>
      )}
      {error && (
        <p className="notice notice--error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}

function PlanPanel({ datasetId, video, onStarted }: { datasetId: string; video: StudioVideo; onStarted: (videoId: string) => void }) {
  const [plan, setPlan] = useState<SheetPlan | null>(null);
  const [sub, setSub] = useState<Subscription | null>(null);
  const [subDone, setSubDone] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [capText, setCapText] = useState<string | null>(null); // null until the user edits: the default follows the plan
  const [stability, setStability] = useState<number>(DEFAULT_STABILITY);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let live = true;
    setPlan(null);
    setSub(null);
    setSubDone(false);
    setProblem(null);
    getPlan(datasetId, video.id)
      .then((p) => live && setPlan(p))
      .catch((e) => live && setProblem(errText(e)));
    getSubscription()
      .then((s) => live && setSub(s))
      .catch((e) => live && setError(errText(e)))
      .finally(() => live && setSubDone(true));
    return () => {
      live = false;
    };
  }, [datasetId, video.id]);

  if (problem) {
    return (
      <p className="notice notice--error" role="alert">
        {problem}
      </p>
    );
  }
  if (!plan || !subDone) {
    return (
      <div className="import">
        <p className="muted">Reading the plan…</p>
      </div>
    );
  }

  const max = sub?.remaining ?? null;
  const cap = capText === null ? Math.min(plan.chars, max ?? plan.chars) : Math.floor(Number(capText)) || 0;
  const stopsAfter = plan.chars > 0 ? Math.floor((plan.lines * cap) / plan.chars) : 0;
  const resets = sub?.reset_unix ? new Date(sub.reset_unix * 1000).toLocaleDateString() : null;

  function editCap(text: string) {
    const n = Math.max(0, Math.floor(Number(text)) || 0);
    setCapText(String(max !== null ? Math.min(n, max) : n));
  }

  async function start(pilot: boolean) {
    setBusy(true);
    setError(null);
    try {
      if (pilot) localStorage.setItem(stabilityKey(video.id), String(stability));
      const r = await startBatch(datasetId, video.id, { credit_cap: cap, stability, pilot });
      onStarted(r.video_id);
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="import sheet-import">
      <table className="sheet-import__table">
        <thead>
          <tr>
            <th scope="col">Sheet</th>
            <th scope="col">Lines</th>
            <th scope="col">Characters</th>
            <th scope="col">Duplicates</th>
            <th scope="col">Cut off</th>
          </tr>
        </thead>
        <tbody>
          {plan.conversations.map((c) => (
            <tr key={c.conv}>
              <th scope="row">{c.conv}</th>
              <td className="num">{c.lines}</td>
              <td className="num">{c.chars}</td>
              <td className="num">{c.dup}</td>
              <td className="num">{c.cut}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="num">{`${plan.lines} lines · ${plan.chars} characters planned`}</p>
      {sub && <p className="muted num">{`Credits left: ${sub.remaining}${resets ? ` · resets ${resets}` : ""}`}</p>}

      <div className="field">
        <label htmlFor="sheet-cap">Credit cap</label>
        <input
          id="sheet-cap"
          type="number"
          className="input num"
          min={0}
          max={max ?? undefined}
          value={capText ?? String(cap)}
          onChange={(e) => editCap(e.target.value)}
        />
      </div>
      {plan.chars > cap && <p className="notice">{`Generation stops after about ${stopsAfter} lines.`}</p>}

      <fieldset className="sheet-import__stability">
        <legend>Stability</legend>
        {STABILITY.map((s) => (
          <label key={s.label}>
            <input type="radio" name="sheet-stability" checked={stability === s.value} onChange={() => setStability(s.value)} />
            {s.label}
          </label>
        ))}
      </fieldset>

      {error && (
        <p className="notice notice--error" role="alert">
          {error}
        </p>
      )}
      <div className="sheet-import__actions">
        {plan.pilot && (
          <button type="button" className="btn" disabled={busy || cap <= 0} onClick={() => void start(true)}>
            {`Generate pilot (${plan.pilot.chars} credits)`}
          </button>
        )}
        <button type="button" className="btn btn--primary" disabled={busy || cap <= 0} onClick={() => void start(false)}>
          {`Generate all (${plan.chars} credits)`}
        </button>
      </div>
    </div>
  );
}

/** A finished pilot: the rest of the sheet can start with the pilot's cap and stability. */
function PilotDone({ datasetId, pilot, onStarted }: { datasetId: string; pilot: StudioVideo; onStarted: (videoId: string) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const tts = pilot.tts!;

  async function generateAll() {
    setBusy(true);
    setError(null);
    try {
      const raw = localStorage.getItem(stabilityKey(tts.parent!));
      const saved = raw === null ? NaN : Number(raw);
      const stability = STABILITY.some((s) => s.value === saved) ? saved : DEFAULT_STABILITY;
      const r = await startBatch(datasetId, tts.parent!, { credit_cap: tts.credit_cap ?? tts.chars_used, stability, pilot: false });
      onStarted(r.video_id);
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="notice sheet-import__pilot">
      <p>Pilot finished. Review its clips, then generate the rest of the sheet.</p>
      <button type="button" className="btn btn--primary" disabled={busy} onClick={() => void generateAll()}>
        Generate all with these settings
      </button>
      {error && (
        <p className="notice notice--error" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
