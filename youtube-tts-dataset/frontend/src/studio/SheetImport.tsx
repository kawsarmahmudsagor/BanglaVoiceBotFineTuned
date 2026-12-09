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
      <p className="muted">Reading the file…</p>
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
    if (sent) return; // one upload at a time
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
    <div className="import sheet-import sheet-import--upload">
      <h3 className="stage__title">Import a script sheet or transcript</h3>
      <fieldset className="seg sheet-import__side">
        <legend>Side to generate</legend>
        <div className="seg__options">
          <label>
            <input type="radio" name="sheet-side" checked={side === "seller"} onChange={() => setSide("seller")} />
            Seller (বিক্রেতা)
          </label>
          <label>
            <input type="radio" name="sheet-side" checked={side === "customer"} onChange={() => setSide("customer")} />
            Customer
          </label>
        </div>
        <p className="field__hint">Text files: every line is spoken</p>
      </fieldset>
      <div
        className={dragOver ? "dropzone dropzone--over" : "dropzone"}
        role="button"
        tabIndex={0}
        aria-label="Drop a sheet or transcript file, or click to choose one"
        aria-disabled={sent ? true : undefined}
        onClick={() => !sent && input.current?.click()}
        onKeyDown={(e) => {
          if (!sent && (e.key === "Enter" || e.key === " ")) {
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
          Drop an .xlsx sheet or a .txt transcript, or <span className="dropzone__choose">choose one</span>
        </span>
        <input
          ref={input}
          type="file"
          accept=".xlsx,.txt"
          className="visually-hidden"
          aria-label="Choose a sheet"
          disabled={sent !== null}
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
  const transcript = video.source === "transcript";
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
  // capText "" (the user cleared the field): no cap yet, and nothing can start until a number is typed
  const cap = capText === null ? Math.min(plan.chars, max ?? plan.chars) : capText.trim() === "" ? 0 : Math.floor(Number(capText)) || 0;
  const noCredits = max !== null && max <= 0;
  const canStart = !busy && cap >= 1 && !noCredits;
  const stopsAfter = plan.chars > 0 ? Math.floor((plan.lines * cap) / plan.chars) : 0;
  const resets = sub?.reset_unix ? new Date(sub.reset_unix * 1000).toLocaleDateString() : null;

  function editCap(text: string) {
    if (text.trim() === "") {
      setCapText("");
      return;
    }
    const n = Math.max(0, Math.floor(Number(text)) || 0);
    setCapText(String(max !== null ? Math.min(n, max) : n));
  }

  async function start(pilot: boolean) {
    setBusy(true);
    setError(null);
    try {
      const r = await startBatch(datasetId, video.id, { credit_cap: cap, stability, pilot });
      onStarted(r.video_id);
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  }

  const n = (x: number) => x.toLocaleString("en-US");
  const covered = plan.chars > 0 ? Math.min(1, cap / plan.chars) : 0;

  return (
    <div className="import sheet-import">
      <div className="sheet-plan">
        <div className="table-wrap">
          <table className="table table--compact sheet-import__table">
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
                  <td className="num">{n(c.lines)}</td>
                  <td className="num">{n(c.chars)}</td>
                  <td className={c.dup ? "num" : "num sheet-plan__zero"}>{c.dup}</td>
                  <td className={c.cut ? "num" : "num sheet-plan__zero"}>{c.cut}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="sheet-plan__cost">
          <p className="sheet-plan__total">{`${n(plan.lines)} lines · ${n(plan.chars)} characters planned`}</p>
          {sub && <p className="sheet-plan__left muted">{`Credits left: ${n(sub.remaining)}${resets ? ` · resets ${resets}` : ""}`}</p>}
          {noCredits && <p className="notice notice--error" role="alert">No credits left.</p>}

          <div className="field sheet-plan__cap">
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
            <div className={plan.chars > cap ? "capmeter capmeter--short" : "capmeter"} aria-hidden="true">
              <span className="capmeter__fill" style={{ width: `${Math.round(covered * 100)}%` }} />
            </div>
          </div>
          {plan.chars > cap && cap >= 1 && <p className="notice">{`Generation stops after about ${stopsAfter} lines.`}</p>}

          <fieldset className="seg sheet-import__stability">
            <legend>Stability</legend>
            <div className="seg__options">
              {STABILITY.map((s) => (
                <label key={s.label}>
                  <input type="radio" name="sheet-stability" checked={stability === s.value} onChange={() => setStability(s.value)} />
                  {s.label}
                </label>
              ))}
            </div>
          </fieldset>

          {error && (
            <p className="notice notice--error" role="alert">
              {error}
            </p>
          )}
          <div className="sheet-plan__actions">
            <button type="button" className="btn btn--primary" disabled={!canStart} onClick={() => void start(false)}>
              {`Generate all (${n(plan.chars)} credits)`}
            </button>
            {plan.pilot && (
              <>
                <button type="button" className="btn" disabled={!canStart} onClick={() => void start(true)}>
                  {transcript
                    ? `Generate pilot (first ${plan.pilot.lines} lines, ${n(plan.pilot.chars)} credits)`
                    : `Generate pilot (${n(plan.pilot.chars)} credits)`}
                </button>
                <p className="field__hint">
                  {transcript
                    ? `The pilot generates the first ${plan.pilot.lines} lines only, so you can listen before spending the rest.`
                    : `The pilot generates the first sheet only (${plan.pilot.conv}, ${plan.pilot.lines} lines), so you can listen before spending the rest.`}
                </p>
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

/** A finished pilot: the rest of the sheet starts with the pilot's stability; the cap covers the rest of the sheet
 * (the parent's plan), up to the credits left. */
function PilotDone({ datasetId, pilot, onStarted }: { datasetId: string; pilot: StudioVideo; onStarted: (videoId: string) => void }) {
  const what = pilot.source === "transcript" ? "transcript" : "sheet";
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const tts = pilot.tts!;

  async function generateAll() {
    setBusy(true);
    setError(null);
    try {
      const [plan, sub] = await Promise.all([getPlan(datasetId, tts.parent!), getSubscription()]);
      const cap = Math.min(plan.chars, sub.remaining);
      if (cap < 1) {
        setError(sub.remaining <= 0 ? "No credits left." : `Nothing left to generate in this ${what}.`);
        return;
      }
      const r = await startBatch(datasetId, tts.parent!, {
        credit_cap: cap,
        stability: tts.stability ?? DEFAULT_STABILITY,
        pilot: false,
      });
      onStarted(r.video_id);
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="notice sheet-import__pilot">
      <p>{`Pilot finished. Review its clips, then generate the rest of the ${what}.`}</p>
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
