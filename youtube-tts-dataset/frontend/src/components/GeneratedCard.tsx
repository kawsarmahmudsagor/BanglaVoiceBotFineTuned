import { useEffect, useRef, useState } from "react";
import { ApiError, chooseTake, clipAudioUrl, getSubscription, patchClip, regenerateClip } from "../api";
import type { ReviewClip } from "../types";
import { Icon } from "./Icon";
import { formatDuration } from "./ProgressRow";
import { type Cut, SAVE_DEBOUNCE_MS, origOf, wordDiff } from "./ReviewCard";
import { type Handle, TrimBar } from "./TrimBar";
import type { Span } from "./trimModel";
import { Waveform } from "./Waveform";


/** What the card reports back: a whole clip after a server action, or just the saved text after an autosave. */
export type ClipUpdate = ReviewClip | { id: string; text_final: string | null };

interface Props {
  clip: ReviewClip;
  datasetId: string;
  /** Saves `text` as the dataset text and approves; `cut` is set when the handles moved and were not saved yet. */
  onApprove: (text: string, cut?: Cut) => unknown;
  onReject: () => unknown;
  onChanged: (update: ClipUpdate) => void;
}

function errorText(e: unknown): string {
  if (e instanceof ApiError) {
    const detail = (e.body as { detail?: { error?: string; message?: string } } | null)?.detail;
    if (e.status === 402) return "Out of ElevenLabs credits.";
    if (detail?.error === "tts_key_rejected") return "ElevenLabs rejected the API key. Check the key in Settings.";
    if (detail && typeof detail === "object" && detail.message) return detail.message;
  }
  return e instanceof Error ? e.message : String(e);
}

const FLAG_BADGE = { mismatch: "Mismatch", not_checked: "Not checked", script_guard: "Script guard" } as const;

/**
 * One generated line to review (ElevenLabs batch): its audio with trim handles, the sheet line and the text
 * Scribe heard, the dataset text, the takes and Regenerate. Render with `key={clip.id}`.
 */
export function GeneratedCard({ clip, datasetId, onApprove, onReject, onChanged }: Props) {
  const failed = clip.gen_state === "failed";
  const [text, setText] = useState(clip.text_final ?? clip.text_auto ?? clip.text_src ?? "");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [resetText, setResetText] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [audio, setAudio] = useState<HTMLAudioElement | null>(null);
  const takes = clip.takes ?? [];
  const chosenAt = Math.max(0, takes.findIndex((t) => t.chosen));
  const [viewed, setViewed] = useState(chosenAt);
  const [orig, setOrig] = useState<Span>(() => origOf(clip));
  const [span, setSpan] = useState<Span>({ start: clip.start_s, end: clip.end_s });
  const [selected, setSelected] = useState<Handle | null>(null);
  const [cutDirty, setCutDirty] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const unsaved = useRef<string | null>(null);
  const mounted = useRef(true);
  const textRef = useRef(text);
  textRef.current = text;
  const spanRef = useRef(span);
  spanRef.current = span;
  const cutRef = useRef(cutDirty);
  cutRef.current = cutDirty;
  const changed = useRef(onChanged);
  changed.current = onChanged;
  const clipRef = useRef(clip);
  clipRef.current = clip;

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      if (unsaved.current !== null && !cutRef.current) {
        clearTimeout(timer.current);
        void Promise.resolve(patchClip(datasetId, clipRef.current.id, { text_final: unsaved.current })).catch(() => {});
      }
    };
  }, [datasetId]);

  // another take than the chosen one plays whole (?take=N); the trim belongs to the chosen take
  const viewedTake = takes[viewed];
  const other = viewedTake !== undefined && !viewedTake.chosen;
  const otherRef = useRef(other);
  otherRef.current = other;

  // play only the kept part: the <audio> holds the original span
  const rel = (t: number) => t - orig.start;
  useEffect(() => {
    if (!audio || !playing || other) return;
    let frame = 0;
    const tick = () => {
      if (audio.currentTime >= rel(spanRef.current.end)) {
        audio.pause();
        audio.currentTime = rel(spanRef.current.start);
        return;
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [audio, playing, orig.start, other]); // eslint-disable-line react-hooks/exhaustive-deps

  function togglePlay() {
    if (!audio) return;
    if (audio.paused && otherRef.current) {
      audio.play().catch((e: unknown) => setError(`Could not play the take: ${errorText(e)}`));
    } else if (audio.paused) {
      if (audio.currentTime < rel(span.start) - 0.01 || audio.currentTime >= rel(span.end) - 0.01)
        audio.currentTime = rel(span.start);
      audio.play().catch((e: unknown) => setError(`Could not play the clip: ${errorText(e)}`));
    } else audio.pause();
  }

  function change(value: string) {
    setText(value);
    setError(null);
    if (cutRef.current) return; // with an unsaved cut the text goes with Save cut
    unsaved.current = value;
    clearTimeout(timer.current);
    timer.current = setTimeout(() => {
      unsaved.current = null;
      patchClip(datasetId, clip.id, { text_final: value }).then(
        (r) => mounted.current && changed.current({ id: clip.id, text_final: r.text_final }),
        (e: unknown) => mounted.current && setError(`Edit not saved: ${errorText(e)}`),
      );
    }, SAVE_DEBOUNCE_MS);
  }

  /** Takes the server's clip: text, span and take position follow it. */
  function applyServer(res: ReviewClip) {
    clearTimeout(timer.current);
    unsaved.current = null;
    setText(res.text_final ?? res.text_auto ?? res.text_src ?? "");
    setOrig(origOf(res));
    setSpan({ start: res.start_s, end: res.end_s });
    cutRef.current = false;
    setCutDirty(false);
    setViewed(Math.max(0, (res.takes ?? []).findIndex((t) => t.chosen)));
    changed.current(res);
  }

  async function run(action: () => Promise<ReviewClip | undefined>) {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      if (unsaved.current !== null) {
        // a text edit still inside the debounce window must reach the server before its answer replaces the text
        const pending = unsaved.current;
        clearTimeout(timer.current);
        unsaved.current = null;
        await patchClip(datasetId, clip.id, { text_final: pending });
      }
      const res = await action();
      if (res && mounted.current) applyServer(res);
    } catch (e) {
      if (mounted.current) setError(errorText(e));
    } finally {
      if (mounted.current) setBusy(false);
    }
  }

  const credits = (clip.text_src ?? "").length;
  const regenerate = () =>
    run(async () => {
      let left = "";
      try {
        left = ` ${(await getSubscription()).remaining} credits left.`;
      } catch {
        // the question is still worth asking without the balance
      }
      if (!window.confirm(`Regenerate this line for ${credits} credits?${left}`)) return undefined;
      return regenerateClip(datasetId, clip.id, resetText);
    });
  const useTake = () => run(() => chooseTake(datasetId, clip.id, takes[viewed].take));
  const saveCut = (reset: boolean) =>
    run(() =>
      patchClip(datasetId, clip.id, reset
        ? { reset: true }
        : { start_s: span.start, end_s: span.end, text_final: text }));

  async function decide(kind: "approve" | "reject") {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      if (kind === "approve") {
        clearTimeout(timer.current);
        unsaved.current = null;
        const cut = cutRef.current ? { start_s: span.start, end_s: span.end } : undefined;
        await (cut ? onApprove(text, cut) : onApprove(text));
        cutRef.current = false;
      } else {
        await onReject();
      }
    } catch (e) {
      if (mounted.current) setError(errorText(e));
    } finally {
      if (mounted.current) setBusy(false);
    }
  }

  const heard = wordDiff(clip.text_src ?? null, clip.text_a);
  const missing = heard.a.filter((t) => t.changed);
  const view = takes[viewed];
  const flag = clip.flag === "mismatch" || clip.flag === "not_checked" || clip.flag === "script_guard" ? clip.flag : null;
  const decided = clip.status === "approved" || clip.status === "rejected";
  const titleId = `clip-${clip.id}-title`;

  return (
    <article className="rcard rcard--generated panel" aria-labelledby={titleId}>
      <header className="rcard__head">
        <div className="rcard__title">
          <h2 id={titleId}>
            Line {clip.idx + 1}
            {clip.conv && <span className="rcard__conv"> {clip.conv}</span>}
          </h2>
          {!failed && <span className="num rcard__dur">{formatDuration(span.end - span.start)}</span>}
        </div>
        <div className="rcard__tags">
          {flag && <span className={`pill pill--flag-${flag}`}>{FLAG_BADGE[flag]}</span>}
          {failed && <span className="pill pill--failed">Failed</span>}
          {decided && <span className={`pill pill--${clip.status}`}>{clip.status === "approved" ? "Approved" : "Rejected"}</span>}
        </div>
      </header>
      {failed && clip.gen_error && <p className="notice notice--error">{clip.gen_error}</p>}

      {!failed && (
        <div className="rcard__player">
          <button type="button" className="btn btn--play" onClick={togglePlay} aria-label={playing ? "Pause clip" : "Play clip"}>
            <Icon name={playing ? "pause" : "play"} className="icon--fill" />
          </button>
          {other ? (
            <p className="muted rcard__takenote">{`Take ${viewedTake.take}, whole. Use this take to trim it.`}</p>
          ) : (
            <Waveform datasetId={datasetId} clipId={clip.id} audio={audio} height={48} orig>
              <TrimBar orig={orig} span={span} selected={selected} onSelect={setSelected}
                onChange={(s) => { cutRef.current = true; setCutDirty(true); clearTimeout(timer.current); unsaved.current = null; setSpan(s); }} />
            </Waveform>
          )}
          <audio ref={setAudio} src={other ? clipAudioUrl(datasetId, clip.id, false, viewedTake.take) : clipAudioUrl(datasetId, clip.id, true)} preload="auto"
            onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />
        </div>
      )}
      {!failed && (cutDirty || clip.cut_from_start_s != null) && (
        <div className="rcard__cut-actions">
          <button type="button" className="btn btn--small" disabled={busy || !cutDirty} onClick={() => void saveCut(false)}>
            Save cut
          </button>
          {clip.cut_from_start_s != null && (
            <button type="button" className="btn btn--small btn--ghost" disabled={busy} onClick={() => void saveCut(true)}>
              Reset
            </button>
          )}
        </div>
      )}

      {clip.context_prev && (
        <p className="rcard__context" lang="bn">
          Customer: &quot;{clip.context_prev}&quot;
        </p>
      )}

      <label className="field rcard__final">
        <span className="rcard__final-label">Dataset text</span>
        <textarea className="rcard__text" lang="bn" value={text} rows={2} spellCheck={false}
          onChange={(e) => change(e.target.value)} />
      </label>

      <section className="rcard__src">
        <h3>Original line</h3>
        <p lang="bn" aria-label="Original line">{clip.text_src}</p>
      </section>

      {!failed && (
        <section className="rcard__src">
          <h3>
            What Scribe heard
            {clip.cer != null && <span className="num rcard__cer"> CER {Math.round(clip.cer * 100)}%</span>}
          </h3>
          <p lang="bn" aria-label="What Scribe heard">
            {heard.b.length === 0 && <span className="muted">No text</span>}
            {heard.b.map((t, i) => (
              <span key={i}>
                {i > 0 && " "}
                {t.changed ? <ins className="diff diff--b">{t.text}</ins> : t.text}
              </span>
            ))}
            {missing.map((t, i) => (
              <span key={i}> <del className="diff diff--a">{t.text}</del></span>
            ))}
          </p>
        </section>
      )}

      {error && <p className="notice notice--error rcard__error" role="alert">{error}</p>}

      {takes.length > 0 && (
        <div className="rcard__takes">
          <div className="rcard__takenav">
            <button type="button" className="btn btn--ghost btn--icon btn--small" aria-label="Previous take"
              disabled={viewed === 0} onClick={() => setViewed(viewed - 1)}>
              <Icon name="chevronLeft" size={16} />
            </button>
            <span className="rcard__take">Take {viewed + 1} of {takes.length}</span>
            <button type="button" className="btn btn--ghost btn--icon btn--small" aria-label="Next take"
              disabled={viewed === takes.length - 1} onClick={() => setViewed(viewed + 1)}>
              <Icon name="chevronRight" size={16} />
            </button>
          </div>
          {view?.cer != null && <span className="muted rcard__takecer">Take CER {Math.round(view.cer * 100)}%</span>}
          <button type="button" className="btn btn--small" disabled={busy || view?.chosen} onClick={() => void useTake()}>
            Use this take
          </button>
        </div>
      )}

      <div className="rcard__regen">
        <button type="button" className="btn btn--small" disabled={busy} onClick={() => void regenerate()}>
          Regenerate ({credits} credits)
        </button>
        <label className="rcard__check">
          <input type="checkbox" checked={resetText} onChange={(e) => setResetText(e.target.checked)} />
          Reset text from new take
        </label>
      </div>

      <div className="rcard__actions">
        <button type="button" className="btn btn--ok rcard__approve" disabled={busy || failed} onClick={() => void decide("approve")}>
          <Icon name="check" size={18} />
          Approve
        </button>
        <button type="button" className="btn btn--ghost rcard__reject" disabled={busy || failed} onClick={() => void decide("reject")}>
          <Icon name="x" size={18} />
          Reject
        </button>
      </div>
    </article>
  );
}
