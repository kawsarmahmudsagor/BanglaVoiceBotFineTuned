import { useEffect, useRef, useState } from "react";
import { clipAudioUrl, getClipWords, patchClip } from "../api";
import type { ClipStatus, ReviewClip, ReviewReason } from "../types";
import { Icon } from "./Icon";
import { formatDuration } from "./ProgressRow";
import { type Handle, TrimBar } from "./TrimBar";
import {
  BIG_STEP_S, NO_TIMES_HINT, STEP_S, type Span, type TimedWord, cutText, nudge, place, snapTime, textWords, wordsMatch,
} from "./trimModel";
import { Waveform } from "./Waveform";

/** New bounds sent with an approval when the cut was not saved yet. */
export interface Cut {
  start_s: number;
  end_s: number;
}

/** The span before any trim: the waveform shows all of it. */
export const origOf = (c: ReviewClip): Span => ({ start: c.cut_from_start_s ?? c.start_s, end: c.cut_from_end_s ?? c.end_s });
const EPS = 1e-6;

export const SAVE_DEBOUNCE_MS = 500;

export const REASON_LABEL: Record<ReviewReason, string> = {
  cer: "Flagged",
  translated: "Translated",
  pending_llm: "Waiting for LLM",
  auto: "Auto-accepted",
  disagree: "Models disagree",
  review: "Needs review",
};

export const STATUS_LABEL: Record<ClipStatus, string> = {
  dropped: "Dropped",
  auto: "Auto-accepted",
  flagged: "Flagged",
  needs_review: "Needs review",
  pending_llm: "Waiting for LLM",
  approved: "Approved",
  rejected: "Rejected",
};

export interface DiffToken {
  text: string;
  changed: boolean;
}

// Punctuation is ignored when matching words: model B and the LLM add it, model A may not.
const PUNCT = /[।॥,.?!;:"'“”‘’()[\]{}\-–—]/g;
const tokens = (s: string | null) => (s ?? "").trim().split(/\s+/).filter(Boolean);
const key = (t: string) => t.replace(PUNCT, "");

/** Word-level diff of A and B: a token is `changed` when it is not part of their longest common subsequence. */
export function wordDiff(a: string | null, b: string | null): { a: DiffToken[]; b: DiffToken[] } {
  const ta = tokens(a);
  const tb = tokens(b);
  const ka = ta.map(key);
  const kb = tb.map(key);
  // lcs[i][j] = LCS length of ka[i..] and kb[j..]
  const lcs = Array.from({ length: ta.length + 1 }, () => new Array<number>(tb.length + 1).fill(0));
  for (let i = ta.length - 1; i >= 0; i--)
    for (let j = tb.length - 1; j >= 0; j--)
      lcs[i][j] = ka[i] === kb[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
  const sameA = new Array<boolean>(ta.length).fill(false);
  const sameB = new Array<boolean>(tb.length).fill(false);
  for (let i = 0, j = 0; i < ta.length && j < tb.length; ) {
    if (ka[i] === kb[j]) {
      sameA[i++] = true;
      sameB[j++] = true;
    } else if (lcs[i + 1][j] >= lcs[i][j + 1]) i++;
    else j++;
  }
  return {
    a: ta.map((text, i) => ({ text, changed: !sameA[i] })),
    b: tb.map((text, i) => ({ text, changed: !sameB[i] })),
  };
}

function DiffText({ parts, side }: { parts: DiffToken[]; side: "a" | "b" }) {
  if (!parts.length) return <span className="muted">No text</span>;
  return (
    <>
      {parts.map((t, i) => (
        <span key={i}>
          {i > 0 && " "}
          {t.changed ? <mark className={`diff diff--${side}`}>{t.text}</mark> : t.text}
        </span>
      ))}
    </>
  );
}

function message(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

type SaveState = "idle" | "pending" | "saving" | "saved" | "error";

interface Props {
  clip: ReviewClip;
  /**
   * Saves `text` as the final text and approves; a rejection is shown inline (e.g. 422 for empty text). `cut` is
   * set when the handles moved and the cut was not saved yet: the bounds go in the same request.
   */
  onApprove: (text: string, cut?: Cut) => unknown;
  onReject: () => unknown;
  onNext: () => void;
  onPrev: () => void;
  /** Saves the final text; called 500 ms after the last keystroke. */
  onEdit: (text: string) => unknown;
  videoTitle?: string | null;
  /** Called with the server's clip after a model swap, a saved cut or a reset. */
  onSwapped?: (clip: ReviewClip) => void;
}

/**
 * One clip to review. Keys: Space play/pause, Enter approve, R reject, J next, K previous; with a trim handle
 * selected, ←/→ move it 20 ms (Shift: 100 ms) and Esc deselects it. They are ignored while the final-text box
 * has focus, except Ctrl+Enter which approves. Render with `key={clip.id}`.
 */
export function ReviewCard({ clip, onApprove, onReject, onNext, onPrev, onEdit, videoTitle, onSwapped }: Props) {
  const [text, setText] = useState(
    clip.text_final ?? (clip.text_pick === "b" ? clip.text_b : clip.text_a) ?? "",
  );
  const [save, setSave] = useState<SaveState>("idle");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [audio, setAudio] = useState<HTMLAudioElement | null>(null);
  const boxRef = useRef<HTMLTextAreaElement>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const unsaved = useRef<string | null>(null);
  const mounted = useRef(true);

  const props = useRef({ onApprove, onReject, onNext, onPrev, onEdit });
  props.current = { onApprove, onReject, onNext, onPrev, onEdit };
  const textRef = useRef(text);
  textRef.current = text;
  const clipRef = useRef(clip);
  clipRef.current = clip;
  const swappedRef = useRef(onSwapped);
  swappedRef.current = onSwapped;

  // trimming (spec 2026-12-03-ytds-review-trim): the waveform shows the original span, the handles the kept part
  const [orig, setOrig] = useState<Span>(() => origOf(clip));
  const [span, setSpan] = useState<Span>({ start: clip.start_s, end: clip.end_s });
  const [trimmed, setTrimmed] = useState(clip.cut_from_start_s != null);
  const [cutDirty, setCutDirty] = useState(false);
  const [selected, setSelected] = useState<Handle | null>(null);
  const [words, setWords] = useState<TimedWord[]>([]);
  const [menu, setMenu] = useState<number | null>(null);
  const [hint, setHint] = useState(false);
  const spanRef = useRef(span);
  spanRef.current = span;
  const cutRef = useRef(cutDirty);
  cutRef.current = cutDirty;

  useEffect(() => {
    let live = true;
    Promise.resolve(getClipWords(clip.dataset_id, clip.id)).then(
      (r) => live && setWords(r?.words ?? []),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [clip.dataset_id, clip.id]);

  /** From here until Save cut, the text is saved only together with the bounds (the server records the
   * pre-trim text on the first bounds change, so the text must not reach it first). */
  function markCut() {
    cutRef.current = true;
    setCutDirty(true);
    clearTimeout(timer.current);
    unsaved.current = null;
  }

  function moveSpan(next: Span) {
    markCut();
    setSpan(next);
  }

  /** Cut at text word `i`: trims the text, and moves the handle when the text words line up with word times. */
  function cutAt(i: number, which: Handle) {
    const inSpan = words.filter((w) => w.start >= span.start - EPS && w.end <= span.end + EPS);
    const aligned = wordsMatch(text, inSpan);
    markCut();
    change(cutText(text, i, which));
    setMenu(null);
    setHint(!aligned);
    if (aligned) moveSpan(place(span, orig, which, snapTime(words, words.indexOf(inSpan[0]) + i, which, orig)));
  }

  function applyServer(res: ReviewClip) {
    clearTimeout(timer.current);
    unsaved.current = null;
    setText(res.text_final ?? "");
    setOrig(origOf(res));
    setSpan({ start: res.start_s, end: res.end_s });
    setTrimmed(res.cut_from_start_s != null);
    cutRef.current = false;
    setCutDirty(false);
    setHint(false);
    setSave("idle");
    onSwapped?.(res);
  }

  async function saveCut(reset: boolean) {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      const body = reset
        ? { reset: true }
        : { start_s: spanRef.current.start, end_s: spanRef.current.end, text_final: textRef.current };
      const res = await patchClip(clip.dataset_id, clip.id, body);
      if (mounted.current) applyServer(res);
    } catch (e) {
      if (mounted.current) setError(`Could not ${reset ? "reset" : "save"} the cut: ${message(e)}`);
    } finally {
      if (mounted.current) setBusy(false);
    }
  }

  function saveNow(value: string) {
    clearTimeout(timer.current);
    unsaved.current = null;
    setSave("saving");
    let result: unknown;
    try {
      result = props.current.onEdit(value);
    } catch (e) {
      result = Promise.reject(e);
    }
    Promise.resolve(result).then(
      () => {
        if (mounted.current) setSave("saved");
      },
      (e: unknown) => {
        if (!mounted.current) return;
        setSave("error");
        setError(`Edit not saved: ${message(e)}`);
      },
    );
  }

  function flush() {
    if (unsaved.current !== null) saveNow(unsaved.current);
  }

  function change(value: string) {
    setText(value);
    setError(null);
    setSave("pending");
    if (cutRef.current) return; // with an unsaved cut the text goes with Save cut, so the server keeps the original
    unsaved.current = value;
    clearTimeout(timer.current);
    timer.current = setTimeout(() => saveNow(value), SAVE_DEBOUNCE_MS);
  }

  async function decide(kind: "approve" | "reject") {
    if (busy) return;
    setBusy(true);
    setError(null);
    const pending = unsaved.current;
    try {
      if (kind === "approve") {
        // approving saves the text in the same request
        clearTimeout(timer.current);
        unsaved.current = null;
        const cut = cutRef.current ? { start_s: spanRef.current.start, end_s: spanRef.current.end } : undefined;
        await (cut ? props.current.onApprove(textRef.current, cut) : props.current.onApprove(textRef.current));
        cutRef.current = false; // saved with the approval: unmount must not send it again
        if (mounted.current) setCutDirty(false);
      } else {
        flush();
        await props.current.onReject();
      }
    } catch (e) {
      if (!mounted.current) return;
      setError(message(e));
      if (kind === "approve" && pending !== null) saveNow(textRef.current); // the edit still needs saving
    } finally {
      if (mounted.current) setBusy(false);
    }
  }

  const [pick, setPick] = useState(clip.text_pick);
  async function swap(which: "a" | "b") {
    if (busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await patchClip(clip.dataset_id, clip.id, { text_pick: which });
      if (!mounted.current) return;
      clearTimeout(timer.current);
      unsaved.current = null;
      setText(res.text_final ?? "");
      setPick(res.text_pick ?? which);
      setSave("idle");
      onSwapped?.(res);
    } catch (e) {
      if (mounted.current) setError(`Could not swap the text: ${message(e)}`);
    } finally {
      if (mounted.current) setBusy(false);
    }
  }

  // play only the kept part: the <audio> holds the original span
  const rel = (t: number) => t - orig.start;
  useEffect(() => {
    if (!audio || !playing) return;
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
  }, [audio, playing, orig.start]); // eslint-disable-line react-hooks/exhaustive-deps

  function togglePlay() {
    if (!audio) return;
    const { start, end } = spanRef.current;
    if (audio.paused && (audio.currentTime < rel(start) - 0.01 || audio.currentTime >= rel(end) - 0.01))
      audio.currentTime = rel(start);
    if (audio.paused) audio.play().catch((e: unknown) => setError(`Could not play the clip: ${message(e)}`));
    else audio.pause();
  }

  // unmount (next clip): keep pending edits
  useEffect(() => {
    mounted.current = true; // StrictMode runs effects twice
    return () => {
      mounted.current = false;
      if (cutRef.current) {
        // leaving the clip (J/K) with an unsaved cut: save it, text included
        const body = { start_s: spanRef.current.start, end_s: spanRef.current.end, text_final: textRef.current };
        void Promise.resolve(patchClip(clipRef.current.dataset_id, clipRef.current.id, body)).then(
          (r) => r && swappedRef.current?.(r),
          () => {},
        );
      } else if (unsaved.current !== null) {
        clearTimeout(timer.current);
        void Promise.resolve(props.current.onEdit(unsaved.current)).catch(() => {});
      }
    };
  }, []);

  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const keyHandler = useRef<(e: KeyboardEvent) => void>(() => {});
  keyHandler.current = (e: KeyboardEvent) => {
    const t = e.target instanceof HTMLElement ? e.target : null;
    if (t && t === boxRef.current) {
      if (e.key === "Enter" && e.ctrlKey && !e.repeat) {
        e.preventDefault();
        void decide("approve");
      }
      return;
    }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = t?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || t?.isContentEditable) return;
    if (selectedRef.current && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
      e.preventDefault();
      const step = (e.shiftKey ? BIG_STEP_S : STEP_S) * (e.key === "ArrowLeft" ? -1 : 1);
      moveSpan(nudge(spanRef.current, orig, selectedRef.current, step));
      return;
    }
    if (e.key === "Escape" && selectedRef.current) {
      setSelected(null);
      return;
    }
    const onControl = tag === "BUTTON" || tag === "A" || tag === "SUMMARY"; // Space/Enter activate them
    switch (e.key) {
      case " ":
        if (onControl) return;
        e.preventDefault();
        togglePlay();
        break;
      case "Enter":
        if (onControl || e.repeat) return;
        e.preventDefault();
        void decide("approve");
        break;
      case "r":
      case "R":
        if (!e.repeat) void decide("reject");
        break;
      case "j":
      case "J":
        props.current.onNext();
        break;
      case "k":
      case "K":
        props.current.onPrev();
        break;
    }
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keyHandler.current(e);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, []);

  // text_b exists only in datasets transcribed before model B was removed
  const hasB = clip.text_b != null;
  const diff = wordDiff(clip.text_a, clip.text_b);
  const translated = clip.text_source === "translated" || clip.reason === "translated" || clip.reason === "pending_llm";
  const titleId = `clip-${clip.id}-title`;
  const errorId = `clip-${clip.id}-error`;
  const saveText: Record<SaveState, string> = {
    idle: "",
    pending: "Unsaved changes",
    saving: "Saving…",
    saved: "Saved",
    error: "Not saved",
  };

  const from = formatDuration(clip.orig_start_s ?? clip.start_s);
  const to = formatDuration(clip.orig_end_s ?? clip.end_s);
  const decided = clip.status === "approved" || clip.status === "rejected";

  return (
    <article className="rcard panel" aria-labelledby={titleId}>
      <header className="rcard__head">
        <div className="rcard__title">
          <h2 id={titleId}>
            Clip {clip.idx + 1}{" "}
            <span className="rcard__time num">
              {from}
              <span className="rcard__sep"> to </span>
              {to}
            </span>
          </h2>
          <div className="rcard__meta">
            <span className="rcard__video" lang="bn" title={clip.video_id}>
              {videoTitle || clip.video_id}
            </span>
            <dl className="rcard__metrics">
              <div>
                <dt>Length</dt>
                <dd className="num">{(span.end - span.start).toFixed(1)} s</dd>
              </div>
              <div>
                <dt>DNSMOS</dt>
                <dd className="num">{clip.dnsmos == null ? "–" : clip.dnsmos.toFixed(2)}</dd>
              </div>
              {clip.cer != null && (
                <div>
                  <dt>CER</dt>
                  <dd className="num">{`${Math.round(clip.cer * 100)}%`}</dd>
                </div>
              )}
            </dl>
          </div>
        </div>
        <div className="rcard__tags">
          {pick != null && (
            <span className={`pill pill--model-${pick}`} title="Where the final text comes from">
              Model {pick.toUpperCase()}
            </span>
          )}
          <span className={`pill pill--reason-${clip.reason}`}>{REASON_LABEL[clip.reason]}</span>
          {(trimmed || cutDirty) && <span className="pill pill--trimmed">Trimmed</span>}
          {decided && <span className={`pill pill--${clip.status}`}>{STATUS_LABEL[clip.status]}</span>}
        </div>
      </header>

      <div className="rcard__player">
        <button type="button" className="btn btn--play" onClick={togglePlay}
          aria-label={playing ? "Pause clip" : "Play clip"} aria-keyshortcuts="Space">
          <Icon name={playing ? "pause" : "play"} className="icon--fill" />
        </button>
        <Waveform datasetId={clip.dataset_id} clipId={clip.id} audio={audio} height={48} orig>
          <TrimBar orig={orig} span={span} selected={selected} onSelect={setSelected} onChange={moveSpan} />
        </Waveform>
        <audio ref={setAudio} src={clipAudioUrl(clip.dataset_id, clip.id, true)} preload="auto"
          onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />
      </div>

      <label className="field rcard__final">
        <span className="rcard__final-label">
          Final text
          <span className={`rcard__save rcard__save--${save}`} aria-live="polite">
            {saveText[save]}
          </span>
        </span>
        <textarea ref={boxRef} className="rcard__text" lang="bn" value={text} onChange={(e) => change(e.target.value)}
          aria-describedby={error ? errorId : undefined} aria-invalid={error ? true : undefined} rows={2}
          spellCheck={false} />
      </label>
      <div className="rcard__cut">
        <div className="rcard__words" role="group" aria-label="Cut at a word" lang="bn">
          {textWords(text).map((w, i) => (
            <span key={i} className="rcard__wordwrap">
              <button type="button" className={`rcard__word${menu === i ? " rcard__word--on" : ""}`}
                onClick={() => setMenu(menu === i ? null : i)}>
                {w}
              </button>
              {menu === i && (
                <span className="rcard__wordmenu">
                  <button type="button" className="btn btn--small" onClick={() => cutAt(i, "start")}>
                    Start here
                  </button>
                  <button type="button" className="btn btn--small" onClick={() => cutAt(i, "end")}>
                    End here
                  </button>
                </span>
              )}
            </span>
          ))}
        </div>
        {hint && <p className="field__hint rcard__cut-hint">{NO_TIMES_HINT}</p>}
        <div className="rcard__cut-actions">
          <button type="button" className="btn btn--small" disabled={busy || !cutDirty} onClick={() => void saveCut(false)}>
            Save cut
          </button>
          {trimmed && (
            <button type="button" className="btn btn--small btn--ghost" disabled={busy} onClick={() => void saveCut(true)}>
              Reset
            </button>
          )}
        </div>
      </div>
      {error && (
        <p id={errorId} className="notice notice--error rcard__error" role="alert">
          {error}
        </p>
      )}

      <div className={`rcard__compare${hasB ? " rcard__compare--two" : ""}`}>
        <section aria-label="Transcript" className={`rcard__src rcard__src--a${pick === "a" ? " rcard__src--picked" : ""}`}>
          <h3>
            {clip.text_pick != null ? "Model A" : "Transcript"}
            {pick === "a" && <span className="rcard__inuse">in use</span>}
          </h3>
          <p lang="bn">
            {hasB ? <DiffText parts={diff.a} side="a" /> : clip.text_a || <span className="muted">No text</span>}
          </p>
        </section>
        {hasB && (
          <section aria-label="Model B transcript" className={`rcard__src rcard__src--b${pick === "b" ? " rcard__src--picked" : ""}`}>
            <h3>
              Model B
              {pick === "b" && <span className="rcard__inuse">in use</span>}
            </h3>
            <p lang="bn">
              <DiffText parts={diff.b} side="b" />
            </p>
          </section>
        )}
      </div>

      {clip.text_pick != null && (
        <div className="rcard__swap">
          <button type="button" className="btn btn--small rcard__use rcard__use--a" disabled={busy || !clip.text_a}
            onClick={() => void swap("a")}>
            Use model A text
          </button>
          <button type="button" className="btn btn--small rcard__use rcard__use--b" disabled={busy || !clip.text_b}
            onClick={() => void swap("b")}>
            Use model B text
          </button>
          <p className="field__hint">Punctuation is not re-applied to the swapped text.</p>
        </div>
      )}

      {translated && (
        <div className="rcard__compare rcard__compare--two rcard__compare--translated">
          <section aria-label="English transcript" className="rcard__src">
            <h3>English (Whisper)</h3>
            <p lang="en">{clip.text_en || <span className="muted">Not transcribed yet</span>}</p>
          </section>
          <section aria-label="LLM translation" className="rcard__src">
            <h3>LLM translation</h3>
            <p lang="bn">{clip.text_translated || <span className="muted">Not translated yet</span>}</p>
          </section>
        </div>
      )}
      {clip.reason === "pending_llm" && (
        <p className="rcard__note">
          The LLM was not reachable when this clip was translated. Type the Bangla text yourself, or reject the clip.
        </p>
      )}

      <div className="rcard__actions">
        <button type="button" className="btn btn--ok rcard__approve" disabled={busy} onClick={() => void decide("approve")}
          aria-keyshortcuts="Enter Control+Enter">
          <Icon name="check" size={18} />
          Approve <kbd>Enter</kbd>
        </button>
        <button type="button" className="btn btn--ghost rcard__reject" disabled={busy} onClick={() => void decide("reject")}
          aria-keyshortcuts="R">
          <Icon name="x" size={18} />
          Reject <kbd>R</kbd>
        </button>
        <span className="rcard__nav">
          <button type="button" className="btn btn--ghost btn--small" onClick={onPrev} aria-keyshortcuts="K">
            <Icon name="chevronLeft" size={16} />
            Previous <kbd>K</kbd>
          </button>
          <button type="button" className="btn btn--ghost btn--small" onClick={onNext} aria-keyshortcuts="J">
            Next <kbd>J</kbd>
            <Icon name="chevronRight" size={16} />
          </button>
        </span>
      </div>
      <p className="rcard__hint muted">
        <kbd>Space</kbd> plays the clip. In the text box, <kbd>Ctrl</kbd>+<kbd>Enter</kbd> approves. Edits save on
        their own.
      </p>
    </article>
  );
}
