import { useEffect, useState, type CSSProperties } from "react";
import { Icon } from "../components/Icon";
import { formatDuration } from "../components/ProgressRow";
import type { TtsBatch, VideoState } from "../types";
import {
  PROGRESS_STEPS,
  type ProgressStep,
  gpuTenant,
  subLabel,
  visibleStages,
  overallPercent,
  stageFraction,
  stageMeasure,
  stepFraction,
  stepState,
  type StepState,
} from "./progressModel";

interface Props {
  video: VideoState;
  onRetry: () => void;
  onStop: () => void;
  busy?: boolean;
  /** The steps to draw (default: the YouTube pipeline). */
  steps?: ProgressStep[];
  /** An ElevenLabs batch's facts: line counts, credits and why it paused. */
  tts?: TtsBatch | null;
  /** Resumes a paused batch, with the credit cap only when the user changed it to a positive number. */
  onResume?: (cap?: number) => void;
  /** Ends a paused batch with the lines generated so far (they go on to prepare, check and review). */
  onFinish?: () => void;
}

const MAX_TICKS = 120;

const HEADLINE: Record<string, string> = {
  queued: "Waiting to start",
  running: "Preparing the dataset",
  failed: "Preparation failed",
  skipped: "Stopped",
  paused: "Paused",
  done: "Dataset ready",
};

const PAUSE_TEXT: Record<string, string> = {
  cap: "Credit cap reached.",
  credits: "Out of ElevenLabs credits.",
  key: "Key rejected: check ELEVENLABS_TTS_KEY.",
};

const STATE_TEXT: Record<StepState, string> = {
  done: "Done",
  active: "",
  failed: "Failed",
  stopped: "Stopped",
  waiting: "",
};

/** Kept / dropped ticks, scaled down to at most MAX_TICKS in total. */
function clipTicks(kept: number, dropped: number): { kept: number; dropped: number } {
  const total = kept + dropped;
  if (total <= MAX_TICKS) return { kept, dropped };
  const k = Math.round((kept / total) * MAX_TICKS);
  return { kept: k, dropped: MAX_TICKS - k };
}

/** The Generate sub-bar text: lines done of total, and the credits used of the cap. */
function generateMeasure(v: VideoState, tts: TtsBatch, credits: number): string {
  const p = v.progress.generate;
  const lines = `${p?.done ?? tts.lines.done} / ${p?.total ?? tts.lines.total} lines`;
  return `${lines} · ${credits}${tts.credit_cap != null ? ` / ${tts.credit_cap}` : ""} credits`;
}

function Ring({ pct, tone }: { pct: number; tone: string }) {
  return (
    <div
      className={`ring ring--${tone}`}
      role="progressbar"
      aria-label="Overall progress"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct}
      aria-valuetext={`${pct}%`}
    >
      <svg viewBox="0 0 120 120" aria-hidden="true" focusable="false">
        <circle className="ring__track" cx="60" cy="60" r="52" pathLength={100} />
        <circle
          className="ring__arc"
          cx="60"
          cy="60"
          r="52"
          pathLength={100}
          strokeDasharray="100 100"
          style={{ strokeDashoffset: 100 - pct }}
        />
      </svg>
      <span className="ring__value num">
        {pct}
        <span className="ring__unit">%</span>
      </span>
    </div>
  );
}

/** The Prepare step: overall ring, live stats, the six-step pipeline and the clip strip. */
export function PrepareProgress({ video: shown, onRetry, onStop, busy = false, steps = PROGRESS_STEPS, tts = null, onResume, onFinish }: Props) {
  // live Generate progress is fresher while the batch runs; once it stops, the batch's stored counts are the truth
  const live = shown.status === "running" || shown.status === "queued";
  const liveGen = live ? shown.progress.generate : undefined;
  const v: VideoState =
    tts && tts.lines.total > 0 && !liveGen
      ? { ...shown, progress: { ...shown.progress, generate: { done: tts.lines.done, total: tts.lines.total } } }
      : shown;
  const credits = liveGen?.chars_used ?? tts?.chars_used ?? 0;
  const gen = v.progress.generate;
  const [capText, setCapText] = useState(String(tts?.credit_cap ?? ""));
  useEffect(() => setCapText(String(tts?.credit_cap ?? "")), [tts?.credit_cap]);
  const pct = overallPercent(v, steps);
  const tenant = v.status === "running" ? gpuTenant(v.currentStage, v) : null;
  const pieces = v.progress.transcribe_a?.total || v.progress.transcribe_b?.total || null;
  const eta = v.status === "running" && v.eta_s != null ? formatDuration(v.eta_s) : null;
  const tone =
    v.status === "failed" ? "failed" : v.status === "skipped" || v.status === "paused" ? "stopped" : pct === 100 ? "done" : "active";
  const states = steps.map((st) => stepState(v, st.key, steps));
  const errorInStep = v.status === "failed" && states.includes("failed");
  const ticks = clipTicks(v.kept, v.dropped);
  const gpuModel = v.currentStage === "transcribe_a" ? " prep__gpu--a" : v.currentStage === "transcribe_b" ? " prep__gpu--b" : "";

  return (
    <section className={`prep prep--${tone}`} aria-label="Preparation progress">
      <div className="prep__hero">
        <Ring pct={pct} tone={tone} />
        <div className="prep__summary">
          <h3 className="prep__headline">{HEADLINE[v.status] ?? "Preparing the dataset"}</h3>
          {tenant && (
            <p className={`prep__gpu${gpuModel}`}>
              <Icon name="cpu" size={16} />
              <span className="muted">On GPU</span>
              <span className="prep__tenant">{tenant}</span>
            </p>
          )}
          {v.status === "skipped" && (
            <p className="prep__hint muted">Resume continues from the last finished step.</p>
          )}
          <dl className="prep__stats" data-testid="prepare-stats">
            {tts ? (
              <>
                <div>
                  <dt>Lines</dt>
                  <dd className="num">{gen?.done ?? tts.lines.done}/{gen?.total ?? tts.lines.total}</dd>
                </div>
                <div>
                  <dt>Failed</dt>
                  <dd className="num">{tts.lines.failed}</dd>
                </div>
                <div>
                  <dt>Credits</dt>
                  <dd className="num">{credits}</dd>
                </div>
              </>
            ) : (
              <>
                <div>
                  <dt>Pieces</dt>
                  <dd className="num">{pieces ?? "–"}</dd>
                </div>
                <div className="prep__stat--kept">
                  <dt>Kept</dt>
                  <dd className="num">{v.kept}</dd>
                </div>
                <div>
                  <dt>Dropped</dt>
                  <dd className="num">{v.dropped}</dd>
                </div>
              </>
            )}
            <div>
              <dt>Time left</dt>
              <dd className="num">{eta ?? "–"}</dd>
            </div>
          </dl>
        </div>
      </div>

      {v.status === "failed" && !errorInStep && (
        <p className="notice notice--error" role="alert">
          {v.error || "Processing failed."}
        </p>
      )}

      <ol className="pipeline">
        {steps.map((st, i) => {
          const state = states[i];
          const current = state === "active" || state === "failed" || state === "stopped";
          const frac = stepFraction(v, st.key, steps);
          const style = { "--step-fill": state === "done" ? 1 : current ? frac : 0 } as CSSProperties;
          return (
            <li
              key={st.key}
              className={`pipeline__step pipeline__step--${state}`}
              aria-current={current ? "step" : undefined}
              style={style}
            >
              <span className="pipeline__node" aria-hidden="true">
                {state === "done" && <Icon name="check" size={14} />}
                {state === "failed" && <Icon name="x" size={14} />}
                {state === "stopped" && <Icon name="pause" size={12} />}
              </span>
              <div className="pipeline__body">
                <div className="pipeline__row">
                  <span className="pipeline__label">{st.label}</span>
                  <span className="pipeline__state">
                    {state === "active" ? <span className="num">{Math.round(frac * 100)}%</span> : STATE_TEXT[state]}
                  </span>
                </div>
                {current && (
                  <div className="pipeline__subs">
                    {visibleStages(v, st.key, steps).map((s) => {
                      const sp = Math.round(stageFraction(v, s) * 100);
                      const model = s === "transcribe_a" ? "model-a" : s === "transcribe_b" ? "model-b" : null;
                      const measure = s === "generate" && tts ? generateMeasure(v, tts, credits) : stageMeasure(v, s);
                      return (
                        <div key={s} className={model ? `sub sub--${model}` : "sub"}>
                          <span className="sub__label">{subLabel(v, s)}</span>
                          <div
                            className={`bar${model ? ` bar--${model}` : ""}${state === "failed" && !v.stages[s] ? " bar--failed" : !model && v.stages[s] ? " bar--ok" : ""}`}
                            role="progressbar"
                            aria-label={subLabel(v, s)}
                            aria-valuemin={0}
                            aria-valuemax={100}
                            aria-valuenow={sp}
                            aria-valuetext={measure || `${sp}%`}
                          >
                            <span className="bar__fill" style={{ width: `${sp}%` }} />
                          </div>
                          <span className="sub__measure num">{measure || (s === v.currentStage && v.status === "running" ? "working" : "")}</span>
                        </div>
                      );
                    })}
                  </div>
                )}
                {state === "failed" && (
                  <p className="pipeline__error" role="alert">
                    {v.error || "Processing failed."}
                  </p>
                )}
              </div>
            </li>
          );
        })}
      </ol>

      <footer className="prep__foot">
        {!tts && (
        <div className="clipstrip">
          <span className="clipstrip__label">
            Clips{" "}
            <span className="muted">
              <span className="num">{v.kept}</span> kept, <span className="num">{v.dropped}</span> dropped
            </span>
          </span>
          {ticks.kept + ticks.dropped > 0 ? (
            <div className="clipstrip__ticks" aria-hidden="true">
              {Array.from({ length: ticks.kept }, (_, i) => (
                <span key={`k${i}`} className="clipstrip__tick clipstrip__tick--kept" />
              ))}
              {Array.from({ length: ticks.dropped }, (_, i) => (
                <span key={`d${i}`} className="clipstrip__tick clipstrip__tick--dropped" />
              ))}
            </div>
          ) : (
            <p className="clipstrip__empty muted">Clips show up here once they are built.</p>
          )}
        </div>
        )}
        {v.status === "paused" && tts && (
          <div className="notice prep__paused" role="status">
            <p>{PAUSE_TEXT[tts.pause_reason ?? ""] ?? "The batch is paused."}</p>
            <label className="prep__cap">
              <span>Credit cap</span>
              <input
                type="number"
                className="input num"
                min={1}
                value={capText}
                onChange={(e) => setCapText(e.target.value)}
              />
            </label>
          </div>
        )}
        <div className="prep__actions">
          {live && (
            <button
              type="button"
              className="btn btn--danger"
              disabled={busy}
              onClick={onStop}
              title="Stops the running stage now; Resume continues from the last finished stage"
            >
              <Icon name="stop" />
              Stop
            </button>
          )}
          {v.status === "failed" && (
            <button type="button" className="btn btn--primary" disabled={busy} onClick={onRetry}>
              <Icon name="refresh" />
              Retry
            </button>
          )}
          {v.status === "paused" && (
            <button
              type="button"
              className="btn btn--primary"
              disabled={busy}
              onClick={() => {
                const cap = Math.floor(Number(capText));
                const edited = capText !== String(tts?.credit_cap ?? "");
                onResume?.(edited && cap > 0 ? cap : undefined);
              }}
            >
              <Icon name="play" />
              Resume
            </button>
          )}
          {v.status === "paused" && tts && onFinish && (
            <button
              type="button"
              className="btn"
              disabled={busy}
              onClick={() => {
                const done = tts.lines.done;
                const rest = Math.max(0, tts.lines.total - done - tts.lines.failed);
                const ask = `Stop here and review the ${done} generated lines? The other ${rest} lines won't be generated in this batch.`;
                if (window.confirm(ask)) onFinish();
              }}
            >
              Finish with generated lines
            </button>
          )}
          {v.status === "skipped" && (
            <button type="button" className="btn btn--primary" disabled={busy} onClick={onRetry}>
              <Icon name="play" />
              Resume
            </button>
          )}
        </div>
      </footer>
    </section>
  );
}
