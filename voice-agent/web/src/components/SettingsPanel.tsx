import { useEffect, useState } from "react";
import type { BargeInMode, DiarMode, DiarState, CatalogEntry, Defaults, Reasoning, Role, ServerConfig, Status, TtsRef, WordAlignState } from "../protocol";
import { NFE_MAX, NFE_MIN, nfeCommit } from "../tts";
import type { AppState } from "../state";
import { vramUsed } from "../vram";

interface Props {
  config: ServerConfig | null;
  settings: Defaults | null;
  onChange(patch: Partial<Defaults>): void;
  catalog: CatalogEntry[];
  switching: Role | null;
  status: Status;
  onSelectModel(role: Role, slug: string): void;
  wordAlign: AppState["wordAlign"];
  diarization: AppState["diarization"];
  /** Reference voices of the TTS model in use. */
  ttsRefs?: TtsRef[];
  /** Rescan the training runs for new models. */
  onRescan?(): void;
}

const DIAR_NOTE: Record<DiarState, string> = {
  off: "Answers everyone.",
  loading: "Loading the diarization model…",
  ready: "Answers Speaker 0 only. Clear (while the bot is quiet) makes the next voice Speaker 0.",
  error: "",
};

const ALIGN_NOTE: Record<WordAlignState, string> = {
  off: "Text follows Kokoro's own word timings; other TTS models spread words evenly.",
  loading: "Loading the alignment model (about 1.2 GB on first use)…",
  ready: "Words of every TTS model appear as they are spoken. Uses the GPU after each sentence.",
  error: "",
};

/** A model's dropdown text: its readable label from the server (runs: the MLOps name, then the run id), else
 * the slug with device and VRAM (an older server). */
export const optionLabel = (e: CatalogEntry) => e.label || `${e.slug} · ${e.device} · ${e.vram_mb} MB`;

interface PickerProps {
  id: string;
  title: string;
  value: string;
  options: CatalogEntry[];
  withOff?: boolean;
  disabled: boolean;
  /** Hover text of the dropdown (why it is disabled). */
  hint?: string;
  onPick(slug: string): void;
}

export const LLM_NOT_SWITCHABLE = "LLM switching needs the llamacpp backend with LLAMA_AUTOSTART=true";

const REASONING: { value: Reasoning; label: string }[] = [
  { value: "off", label: "Off (fastest)" }, { value: "low", label: "Low" },
  { value: "medium", label: "Medium" }, { value: "high", label: "High (slowest)" }];

function Picker({ id, title, value, options, withOff, disabled, hint, onPick }: PickerProps) {
  return (
    <div className="field">
      <label htmlFor={id}>{title}</label>
      <select id={id} value={value} disabled={disabled} title={hint} onChange={e => onPick(e.target.value)}>
        {withOff && <option value="off">off</option>}
        {options.map(e => <option key={e.slug} value={e.slug} title={`${e.slug} · ${e.device} · ${e.vram_mb} MB`}>{optionLabel(e)}</option>)}
      </select>
    </div>
  );
}

/** F5 steps: typing keeps a draft, so "4" on the way to "40" is not rejected; Enter or blur commits it. */
export function NfeInput({ value, disabled, onCommit }: { value: number; disabled: boolean; onCommit(v: number): void }) {
  const [draft, setDraft] = useState(String(value));
  useEffect(() => setDraft(String(value)), [value]);
  const commit = (text: string) => {
    const r = nfeCommit(text, value);
    setDraft(r.draft);
    if (r.send !== undefined) onCommit(r.send);
  };
  return (
    <input id="nfe-step" type="number" min={NFE_MIN} max={NFE_MAX} step={1} value={draft} disabled={disabled}
      aria-invalid={nfeCommit(draft, value).send === undefined && draft !== String(value)}
      onChange={e => {
        setDraft(e.target.value);
        // A spinner click is not typing: apply it at once.
        if ((e.nativeEvent as InputEvent).inputType === undefined) commit(e.target.value);
      }}
      onBlur={e => commit(e.target.value)}
      onKeyDown={e => { if (e.key === "Enter") commit(e.currentTarget.value); }} />
  );
}

function ModelPickers({ config, settings, onChange, catalog, switching, status, onSelectModel, ttsRefs, onRescan }:
  Pick<Props, "settings" | "onChange" | "catalog" | "switching" | "status" | "onSelectModel" | "ttsRefs" | "onRescan"> & { config: ServerConfig }) {
  const locked = switching !== null || !(status === "idle" || status === "listening");
  const finals = catalog.filter(e => e.kind === "stt" && e.role === "final");
  const realtimes = catalog.filter(e => e.kind === "stt" && e.role === "realtime");
  const ttss = catalog.filter(e => e.kind === "tts");
  const llms = catalog.filter(e => e.kind === "llm");
  const family = ttss.find(e => e.slug === config.tts)?.family;
  const refs = ttsRefs ?? [];
  const refId = settings?.tts_ref ?? config.defaults.tts_ref ?? refs[0]?.id;
  const refWarning = refs.find(r => r.id === refId)?.warning ?? null;
  // A run that ships its own voices (Chatterbox voices/<speaker>.pt): pick among them, no reference clip.
  const modelVoices = refs.filter(r => r.kind === "model");
  const nfe = settings?.nfe_step ?? config.defaults.nfe_step ?? 32;
  const fast = settings?.f5_fast ?? config.defaults.f5_fast;
  const vram = vramUsed(config, catalog);
  const pct = vram.total ? Math.min(100, Math.round((vram.used / vram.total) * 100)) : 0;
  return (
    <section className="models" aria-label="Models">
      {config.llm !== undefined && (
        <Picker id="llm-model" title="LLM" value={config.llm} options={llms} disabled={locked || !config.llm_switchable}
          hint={config.llm_switchable ? undefined : LLM_NOT_SWITCHABLE} onPick={slug => onSelectModel("llm", slug)} />
      )}
      {config.llm_reasoning && (
        <div className="field">
          <label htmlFor="llm-reasoning">Reasoning</label>
          <select id="llm-reasoning" value={settings?.reasoning ?? config.defaults.reasoning ?? "off"} disabled={!settings}
            title="How long the cloud model thinks before it answers. Off is fastest; higher can answer better but delays the first word."
            onChange={e => onChange({ reasoning: e.target.value as Reasoning })}>
            {REASONING.map(r => <option key={r.value} value={r.value}>{r.label}</option>)}
          </select>
          <p className="hint">Applies from the next reply.</p>
        </div>
      )}
      <Picker id="stt-final" title="Final STT" value={config.stt_final ?? ""} options={finals} disabled={locked}
        onPick={slug => onSelectModel("stt_final", slug)} />
      <Picker id="stt-realtime" title="Realtime STT" value={config.stt_realtime ?? "off"} options={realtimes} withOff
        disabled={locked} onPick={slug => onSelectModel("stt_realtime", slug)} />
      <Picker id="tts-model" title="TTS" value={config.tts ?? ""} options={ttss} disabled={locked}
        onPick={slug => onSelectModel("tts", slug)} />
      {modelVoices.length > 0 && (
        <div className="field">
          <label htmlFor="tts-voice">Voice</label>
          <select id="tts-voice" value={refId} disabled={!settings || locked}
            onChange={e => onChange({ tts_ref: e.target.value })}>
            {modelVoices.map(r => <option key={r.id} value={r.id}>{r.label.replace(/^Model voice · /, "")}</option>)}
          </select>
        </div>
      )}
      {refs.length > 0 && modelVoices.length === 0 && (
        <div className="field">
          <label htmlFor="tts-ref">Reference voice</label>
          <select id="tts-ref" value={refId} disabled={!settings || locked}
            onChange={e => onChange({ tts_ref: e.target.value })}>
            {refs.map(r => <option key={r.id} value={r.id}>{r.warning ? `⚠ ${r.label}` : r.label}</option>)}
          </select>
          {refWarning && <p className="ref-warning" role="alert">{refWarning}</p>}
        </div>
      )}
      {family === "f5" && (
        <div className="field">
          <label htmlFor="nfe-step">F5 steps</label>
          <NfeInput value={nfe} disabled={!settings} onCommit={v => onChange({ nfe_step: v })} />
        </div>
      )}
      {family === "f5" && fast !== undefined && fast !== null && (
        <div className="field">
          <label className="check" title="On: bf16 + torch.compile (~2x faster per sentence). Off: fp32 eager, the old path. Applies from the next sentence.">
            <input id="f5-fast" type="checkbox" checked={fast} disabled={!settings}
              onChange={e => onChange({ f5_fast: e.target.checked })} />
            <span>F5 fast (bf16 + compile)</span>
          </label>
          <p className="hint">Old setup: off + 32 steps. New: on + 16 steps.</p>
        </div>
      )}
      {onRescan && (
        <div className="field">
          <button type="button" id="rescan" disabled={locked} onClick={onRescan}>Rescan runs</button>
        </div>
      )}
      <div className="field">
        <div className="field-head">
          <span className="field-label">VRAM (estimate)</span>
          <span className="field-value">{vram.used} / {vram.total} MB</span>
        </div>
        <div className={`meter${vram.over ? " meter-over" : ""}`} role="meter" aria-valuemin={0}
          aria-valuemax={vram.total} aria-valuenow={vram.used} aria-label="Estimated GPU memory">
          <div className="meter-fill" style={{ width: `${pct}%` }} />
        </div>
      </div>
    </section>
  );
}

interface SliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  disabled: boolean;
  onChange(v: number): void;
}

function Slider({ label, value, min, max, step, disabled, onChange }: SliderProps) {
  const id = `s-${label.replace(/\s+/g, "-").toLowerCase()}`;
  return (
    <div className="field">
      <div className="field-head">
        <label htmlFor={id}>{label}</label>
        <span className="field-value">{value}</span>
      </div>
      <input id={id} type="range" min={min} max={max} step={step} value={value} disabled={disabled}
        onChange={e => onChange(Number(e.target.value))} />
    </div>
  );
}

export function SettingsPanel({ config, settings, onChange, catalog, switching, status, onSelectModel, wordAlign, diarization,
  ttsRefs, onRescan }: Props) {
  const disabled = !settings;
  const noAlign = config?.unsupported?.word_align;
  const noWords = config?.unsupported?.barge_in_words;
  return (
    <aside className="sidebar">
      <h1 className="brand">Voice Playground</h1>

      <section className="badges" aria-label="Server configuration">
        <span className="badge" title="LLM backend (LLM_BACKEND)">{config?.llm_backend ?? "…"}</span>
        <span className="badge" title="Audio mode (AUDIO_IO)">{config ? `${config.audio_io} audio` : "…"}</span>
        <span className="badge badge-model" title="Model">{config?.model_label ?? "connecting…"}</span>
      </section>

      {config && config.stt_final !== undefined && catalog.length > 0 && (
        <ModelPickers config={config} settings={settings} onChange={onChange} catalog={catalog} switching={switching}
          status={status} onSelectModel={onSelectModel} ttsRefs={ttsRefs} onRescan={onRescan} />
      )}

      <Slider label="Temperature" value={settings?.temperature ?? 0} min={0} max={2} step={0.05} disabled={disabled}
        onChange={v => onChange({ temperature: v })} />
      <Slider label="Top P" value={settings?.top_p ?? 0} min={0} max={1} step={0.05} disabled={disabled}
        onChange={v => onChange({ top_p: v })} />
      <Slider label="Max tokens" value={settings?.max_tokens ?? 32} min={32} max={1024} step={16} disabled={disabled}
        onChange={v => onChange({ max_tokens: v })} />

      {/* The engine's own voices (Kokoro, Piper...); a worker model has only "default", so there is nothing to pick. */}
      {!(config?.voices?.length === 1 && config.voices[0] === "default") && (
        <div className="field">
          <label htmlFor="voice">Voice</label>
          <select id="voice" value={settings?.voice ?? ""} disabled={disabled}
            onChange={e => onChange({ voice: e.target.value })}>
            {(config?.voices ?? []).map(v => <option key={v} value={v}>{v}</option>)}
          </select>
        </div>
      )}

      {config?.defaults.tools !== undefined && (
        <div className="field">
          <label className="check" title="Send the seller LLM's 12 trained tools; a mock shop (voicebot/shop/mock_shop.json) answers them">
            <input id="tools" type="checkbox" checked={!!settings?.tools}
              disabled={disabled || !config.tools_available}
              onChange={e => onChange({ tools: e.target.checked })} />
            <span>Tool calling (mock shop)</span>
          </label>
          <p className="hint">{config.tools_available
            ? "For the fine-tuned seller LLM; use the trained seller prompt (System prompt tab). RAG still applies."
            : "This server has no mock shop loaded."}</p>
        </div>
      )}

      {config?.defaults.jev !== undefined && (
        <div className="field">
          <label className="check" title="Jev, a small model, starts clear lookups early; a lightweight model writes a short line heard meanwhile">
            <input id="jev" type="checkbox" checked={!!settings?.jev}
              disabled={disabled || !config.jev_available}
              onChange={e => onChange({ jev: e.target.checked })} />
            <span>Jev pipeline (early lookups)</span>
          </label>
          <p className="hint">{!config.jev_available
            ? "Needs OPENROUTER_API_KEY and the mock shop on the server."
            : settings?.tools ? "Uses OpenRouter for each message." : "Works while tool calling is on. Uses OpenRouter for each message."}</p>
        </div>
      )}

      {config?.defaults.quick_replies !== undefined && (
        <div className="field">
          <label className="check" title="A short line such as “একটু দেখছি” before the answer, while a lookup runs">
            <input id="quick-replies" type="checkbox" checked={settings?.quick_replies ?? config.defaults.quick_replies}
              disabled={disabled || !config.jev_available}
              onChange={e => onChange({ quick_replies: e.target.checked })} />
            <span>Quick replies</span>
          </label>
          <p className="hint">{settings?.jev
            ? "Off: the bot stays silent until its answer is ready; early lookups stay on."
            : "Spoken only while the Jev pipeline is on."}</p>
        </div>
      )}

      {config?.defaults.word_align !== undefined && (
        <div className="field">
          <label className="check" title={noAlign ?? "Forced word alignment for TTS models without word timings (Piper, Qwen, Inflect, Coqui)"}>
            <input type="checkbox" checked={wordAlign.state === "ready" || wordAlign.state === "loading"}
              disabled={disabled || !!noAlign || wordAlign.state === "loading"}
              onChange={e => onChange({ word_align: e.target.checked })} />
            <span>Exact word timing</span>
          </label>
          {wordAlign.state === "error"
            ? <p className="field-error" role="alert">{wordAlign.message}</p>
            : <p className="hint">{ALIGN_NOTE[wordAlign.state]}</p>}
        </div>
      )}

      {config?.defaults.barge_in_mode !== undefined && (
        <>
          <div className="field">
            <label htmlFor="barge-in">Barge-in</label>
            <select id="barge-in" value={settings?.barge_in_mode ?? config.defaults.barge_in_mode} disabled={disabled}
              onChange={e => onChange({ barge_in_mode: e.target.value as BargeInMode })}>
              <option value="off">Off</option>
              <option value="onset">Voice onset</option>
              <option value="words" disabled={config.barge_words_available !== true || !!noWords} title={noWords}>First words</option>
            </select>
          </div>
          <Slider label="Min speech (ms)" value={settings?.barge_in_min_ms ?? config.defaults.barge_in_min_ms ?? 0}
            min={0} max={1000} step={50}
            disabled={disabled || (settings?.barge_in_mode ?? config.defaults.barge_in_mode) === "off"}
            onChange={v => onChange({ barge_in_min_ms: v })} />
          <p className="hint">Speak over the bot to stop it. Use headphones for clean measurements.
            A short noise can cancel "Voice onset" only when Min speech is above about 650 ms; below that,
            the latency report counts such false fires afterwards.</p>
        </>
      )}

      {config?.defaults.diarization !== undefined && (
        <>
          <div className="field">
            <label className="check" title="Answer only the first speaker heard (Speaker 0)">
              <input type="checkbox" checked={diarization.state === "ready" || diarization.state === "loading"}
                disabled={disabled || !config.diarization_available || diarization.state === "loading"}
                onChange={e => onChange({ diarization: e.target.checked })} />
              <span>Speaker diarization</span>
            </label>
            {diarization.state === "error"
              ? <p className="field-error" role="alert">{diarization.message}</p>
              : <p className="hint">{DIAR_NOTE[diarization.state]}</p>}
          </div>
          <div className="field">
            <label htmlFor="diar-mode">Diarization latency</label>
            <select id="diar-mode" value={settings?.diar_mode ?? config.defaults.diar_mode ?? "ultra_low_latency"}
              disabled={disabled || !config.diarization_available}
              onChange={e => onChange({ diar_mode: e.target.value as DiarMode })}>
              <option value="ultra_low_latency">0.32 s</option>
              <option value="very_low_latency">0.64 s</option>
              <option value="low_latency">1.04 s</option>
            </select>
          </div>
          <Slider label="Max wait (ms)" value={settings?.diar_wait_ms ?? config.defaults.diar_wait_ms ?? 0}
            min={0} max={2000} step={50} disabled={disabled || !config.diarization_available}
            onChange={v => onChange({ diar_wait_ms: v })} />
        </>
      )}

      <p className="hint">Backend and audio mode are set in <code>.env</code> and apply on restart. Models switch while idle.</p>
    </aside>
  );
}
