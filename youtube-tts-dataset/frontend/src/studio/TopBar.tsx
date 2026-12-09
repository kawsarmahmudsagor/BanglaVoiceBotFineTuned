import { useEffect, useRef, useState, type FormEvent, type RefObject } from "react";
import { ApiError, getVoices } from "../api";
import { Icon } from "../components/Icon";
import { SystemLoad } from "../components/SystemLoad";
import type { DatasetKind, DatasetSummary, TtsModel, Voice } from "../types";
import { THEME_ICON, useTheme } from "../useTheme";

/** Open/close state for a popover that closes on Escape (returning focus to its button) or an outside press. */
function usePopover(): [boolean, (v: boolean | ((o: boolean) => boolean)) => void, RefObject<HTMLDivElement>, RefObject<HTMLButtonElement>] {
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!wrap.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      button.current?.focus();
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);
  return [open, setOpen, wrap, button];
}

/** Overflow menu: theme toggle and the way back to the dashboard. */
function StudioMenu() {
  const [open, setOpen, wrap, button] = usePopover();
  const [theme, cycleTheme] = useTheme();
  return (
    <div className="menu-wrap" ref={wrap}>
      <button ref={button} type="button" className="btn btn--ghost btn--icon" aria-label="More" aria-haspopup="true"
        aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        <Icon name="more" />
      </button>
      {open && (
        <div className="menu" role="group" aria-label="More">
          <button type="button" className="menu__item" onClick={cycleTheme} aria-label={`Theme: ${theme}. Change theme`}>
            <Icon name={THEME_ICON[theme]} />
            Theme: {theme}
          </button>
          <a className="menu__item" href="/">
            <Icon name="list" />
            Dashboard
          </a>
        </div>
      )}
    </div>
  );
}

export interface NewDatasetBody {
  name: string;
  speaker: string;
  kind: DatasetKind;
  voice_id?: string;
  voice_name?: string;
  tts_model?: TtsModel;
}

const TTS_MODELS: TtsModel[] = ["eleven_v3", "eleven_v4", "eleven_v4_turbo"];
const TTS_MODEL_LABEL: Record<TtsModel, string> = { eleven_v3: "Eleven v3", eleven_v4: "Eleven v4", eleven_v4_turbo: "Eleven v4 Turbo" };
const KEY_HINT = "Set ELEVENLABS_TTS_KEY in youtube-tts-dataset/.env and restart.";
const KEY_REJECTED = "ElevenLabs rejected the key. Check ELEVENLABS_TTS_KEY in youtube-tts-dataset/.env and restart.";

/** "New dataset" popover: name, speaker and the source (YouTube/local video, or an ElevenLabs cloned voice and model).
 * The create call throws to show its error here. */
function NewDataset({ onCreate }: { onCreate: (body: NewDatasetBody) => Promise<void> }) {
  const [open, setOpen, wrap, button] = usePopover();
  const [name, setName] = useState("");
  const [speaker, setSpeaker] = useState("");
  const [kind, setKind] = useState<DatasetKind>("youtube");
  const [voices, setVoices] = useState<Voice[] | null>(null);
  const [voiceId, setVoiceId] = useState("");
  const [model, setModel] = useState<TtsModel>("eleven_v3");
  const [voicesError, setVoicesError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const first = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) first.current?.focus();
    else setError(null);
  }, [open]);

  // The voice list is fetched when the popover is open on ElevenLabs (again on every open: the key may have been fixed).
  useEffect(() => {
    if (!open || kind !== "elevenlabs") return;
    let live = true;
    setVoices(null);
    setVoicesError(null);
    void (async () => {
      try {
        const list = await getVoices();
        if (!live) return;
        setVoices(list);
        setVoiceId((cur) => (list.some((v) => v.id === cur) ? cur : (list[0]?.id ?? "")));
      } catch (e) {
        if (!live) return;
        const keyProblem = e instanceof ApiError && e.status === 400;
        const rejected = keyProblem && (e.body as { detail?: { error?: unknown } } | null)?.detail?.error === "tts_key_rejected";
        setVoicesError(rejected ? KEY_REJECTED : keyProblem ? KEY_HINT : e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      live = false;
    };
  }, [open, kind]);

  const voice = voices?.find((v) => v.id === voiceId);
  const ready = name.trim() !== "" && (kind === "youtube" || (voice !== undefined && voicesError === null));

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const body: NewDatasetBody = { name: name.trim(), speaker: speaker.trim(), kind };
      if (kind === "elevenlabs" && voice) Object.assign(body, { voice_id: voice.id, voice_name: voice.name, tts_model: model });
      await onCreate(body);
      setName("");
      setSpeaker("");
      setOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="menu-wrap" ref={wrap}>
      <button ref={button} type="button" className="btn btn--ghost topbar-btn" aria-haspopup="dialog" aria-expanded={open}
        aria-label="New dataset" onClick={() => setOpen((o) => !o)}>
        <Icon name="plus" />
        <span className="topbar-btn__text">New dataset</span>
      </button>
      {open && (
        <form className="menu popover" role="dialog" aria-label="New dataset" onSubmit={(e) => void submit(e)}>
          <label className="field">
            Name
            <input ref={first} className="input" value={name} onChange={(e) => setName(e.target.value)} />
          </label>
          <label className="field">
            Speaker
            <input className="input" value={speaker} onChange={(e) => setSpeaker(e.target.value)} />
            <span className="field__hint">Optional. Used to label the voice in the export.</span>
          </label>
          <fieldset className="field">
            <legend>Source</legend>
            <label>
              <input type="radio" name="dataset-kind" checked={kind === "youtube"} onChange={() => setKind("youtube")} />
              {" "}YouTube / local video
            </label>
            <label>
              <input type="radio" name="dataset-kind" checked={kind === "elevenlabs"} onChange={() => setKind("elevenlabs")} />
              {" "}ElevenLabs voice
            </label>
          </fieldset>
          {kind === "elevenlabs" && (
            <>
              <label className="field">
                Voice
                <select className="select" value={voiceId} disabled={voices === null || voices.length === 0}
                  onChange={(e) => setVoiceId(e.target.value)}>
                  {voices === null && <option value="">{voicesError ? "No voices" : "Loading voices"}</option>}
                  {voices?.length === 0 && <option value="">No voices in this account</option>}
                  {voices?.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                Model
                <select className="select" value={model} onChange={(e) => setModel(e.target.value as TtsModel)}>
                  {TTS_MODELS.map((m) => (
                    <option key={m} value={m}>
                      {TTS_MODEL_LABEL[m]}
                    </option>
                  ))}
                </select>
              </label>
              {voicesError && (
                <p className="notice notice--error" role="alert">
                  {voicesError}
                </p>
              )}
            </>
          )}
          {error && (
            <p className="notice notice--error" role="alert">
              {error}
            </p>
          )}
          <div className="popover__actions">
            <button type="button" className="btn btn--ghost" onClick={() => setOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn btn--primary" disabled={busy || !ready}>
              Create dataset
            </button>
          </div>
        </form>
      )}
    </div>
  );
}

interface Props {
  datasets: DatasetSummary[];
  datasetId: string | null;
  onSelectDataset: (id: string | null) => void;
  onCreateDataset: (body: NewDatasetBody) => Promise<void>;
  /** Opens the Export step; disabled when the dataset has no done video. */
  onExport: () => void;
  canExport: boolean;
  /** The video rail is a drawer below 900px; this button toggles it. */
  railOpen: boolean;
  /** The rail is out of the layout (Prepare onward): the toggle shows at every width, labelled. */
  railCollapsed?: boolean;
  onToggleRail: () => void;
}

export function TopBar({ datasets, datasetId, onSelectDataset, onCreateDataset, onExport, canExport, railOpen, railCollapsed = false, onToggleRail }: Props) {
  return (
    <header className="studio-top">
      <button type="button" className={railCollapsed ? "btn btn--ghost topbar-btn rail-toggle" : "btn btn--ghost btn--icon rail-toggle"}
        aria-label="Videos" aria-expanded={railOpen} aria-controls="studio-rail" onClick={onToggleRail}>
        <Icon name="menu" />
        {railCollapsed && <span className="topbar-btn__text">Videos</span>}
      </button>
      <span className="studio-top__brand">
        <span className="nav__mark" aria-hidden="true">
          <Icon name="waveform" size={18} />
        </span>
        <span className="studio-top__name">YTDS Studio</span>
      </span>
      <span className="studio-top__sep" aria-hidden="true" />
      <label className="studio-top__dataset">
        <span className="visually-hidden">Dataset</span>
        <select className="select" value={datasetId ?? ""} onChange={(e) => onSelectDataset(e.target.value || null)}>
          {datasets.length === 0 && <option value="">No datasets yet</option>}
          {datasets.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name}
            </option>
          ))}
        </select>
      </label>
      <NewDataset onCreate={onCreateDataset} />
      <div className="studio-top__end">
        <SystemLoad />
        <button type="button" className="btn topbar-btn" disabled={!canExport} onClick={onExport} aria-label="Export dataset"
          title={canExport ? undefined : "Finish preparing a video first"}>
          <Icon name="download" />
          <span className="topbar-btn__text">Export dataset</span>
        </button>
        <StudioMenu />
      </div>
    </header>
  );
}
