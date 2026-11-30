import { useEffect, useRef, useState, type FormEvent, type RefObject } from "react";
import { Icon } from "../components/Icon";
import { SystemLoad } from "../components/SystemLoad";
import type { DatasetSummary } from "../types";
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

/** "New dataset" popover: name and speaker, the same create call as before (it throws to show its error here). */
function NewDataset({ onCreate }: { onCreate: (name: string, speaker: string) => Promise<void> }) {
  const [open, setOpen, wrap, button] = usePopover();
  const [name, setName] = useState("");
  const [speaker, setSpeaker] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const first = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) first.current?.focus();
    else setError(null);
  }, [open]);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await onCreate(name.trim(), speaker.trim());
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
          {error && (
            <p className="notice notice--error" role="alert">
              {error}
            </p>
          )}
          <div className="popover__actions">
            <button type="button" className="btn btn--ghost" onClick={() => setOpen(false)}>
              Cancel
            </button>
            <button type="submit" className="btn btn--primary" disabled={busy || !name.trim()}>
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
  onCreateDataset: (name: string, speaker: string) => Promise<void>;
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
