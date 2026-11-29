import { useEffect, useRef, useState } from "react";
import { Icon } from "../components/Icon";
import { Studio } from "../pages/Studio";
import { useDatasets } from "../useDatasets";
import { THEME_ICON, useTheme } from "../useTheme";

/** Overflow menu: theme toggle and the way back to the dashboard. */
function StudioMenu() {
  const [open, setOpen] = useState(false);
  const [theme, cycleTheme] = useTheme();
  const wrap = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (!wrap.current?.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("pointerdown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className="menu-wrap" ref={wrap}>
      <button type="button" className="btn btn--ghost btn--icon" aria-label="More" aria-haspopup="true"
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

/** The standalone Studio app at /studio. */
export function StudioApp() {
  const { datasets, dataset, selectDataset, reloadDatasets, onDatasetCreated, loadError } = useDatasets();

  return (
    <div className="studio-app">
      <header className="studio-top">
        <span className="studio-top__brand">
          <span className="nav__mark" aria-hidden="true">
            <Icon name="waveform" size={18} />
          </span>
          YTDS Studio
        </span>
        <div className="studio-top__end">
          <StudioMenu />
        </div>
      </header>
      <main className="studio-app__main">
        {loadError && (
          <div className="banner" role="alert">
            <Icon name="alert" />
            <p>Could not reach the backend: {loadError}</p>
            <button type="button" className="btn btn--small" onClick={() => void reloadDatasets()}>
              Try again
            </button>
          </div>
        )}
        <Studio dataset={dataset} datasets={datasets} onSelectDataset={selectDataset} onDatasetCreated={onDatasetCreated} />
      </main>
    </div>
  );
}
