import { useEffect, useState } from "react";
import { Icon, type IconName } from "./components/Icon";
import { Jobs } from "./pages/Jobs";
import { Review } from "./pages/Review";
import { DatasetPage } from "./pages/Dataset";
import { Settings } from "./pages/Settings";
import { useDatasets } from "./useDatasets";
import { THEME_ICON, useTheme } from "./useTheme";

// Hash routes: the backend serves dist with StaticFiles(html=True), which 404s on deep paths.
const PAGES = [
  { path: "jobs", label: "Jobs", icon: "list", blurb: "Add YouTube videos and follow every video through the pipeline." },
  { path: "review", label: "Review", icon: "listChecks", blurb: "Check flagged clips across the whole dataset." },
  { path: "dataset", label: "Dataset", icon: "database", blurb: "What the dataset holds, how it splits, and the export." },
  { path: "settings", label: "Settings", icon: "settings", blurb: "Quality thresholds, models, the LLM and YouTube cookies." },
] as const satisfies readonly { path: string; label: string; icon: IconName; blurb: string }[];
type PagePath = (typeof PAGES)[number]["path"];

export function currentPage(): PagePath {
  const p = window.location.hash.replace(/^#\/?/, "");
  return PAGES.find((x) => x.path === p)?.path ?? "jobs";
}

/** Old bookmarks pointed at the Studio hash page; it now lives at /studio. Returns true when it redirected. */
export function redirectLegacyStudioHash(loc: Pick<Location, "hash" | "replace"> = window.location): boolean {
  if (loc.hash.replace(/^#\/?/, "").replace(/\/+$/, "") !== "studio") return false;
  loc.replace("/studio");
  return true;
}

function useHashPage(): PagePath {
  const [page, setPage] = useState<PagePath>(currentPage);
  useEffect(() => {
    redirectLegacyStudioHash();
    const on = () => {
      if (!redirectLegacyStudioHash()) setPage(currentPage());
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return page;
}

export function App() {
  const page = useHashPage();
  const [theme, cycleTheme] = useTheme();
  const { datasets, dataset, selectDataset, reloadDatasets, onDatasetCreated, loadError } = useDatasets();
  const current = PAGES.find((p) => p.path === page)!;

  return (
    <div className="shell">
      <nav className="nav" aria-label="Main">
        <div className="nav__brand">
          <span className="nav__mark" aria-hidden="true">
            <Icon name="waveform" size={18} />
          </span>
          <span>
            YTDS
            <small lang="bn">ইউটিউব থেকে বাংলা ভয়েস</small>
          </span>
        </div>
        <div className="nav__links">
          {PAGES.map((p) => (
            <a key={p.path} className="nav__link" href={`#/${p.path}`} aria-current={p.path === page ? "page" : undefined}>
              <Icon name={p.icon} />
              <span>{p.label}</span>
            </a>
          ))}
          <a className="nav__link nav__link--studio" href="/studio">
            <Icon name="external" />
            <span>Open Studio</span>
          </a>
        </div>
        <div className="nav__foot">
          <button type="button" className="btn btn--ghost btn--small" onClick={cycleTheme} aria-label={`Theme: ${theme}. Change theme`}>
            <Icon name={THEME_ICON[theme]} size={16} />
            Theme: {theme}
          </button>
        </div>
      </nav>
      <main className="main">
        <header className="topbar">
          <div className="topbar__title">
            <h1>{current.label}</h1>
            <p>{current.blurb}</p>
          </div>
          <label className="field topbar__picker">
            <span className="topbar__picker-label">
              <Icon name="database" size={16} />
              Dataset
            </span>
            <select
              className="select"
              value={dataset?.id ?? ""}
              onChange={(e) => selectDataset(e.target.value || null)}
            >
              {datasets.length === 0 && <option value="">No datasets yet</option>}
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.videos} videos)
                </option>
              ))}
            </select>
          </label>
        </header>
        {loadError && (
          <div className="banner" role="alert">
            <Icon name="alert" />
            <p>Could not reach the backend: {loadError}</p>
            <button type="button" className="btn btn--small" onClick={() => void reloadDatasets()}>
              Try again
            </button>
          </div>
        )}
        {page === "jobs" && <Jobs dataset={dataset} onDatasetCreated={onDatasetCreated} onVideosChanged={reloadDatasets} />}
        {page === "review" && <Review dataset={dataset} />}
        {page === "dataset" && <DatasetPage dataset={dataset} />}
        {page === "settings" && <Settings dataset={dataset} onDatasetChanged={() => void reloadDatasets()} />}
      </main>
    </div>
  );
}
