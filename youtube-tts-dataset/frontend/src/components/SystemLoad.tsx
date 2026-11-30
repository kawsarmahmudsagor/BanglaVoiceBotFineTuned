import { useEffect, useState } from "react";
import { getSystemLoad } from "../api";
import type { SystemLoad as Load } from "../types";

export const SYSTEM_POLL_MS = 2000;

/** ok / warn / danger by how full a resource is. */
export function loadLevel(pct: number): "ok" | "warn" | "danger" {
  return pct >= 90 ? "danger" : pct >= 70 ? "warn" : "ok";
}

const gb = (n: number) => (n >= 10 ? n.toFixed(0) : n.toFixed(1));

function Meter({ label, pct, value, title }: { label: string; pct: number; value: string; title: string }) {
  const p = Math.max(0, Math.min(100, Math.round(pct)));
  return (
    <span className={`sysload__item sysload__item--${loadLevel(p)}`} role="meter" aria-label={label} aria-valuemin={0}
      aria-valuemax={100} aria-valuenow={p} aria-valuetext={value} title={title}>
      <span className="sysload__label">{label}</span>
      <span className="sysload__bar" aria-hidden="true">
        <span className="sysload__fill" style={{ width: `${p}%` }} />
      </span>
      <span className="sysload__value num">{value}</span>
    </span>
  );
}

/** CPU, RAM and GPU load, polled while the tab is visible. Shows nothing until the first reading arrives. */
export function SystemLoad() {
  const [load, setLoad] = useState<Load | null>(null);
  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      if (document.visibilityState !== "hidden") {
        try {
          const l = await getSystemLoad();
          if (alive) setLoad(l);
        } catch {
          // backend away: keep the last reading; the page shows its own connection error
        }
      }
      if (alive) timer = window.setTimeout(() => void tick(), SYSTEM_POLL_MS);
    };
    void tick();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, []);

  if (!load) return null;
  const ramPct = load.ram_total_gb > 0 ? (load.ram_used_gb / load.ram_total_gb) * 100 : 0;
  return (
    <div className="sysload" aria-label="System load" role="group">
      <Meter label="CPU" pct={load.cpu_pct} value={`${Math.round(load.cpu_pct)}%`} title={`CPU ${load.cpu_pct.toFixed(0)}%`} />
      <Meter label="RAM" pct={ramPct} value={`${gb(load.ram_used_gb)}/${gb(load.ram_total_gb)} GB`}
        title={`RAM ${load.ram_used_gb.toFixed(1)} of ${load.ram_total_gb.toFixed(1)} GB in use`} />
      {load.gpus.map((g, i) => {
        const label = load.gpus.length > 1 ? `GPU ${i}` : "GPU";
        const hasMem = g.mem_used_gb !== null && g.mem_total_gb !== null && g.mem_total_gb > 0;
        const memPct = hasMem ? (g.mem_used_gb! / g.mem_total_gb!) * 100 : 0;
        const temp = g.temp_c !== null ? `, ${g.temp_c.toFixed(0)}°C` : "";
        const mem = hasMem ? `${gb(g.mem_used_gb!)}/${gb(g.mem_total_gb!)} GB` : "n/a";
        return (
          <span key={i} className="sysload__pair">
            <Meter label={label} pct={g.util_pct ?? 0} value={g.util_pct === null ? "n/a" : `${Math.round(g.util_pct)}%`}
              title={`${g.name}: ${g.util_pct ?? "n/a"}% busy${temp}`} />
            <Meter label={load.gpus.length > 1 ? `VRAM ${i}` : "VRAM"} pct={memPct} value={mem}
              title={`${g.name}: ${mem} video memory in use`} />
          </span>
        );
      })}
    </div>
  );
}
