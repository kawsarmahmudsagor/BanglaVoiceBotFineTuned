import type { CatalogEntry, ServerConfig } from "./protocol";

/** GPU memory of the LLM (its catalog entry when the server has an llm role, else llm_vram_mb) plus the selected final, realtime (unless off) and TTS models (spec §4.8). */
export function vramUsed(cfg: ServerConfig, catalog: CatalogEntry[]): { used: number; total: number; over: boolean } {
  const mb = (slug: string | undefined) => (slug && slug !== "off" ? catalog.find(e => e.slug === slug)?.vram_mb ?? 0 : 0);
  const llm = cfg.llm ? catalog.find(e => e.slug === cfg.llm)?.vram_mb : undefined;
  const used = (llm ?? cfg.llm_vram_mb ?? 0) + mb(cfg.stt_final) + mb(cfg.stt_realtime) + mb(cfg.tts);
  const total = cfg.gpu_total_mb ?? 0;
  return { used, total, over: used > total };
}
