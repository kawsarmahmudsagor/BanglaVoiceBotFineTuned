import type { CatalogEntry, TtsRef } from "./protocol";

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let detail = `HTTP ${r.status}`;
    try { const j = await r.json(); if (j && typeof j.detail === "string") detail = j.detail; } catch { /* keep status */ }
    throw new Error(detail);
  }
  return (await r.json()) as T;
}

/** The reference voices of the TTS model `slug` (empty for a model without them). */
export async function fetchTtsRefs(slug: string, f: typeof fetch = fetch): Promise<TtsRef[]> {
  return json<TtsRef[]>(await f(`/api/tts/refs?slug=${encodeURIComponent(slug)}`));
}

/** Rescans the training runs for new models; resolves the whole new catalog. */
export async function rescanCatalog(f: typeof fetch = fetch): Promise<CatalogEntry[]> {
  return json<CatalogEntry[]>(await f("/api/catalog/rescan", { method: "POST" }));
}

export const NFE_MIN = 8;
export const NFE_MAX = 64;
