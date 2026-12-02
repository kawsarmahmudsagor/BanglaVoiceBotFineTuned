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

/** What committing the F5 steps draft does: send a valid integer (and show it), else send nothing and revert to `current`. */
export function nfeCommit(draft: string, current: number): { send?: number; draft: string } {
  const v = Number(draft);
  if (draft.trim() !== "" && Number.isInteger(v) && v >= NFE_MIN && v <= NFE_MAX) return v === current ? { draft: String(v) } : { send: v, draft: String(v) };
  return { draft: String(current) };
}

/** Rescans the runs, then reloads the reference voices of `slug` (new runs add clips to a base model's list). */
export async function rescanWithRefs(slug: string | undefined, f: typeof fetch = fetch): Promise<{ entries: CatalogEntry[]; refs: TtsRef[] | null; refsError?: Error }> {
  const entries = await rescanCatalog(f);   // a failed rescan throws
  if (!slug) return { entries, refs: null };
  // The catalog is already new: a refs failure must not hide it.
  try { return { entries, refs: await fetchTtsRefs(slug, f) }; }
  catch (err) { return { entries, refs: null, refsError: err instanceof Error ? err : new Error(String(err)) }; }
}
