import { describe, it, expect } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { SettingsPanel, NfeInput, optionLabel } from "./SettingsPanel";
import type { Defaults, ServerConfig, CatalogEntry, TtsRef } from "../protocol";
import { reducer, initialState } from "../state";
import type { AppState } from "../state";
import { rescanCatalog, fetchTtsRefs, nfeCommit, rescanWithRefs } from "../tts";
import type { ReactElement } from "react";

const baseDefaults: Defaults = { system_prompt: "", temperature: 0.7, top_p: 0.9, max_tokens: 256, voice: "v", rag_template: "" };
const noop = () => {};

function render(configPatch: Partial<ServerConfig>, defaultsPatch: Partial<Defaults>): string {
  const defaults = { ...baseDefaults, ...defaultsPatch };
  const config: ServerConfig = {
    llm_backend: "llamacpp", audio_io: "browser", model_label: "m", voices: ["v"], output_format: null,
    defaults, ...configPatch,
  };
  return renderToStaticMarkup(
    <SettingsPanel config={config} settings={defaults} onChange={noop} catalog={[]} switching={null}
      status="idle" onSelectModel={noop} wordAlign={{ state: "off" } as never}
      diarization={{ state: "off", message: null }} />);
}

describe("SettingsPanel diarization", () => {
  it("shows the controls and disables them when unavailable", () => {
    const html = render({ diarization_available: false }, { diarization: false, diar_mode: "ultra_low_latency", diar_wait_ms: 600 });
    expect(html).toContain("Speaker diarization"); expect(html).toContain('id="diar-mode"');
    expect(html).toContain("Max wait (ms)"); expect(html).toMatch(/<select id="diar-mode"[^>]*disabled/);
  });
  it("hides the controls for an older server", () => {
    expect(render({}, {})).not.toContain("Speaker diarization");
  });
});

describe("SettingsPanel barge-in", () => {
  it("shows the barge-in controls and disables First words without a realtime model", () => {
    const html = render({ barge_words_available: false }, { barge_in_mode: "onset", barge_in_min_ms: 200 });
    expect(html).toContain('id="barge-in"');
    expect(html).toMatch(/<option value="words" disabled="">First words<\/option>/);
    expect(html).toContain("Min speech (ms)");
  });
  it("hides the barge-in controls for an older server", () => {
    expect(render({}, {})).not.toContain('id="barge-in"');
  });
});

const e = (slug: string, kind: "stt" | "tts", family?: string): CatalogEntry =>
  ({ slug, kind, role: kind === "stt" ? "final" : null, device: "cuda", vram_mb: 100, runtime: "worker", streaming: false, family });
const catalog = [e("w", "stt"), e("f5-run", "tts", "f5"), e("cb-run", "tts", "chatterbox")];
const refs: TtsRef[] = [{ id: "a", label: "Voice A" }, { id: "b", label: "Voice B" }];
const UNSUP = { word_align: "word alignment does not support Bangla script", barge_in_words: "words barge-in needs realtime STT" };

/** The panel's element tree with hookless function components expanded, so handlers can be reached without a DOM. */
function expand(node: unknown): unknown {
  if (Array.isArray(node)) return node.map(expand);
  if (!node || typeof node !== "object" || !("type" in node)) return node;
  const el = node as ReactElement<{ children?: unknown }>;
  if (typeof el.type === "function" && el.type !== NfeInput) return expand((el.type as (p: unknown) => unknown)(el.props));
  return { ...el, props: { ...el.props, children: expand(el.props.children) } };
}
function find(node: unknown, pred: (p: Record<string, unknown>, type: unknown) => boolean): Record<string, any> | null {
  if (Array.isArray(node)) { for (const n of node) { const r = find(n, pred); if (r) return r; } return null; }
  if (!node || typeof node !== "object" || !("props" in node)) return null;
  const el = node as ReactElement<Record<string, unknown>>;
  if (pred(el.props, el.type)) return el.props;
  return find(el.props.children, pred);
}

function panel(tts: string, patch: Partial<ServerConfig>, onChange: (p: Partial<Defaults>) => void, onRescan = noop,
  status: AppState["status"] = "idle", switching: AppState["switching"] = null, ttsRefs: TtsRef[] = refs, ref = "a") {
  const defaults: Defaults = { ...baseDefaults, tts_ref: ref, nfe_step: 32 };
  const config: ServerConfig = { llm_backend: "llamacpp", audio_io: "browser", model_label: "m", voices: ["v"], output_format: null,
    defaults, stt_final: "w", tts, ...patch };
  return SettingsPanel({ config, settings: defaults, onChange, catalog, switching, status, onSelectModel: noop,
    wordAlign: { state: "off", message: null }, diarization: { state: "off", message: null }, ttsRefs, onRescan });
}

describe("SettingsPanel Bangla TTS controls", () => {
  it("lists reference voices for the TTS model and sends tts_ref", () => {
    const sent: Partial<Defaults>[] = [];
    const tree = expand(panel("f5-run", {}, p => sent.push(p)));
    const sel = find(tree, p => p.id === "tts-ref")!;
    expect((sel.children as ReactElement[]).map(o => o.props.children)).toEqual(["Voice A", "Voice B"]);
    expect(sel.value).toBe("a");
    sel.onChange({ target: { value: "b" } });
    expect(sent).toEqual([{ tts_ref: "b" }]);
  });
  it("marks a reference over 12 s and shows its warning while it is selected", () => {
    const long: TtsRef[] = [{ id: "a", label: "Voice A", seconds: 9, warning: null },
      { id: "b", label: "Voice B", seconds: 18.4, warning: "The reference is 18.4 s. Use a 6-12 s clip." }];
    const warning = (ref: string) => find(expand(panel("f5-run", {}, noop, noop, "idle", null, long, ref)),
      p => p.className === "ref-warning");
    const sel = find(expand(panel("f5-run", {}, noop, noop, "idle", null, long, "a")), p => p.id === "tts-ref")!;
    expect((sel.children as ReactElement[]).map(o => o.props.children)).toEqual(["Voice A", "⚠ Voice B"]);
    expect(warning("a")).toBeNull();
    expect(warning("b")!.children).toBe("The reference is 18.4 s. Use a 6-12 s clip.");
  });
  it("disables the reference voice while speaking or switching, like Rescan", () => {
    const sel = (status: AppState["status"], switching: AppState["switching"] = null) =>
      find(expand(panel("f5-run", {}, noop, noop, status, switching)), p => p.id === "tts-ref")!;
    expect(sel("idle").disabled).toBe(false);
    expect(sel("listening").disabled).toBe(false);
    expect(sel("speaking").disabled).toBe(true);
    expect(sel("idle", "tts").disabled).toBe(true);
    expect(find(expand(panel("f5-run", {}, noop, noop, "speaking")), p => p.id === "rescan")!.disabled).toBe(true);
  });
  it("shows F5 steps only for f5 models and commits through nfe_step", () => {
    const isNfe = (_: Record<string, unknown>, type: unknown) => type === NfeInput;
    expect(find(expand(panel("cb-run", {}, noop)), isNfe)).toBeNull();
    const sent: Partial<Defaults>[] = [];
    const inp = find(expand(panel("f5-run", {}, p => sent.push(p))), isNfe)!;
    expect(inp.value).toBe(32);
    inp.onCommit(40);
    expect(sent).toEqual([{ nfe_step: 40 }]);
    expect(renderToStaticMarkup(<NfeInput value={32} disabled={false} onCommit={noop} />)).toMatch(/min="8"[^>]*max="64"|max="64"[^>]*min="8"/);
  });
  it("shows the F5 fast switch only for f5 models and sends f5_fast", () => {
    const isFast = (p: Record<string, unknown>) => p.id === "f5-fast";
    const on = { defaults: { ...baseDefaults, tts_ref: "a", nfe_step: 16, f5_fast: true } };
    expect(find(expand(panel("cb-run", on, noop)), isFast)).toBeNull();
    expect(find(expand(panel("f5-run", {}, noop)), isFast)).toBeNull();   // an older server: no switch
    const sent: Partial<Defaults>[] = [];
    const box = find(expand(panel("f5-run", on, p => sent.push(p))), isFast)!;
    expect(box.checked).toBe(true);
    (box.onChange as (e: unknown) => void)({ target: { checked: false } });
    expect(sent).toEqual([{ f5_fast: false }]);
  });
  it("types 4 then 40 and sends 40 on commit; an out-of-range draft sends nothing and reverts", () => {
    expect(nfeCommit("4", 32)).toEqual({ draft: "32" });
    expect(nfeCommit("40", 32)).toEqual({ send: 40, draft: "40" });
    expect(nfeCommit("65", 32)).toEqual({ draft: "32" });
    expect(nfeCommit("", 32)).toEqual({ draft: "32" });
    expect(nfeCommit("12.5", 32)).toEqual({ draft: "32" });
    expect(nfeCommit("32", 32)).toEqual({ draft: "32" });
  });
  it("reloads the reference voices after a rescan", async () => {
    const calls: string[] = [];
    const f = (async (url: string) => { calls.push(url);
      return { ok: true, json: async () => (url.startsWith("/api/catalog/rescan") ? [e("new-run", "tts", "f5")] : [{ id: "new", label: "New run clip" }]) }; }) as unknown as typeof fetch;
    const r = await rescanWithRefs("f5-run", f);
    expect(calls).toEqual(["/api/catalog/rescan", "/api/tts/refs?slug=f5-run"]);
    expect(r.refs).toEqual([{ id: "new", label: "New run clip" }]);
    expect((await rescanWithRefs(undefined, f)).refs).toBeNull();
  });
  it("keeps the new catalog when the refs fetch fails after a rescan", async () => {
    const f = (async (url: string) => url.startsWith("/api/catalog/rescan")
      ? { ok: true, json: async () => [e("new-run", "tts", "f5")] }
      : { ok: false, status: 500, json: async () => ({}) }) as unknown as typeof fetch;
    const r = await rescanWithRefs("f5-run", f);
    expect(r.entries.map(x => x.slug)).toEqual(["new-run"]);
    expect(r.refs).toBeNull();
    expect(r.refsError?.message).toBe("HTTP 500");
    const bad = (async () => ({ ok: false, status: 500, json: async () => ({}) })) as unknown as typeof fetch;
    await expect(rescanWithRefs("f5-run", bad)).rejects.toThrow("HTTP 500");
  });
  it("rescan replaces the model lists", async () => {
    let clicked = 0;
    find(expand(panel("f5-run", {}, noop, () => { clicked++; })), p => p.id === "rescan")!.onClick();
    expect(clicked).toBe(1);
    const fresh = [e("w", "stt"), e("new-run", "tts", "f5")];
    const calls: [string, unknown][] = [];
    const f = (async (url: string, init?: unknown) => { calls.push([url, init]); return { ok: true, json: async () => fresh }; }) as unknown as typeof fetch;
    const got = await rescanCatalog(f);
    expect(calls).toEqual([["/api/catalog/rescan", { method: "POST" }]]);
    const next = reducer({ ...initialState, catalog }, { kind: "server", event: { type: "catalog", entries: got } });
    expect(next.catalog.map(x => x.slug)).toEqual(["w", "new-run"]);
  });
  it("fetches the reference voices of the model", async () => {
    const f = (async (url: string) => ({ ok: true, json: async () => (url === "/api/tts/refs?slug=f5-run" ? refs : []) })) as unknown as typeof fetch;
    expect(await fetchTtsRefs("f5-run", f)).toEqual(refs);
  });
  it("disables words barge-in and word alignment with the reason", () => {
    const html = render({ unsupported: UNSUP, barge_words_available: true }, { word_align: false, barge_in_mode: "onset", barge_in_min_ms: 200 });
    expect(html).toMatch(/<option value="words" disabled="" title="words barge-in needs realtime STT">/);
    expect(html).toContain('title="word alignment does not support Bangla script"');
    expect(html).toContain('<label class="check" title="word alignment does not support Bangla script"><input type="checkbox" disabled=""/>');
  });
  it("keeps the reference voice in step with the server's defaults", () => {
    const cfg = (ref: string): ServerConfig => ({ llm_backend: "llamacpp", audio_io: "browser", model_label: "m", voices: [], output_format: null,
      defaults: { ...baseDefaults, tts_ref: ref, nfe_step: 32 } });
    let s = reducer(initialState, { kind: "server", event: { type: "config", ...cfg("a") } });
    s = reducer(s, { kind: "server", event: { type: "config", ...cfg("z") } });
    expect(s.settings?.tts_ref).toBe("z");
  });
});

describe("model dropdown labels", () => {
  it("shows the run's readable name, not its id; the id-only fallback stays for entries without a label", () => {
    const named: CatalogEntry = { ...e("r-75723c83", "tts", "f5"), label: "Farhan + Sonya · IndicF5 · from base · Dec 7 (r-75723c83)" };
    expect(optionLabel(named)).toBe("Farhan + Sonya · IndicF5 · from base · Dec 7 (r-75723c83)");
    expect(optionLabel(e("w", "stt"))).toBe("w · cuda · 100 MB");
  });
});

describe("built-in voices (a run's model voices)", () => {
  const withModel: TtsRef[] = [{ id: "/r/voices/Farhan.pt", label: "Model voice · Farhan", kind: "model" },
    { id: "/r/voices/Sonya.pt", label: "Model voice · Sonya", kind: "model" },
    { id: "/r/refs/Sonya.wav", label: "Dataset voice · Sonya (farhan-sonya, 9.0 s)", kind: "clip" }];

  it("shows a Voice dropdown with only the model voices, sends tts_ref, and hides Reference voice", () => {
    const sent: Partial<Defaults>[] = [];
    const tree = expand(panel("cb-run", {}, p => sent.push(p), noop, "idle", null, withModel, "/r/voices/Sonya.pt"));
    const sel = find(tree, p => p.id === "tts-voice")!;
    expect((sel.children as ReactElement[]).map(o => o.props.children)).toEqual(["Farhan", "Sonya"]);
    expect(sel.value).toBe("/r/voices/Sonya.pt");
    sel.onChange({ target: { value: "/r/voices/Farhan.pt" } });
    expect(sent).toEqual([{ tts_ref: "/r/voices/Farhan.pt" }]);
    expect(find(tree, p => p.id === "tts-ref")).toBeNull();
  });

  it("hides the engine Voice select when it only has 'default'", () => {
    const tree = expand(panel("cb-run", { voices: ["default"] }, noop, noop, "idle", null, withModel, "/r/voices/Sonya.pt"));
    expect(find(tree, p => p.id === "voice")).toBeNull();
    const kokoro = expand(panel("cb-run", { voices: ["bf_emma", "bm_george"] }, noop));
    expect(find(kokoro, p => p.id === "voice")).not.toBeNull();
  });

  it("a model with clips only keeps Reference voice and no Voice dropdown", () => {
    const tree = expand(panel("f5-run", {}, noop));
    expect(find(tree, p => p.id === "tts-ref")).not.toBeNull();
    expect(find(tree, p => p.id === "tts-voice")).toBeNull();
  });
});


describe("SettingsPanel LLM picker", () => {
  const llm = (slug: string, label: string, vram: number): CatalogEntry =>
    ({ slug, kind: "llm", role: null, device: "cuda", vram_mb: vram, runtime: "inprocess", streaming: false, label });
  const cat = [...catalog, llm("qwen3-5-9b", "Base · Qwen", 7000), llm("gemma-4-e4b", "Base · Gemma", 6500)];
  const llmPanel = (patch: Partial<ServerConfig>, onSelectModel: (r: string, s: string) => void = noop,
    status: AppState["status"] = "idle") => {
    const defaults: Defaults = { ...baseDefaults };
    const config: ServerConfig = { llm_backend: "llamacpp", audio_io: "browser", model_label: "m", voices: ["v"],
      output_format: null, defaults, stt_final: "w", tts: "f5-run", ...patch };
    return expand(SettingsPanel({ config, settings: defaults, onChange: noop, catalog: cat, switching: null, status,
      onSelectModel: onSelectModel as never, wordAlign: { state: "off", message: null },
      diarization: { state: "off", message: null } }));
  };
  it("lists the llm entries and sends select_model llm", () => {
    const picks: string[][] = [];
    const sel = find(llmPanel({ llm: "qwen3-5-9b", llm_switchable: true }, (r, s) => picks.push([r, s])),
      p => p.id === "llm-model")!;
    expect((sel.children as ReactElement[]).flat().filter(Boolean).map(o => (o as ReactElement<{ children: string }>).props.children))
      .toEqual(["Base · Qwen", "Base · Gemma"]);
    expect(sel.value).toBe("qwen3-5-9b"); expect(sel.disabled).toBe(false);
    sel.onChange({ target: { value: "gemma-4-e4b" } });
    expect(picks).toEqual([["llm", "gemma-4-e4b"]]);
  });
  it("is disabled with a reason when the server cannot switch, and while speaking", () => {
    const off = find(llmPanel({ llm: "qwen3-5-9b", llm_switchable: false }), p => p.id === "llm-model")!;
    expect(off.disabled).toBe(true); expect(String(off.title)).toContain("LLAMA_AUTOSTART");
    expect(find(llmPanel({ llm: "qwen3-5-9b", llm_switchable: true }, noop, "speaking"), p => p.id === "llm-model")!.disabled)
      .toBe(true);
  });
  it("is hidden for a server without an llm role", () => {
    expect(find(llmPanel({}), p => p.id === "llm-model")).toBeNull();
  });
  it("model_status ready records the llm slug", () => {
    const s = { ...initialState, config: { llm: "qwen3-5-9b" } as ServerConfig };
    const next = reducer(s, { kind: "server", event: { type: "model_status", role: "llm", slug: "gemma-4-e4b", state: "ready" } } as never);
    expect(next.config!.llm).toBe("gemma-4-e4b");
  });
});

describe("SettingsPanel tool calling", () => {
  it("shows the switch, checked when on, disabled without a mock shop", () => {
    const on = render({ tools_available: true }, { tools: true });
    expect(on).toMatch(/<input id="tools" type="checkbox" checked=""/); expect(on).toContain("Tool calling (mock shop)");
    expect(render({ tools_available: false }, { tools: false })).toMatch(/<input id="tools" type="checkbox" disabled=""/);
  });
  it("hides the switch for an older server", () => {
    expect(render({}, {})).not.toContain("Tool calling");
  });
});


describe("SettingsPanel Jev pipeline", () => {
  it("is a switch, off unless the server says on, and disabled when the server cannot run it", () => {
    expect(render({ jev_available: true }, { jev: true })).toMatch(/<input id="jev" type="checkbox" checked=""/);
    expect(render({ jev_available: true }, { jev: false })).toMatch(/<input id="jev" type="checkbox"\/>/);
    expect(render({ jev_available: false }, { jev: false })).toMatch(/<input id="jev" type="checkbox" disabled=""/);
    expect(render({}, {})).not.toContain("Jev pipeline");
  });
});

describe("SettingsPanel quick replies", () => {
  it("is its own switch, on unless the server says off", () => {
    expect(render({ jev_available: true }, { jev: true, quick_replies: true })).toMatch(/<input id="quick-replies" type="checkbox" checked=""/);
    expect(render({ jev_available: true }, { jev: true, quick_replies: false })).toMatch(/<input id="quick-replies" type="checkbox"\/>/);
    expect(render({}, {})).not.toContain("Quick replies");
  });
});

describe("SettingsPanel LLM reasoning", () => {
  const isReasoning = (p: Record<string, unknown>) => p.id === "llm-reasoning";
  it("shows the reasoning choice only for an LLM that takes it, and sends reasoning", () => {
    expect(find(expand(panel("f5-run", { llm: "gemma", llm_switchable: true }, noop)), isReasoning)).toBeNull();
    const sent: Partial<Defaults>[] = [];
    const on = { llm: "gpt-6-luna", llm_switchable: true, llm_reasoning: true,
      defaults: { ...baseDefaults, tts_ref: "a", nfe_step: 32, reasoning: "low" as const } };
    const sel = find(expand(panel("f5-run", on, p => sent.push(p))), isReasoning)!;
    expect((sel.children as ReactElement[]).map(o => o.props.value)).toEqual(["off", "low", "medium", "high"]);
    expect(sel.value).toBe("low");   // the session's settings have no reasoning yet: the server default
    sel.onChange({ target: { value: "high" } });
    expect(sent).toEqual([{ reasoning: "high" }]);
  });
  it("keeps the server's reasoning after a config event", () => {
    const cfg = { type: "config", llm_backend: "llamacpp", audio_io: "browser", model_label: "m", voices: ["v"],
      output_format: null, defaults: { ...baseDefaults, reasoning: "medium" } } as const;
    const s1 = reducer(initialState, { kind: "server", event: cfg as never });
    expect(s1.settings?.reasoning).toBe("medium");
    const s2 = reducer({ ...s1, settings: { ...s1.settings!, reasoning: "off" } }, { kind: "server", event: cfg as never });
    expect(s2.settings?.reasoning).toBe("medium");
  });
});
