import type { Metrics, ServerConfig, SpanName, Status } from "../protocol";
import { averageMetrics, latencyParts, secs } from "../latency";

interface Props {
  config?: ServerConfig | null;
  switchingSlug?: string | null;
  connected: boolean;
  status: Status;
  metrics: Metrics | null;
  /** Every turn's metrics since the last Clear. */
  history?: Metrics[];
  error: string | null;
  onDismissError(): void;
}

const BREAKDOWN: [SpanName, string][] = [
  ["silence_wait_ms", "silence"],
  ["stt_ms", "stt"],
  ["diar_wait_ms", "diar"],
  ["retrieval_ms", "rag"],
  ["llm_ttft_ms", "llm"],
  ["filter_ms", "filter"],
  ["first_sentence_ms", "1st sentence"],
  ["tts_synth_first_ms", "tts"],
  ["playback_ms", "play"],
];

/** BREAKDOWN, with TTS first audio as one span when the turn has no first-sentence split (older server). */
function breakdown(m: Metrics): [SpanName, string][] {
  if (m.spans.first_sentence_ms != null) return BREAKDOWN;
  return BREAKDOWN.flatMap(([k, label]): [SpanName, string][] =>
    k === "first_sentence_ms" ? [] : k === "tts_synth_first_ms" ? [["tts_first_audio_ms", "tts"]] : [[k, label]]);
}

function tooltip(m: Metrics, config?: ServerConfig | null): string {
  const fmt = (o: Record<string, number | null>) =>
    Object.entries(o).map(([k, v]) => `  ${k.replace(/_ms$/, "")}: ${secs(v) ?? "-"}`).join("\n");
  const models = config?.stt_final !== undefined
    ? `\nmodels: ${config?.llm ? `llm=${config.llm} ` : ""}stt_final=${config?.stt_final} stt_realtime=${config?.stt_realtime} tts=${config?.tts}`
    : "";
  return `turn ${m.turn_id} (${m.source}${m.interrupted ? ", interrupted" : ""})${models}\nspans:\n${fmt(m.spans)}\nmarks (since start):\n${fmt(m.marks)}`;
}

export function StatusBar({ config, switchingSlug, connected, status, metrics, history = [], error, onDismissError }: Props) {
  const avg = averageMetrics(history);
  const avgParts = avg ? latencyParts(avg) : [];
  const state = connected ? status : "disconnected";
  const pillText = connected && switchingSlug ? `loading ${switchingSlug}` : state;
  const parts = metrics
    ? breakdown(metrics).filter(([k]) => metrics.spans[k] != null).map(([k, label]) => `${label} ${secs(metrics.spans[k])}`)
    : [];
  return (
    <div className="statusbar">
      {error && (
        <div className="error" role="alert">
          <span>{error}</span>
          <button type="button" className="ghost" onClick={onDismissError} aria-label="Dismiss error">×</button>
        </div>
      )}
      <div className="status-row">
        <span className={`pill pill-${switchingSlug && connected ? "loading" : state}`}>{pillText}</span>
        {metrics && (
          <div className="metrics" title={tooltip(metrics, config)}>
            <span className="perceived">
              Response: {secs(metrics.spans.perceived_ms) ?? "–"}
            </span>
            {parts.length > 0 && <span className="breakdown">{parts.join(" · ")}</span>}
          </div>
        )}
      </div>
      {avgParts.length > 0 && (
        <div className="status-row average" title="Mean of each time over this session's turns that have it; Clear resets it">
          <span className="perceived">Average ({history.length} turn{history.length === 1 ? "" : "s"}):</span>
          <span className="latency">
            {avgParts.map(p => <span key={p.label}><b>{p.label}</b> {p.value}</span>)}
          </span>
        </div>
      )}
    </div>
  );
}
