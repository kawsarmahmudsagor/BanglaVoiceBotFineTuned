import { Icon } from "../components/Icon";
import { STAGES, type StudioVideo, type VideoState } from "../types";
import { STAGE_LABELS } from "./VideoRail";

interface PrepareProps {
  video: StudioVideo;
  /** Live state from the job events, when the WebSocket has one for this video. */
  live: VideoState | undefined;
  onStop: () => void;
  onRetry: () => void;
}

/**
 * Prepare step (queued / running / failed / skipped). Placeholder with the old stage list and Stop/Retry;
 * Task 3 swaps this for PrepareProgress with the same props.
 */
export function PreparePlaceholder({ video, live, onStop, onRetry }: PrepareProps) {
  if (video.status === "failed") {
    return (
      <div className="stage-pad">
        <p className="notice notice--error" role="alert">
          {video.error || "Processing failed."}
        </p>
        <button type="button" className="btn" onClick={onRetry}>
          <Icon name="refresh" />
          Retry
        </button>
      </div>
    );
  }
  if (video.status === "skipped") return <p className="muted stage-pad">Stopped.</p>;
  return (
    <div className="stage-pad">
      <ol className="studio-stages">
        {STAGES.map((s) => {
          const done = Boolean(video.stages?.[s]);
          const p = live?.progress[s];
          return (
            <li key={s} className={done ? "studio-stage studio-stage--done" : "studio-stage"}>
              <span>{STAGE_LABELS[s]}</span>
              <span className="muted">{done ? "done" : p && p.total > 0 ? `${Math.round((p.done / p.total) * 100)}%` : ""}</span>
            </li>
          );
        })}
      </ol>
      <button type="button" className="btn btn--danger" onClick={onStop}>
        <Icon name="stop" />
        Stop
      </button>
    </div>
  );
}

/** Export step. Placeholder until Task 4 brings ExportPanel. */
export function ExportPlaceholder({ onBack }: { onBack: () => void }) {
  return (
    <div className="empty stage-pad">
      <Icon name="download" size={28} />
      <p>Export opens here</p>
      <button type="button" className="btn" onClick={onBack}>
        <Icon name="chevronLeft" />
        Back to review
      </button>
    </div>
  );
}
