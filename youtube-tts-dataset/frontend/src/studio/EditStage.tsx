import { useEffect, useRef, useState } from "react";
import { startStudioVideo, studioMediaUrl } from "../api";
import { EditedPlayer } from "../components/EditedPlayer";
import { Icon } from "../components/Icon";
import { formatDuration } from "../components/ProgressRow";
import { RangeEditor, deletedAt, mergeRanges } from "../components/RangeEditor";
import { SegmentTimeline } from "../components/SegmentTimeline";
import { editSummary } from "../components/editedTimeline";
import { useSkipLoop } from "../components/useSkipLoop";
import type { StudioVideo } from "../types";
import type { CutView } from "./steps";

interface Props {
  datasetId: string;
  video: StudioVideo;
  view: CutView;
  onView: (v: CutView) => void;
  onStarted: () => void;
}

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/**
 * Edit and Preview steps of an awaiting_cut video. The view is owned by StudioApp (the step header shows it);
 * ranges, splits and the playhead live here, so they survive switching between the two views.
 */
export function EditStage({ datasetId, video, view, onView, onStarted }: Props) {
  // the parts to DELETE; the rest of the video is joined into one recording and processed
  const [ranges, setRanges] = useState<[number, number][]>(video.removed ?? []);
  const [splits, setSplits] = useState<number[]>([]);
  const [live, setLive] = useState(true);
  const [playhead, setPlayhead] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const duration = video.duration_s ?? 0;

  // an error belongs to the view it happened in (switching from the step header clears it too)
  useEffect(() => setError(null), [view]);

  // while playing, jump over deleted parts so the preview sounds like the joined result
  function skipDeleted(el: HTMLVideoElement) {
    if (!live || el.paused) return;
    const hit = deletedAt(ranges, el.currentTime);
    if (!hit) return;
    // a deleted range up to the end: stop there instead of seeking to the end again and again
    if (hit[1] >= (el.duration || duration) - 0.05) {
      el.pause();
      return;
    }
    el.currentTime = hit[1];
  }

  const loop = useSkipLoop(skipDeleted);
  const getTime = () => videoRef.current?.currentTime ?? playhead;

  function tryPlay(el: HTMLVideoElement) {
    try {
      void el.play()?.catch(() => {});
    } catch {
      // playback is optional
    }
  }

  function togglePlay() {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) tryPlay(el);
    else el.pause();
  }

  async function start() {
    setSaving(true);
    setError(null);
    try {
      await startStudioVideo(datasetId, video.id, mergeRanges(ranges));
      onStarted();
    } catch (e) {
      setError(errText(e));
    } finally {
      setSaving(false);
    }
  }

  const errorBox = error && (
    <p className="notice notice--error" role="alert">
      {error}
    </p>
  );

  if (view === "preview") {
    const merged = mergeRanges(ranges);
    const sum = editSummary(duration, merged);
    return (
      <div className="studio-cut">
        {video.media_ready && <EditedPlayer src={studioMediaUrl(datasetId, video.id)} duration={duration} deleted={merged} />}
        <div className="cut-summary">
          <p className="ranges__total">
            Deleted {formatDuration(sum.deleted)} · Remaining {formatDuration(sum.remaining)} of {formatDuration(duration)} ·{" "}
            {sum.joins} {sum.joins === 1 ? "join" : "joins"}
          </p>
          <p className="muted">This is the video that will be turned into the dataset. Joins are where you removed something.</p>
        </div>
        {errorBox}
        <div className="stage-actions">
          <button type="button" className="btn" disabled={saving} onClick={() => onView("edit")}>
            <Icon name="chevronLeft" />
            Back to editing
          </button>
          <button type="button" className="btn btn--primary" disabled={saving} onClick={() => void start()}>
            <Icon name="sparkles" />
            Prepare TTS dataset
          </button>
        </div>
      </div>
    );
  }

  const playButton = video.media_ready && (
    <button type="button" className="btn btn--play" onClick={togglePlay} aria-label={playing ? "Pause" : "Play"}>
      <Icon name={playing ? "pause" : "play"} className="icon--fill" />
    </button>
  );
  const timecode = (
    <span className="num timecode">
      <span>{formatDuration(playhead)}</span>
      <span className="timecode__sep"> / </span>
      <span className="muted">{formatDuration(duration)}</span>
    </span>
  );
  const liveToggle = (
    <label className="switch" title="Skip the deleted parts while playing">
      <input type="checkbox" checked={live} onChange={(e) => setLive(e.target.checked)} />
      <span className="switch__track" aria-hidden="true" />
      Live preview
    </label>
  );

  return (
    <div className="studio-cut">
      <div className="monitor">
        {video.media_ready ? (
          <video
            ref={videoRef}
            className="studio-video"
            controls
            src={studioMediaUrl(datasetId, video.id)}
            onTimeUpdate={(e) => {
              skipDeleted(e.currentTarget);
              setPlayhead(e.currentTarget.currentTime);
            }}
            onSeeked={(e) => skipDeleted(e.currentTarget)}
            onLoadedMetadata={(e) => {
              if (playhead > 0) e.currentTarget.currentTime = playhead; // coming back from the preview step
            }}
            onPlay={(e) => {
              setPlaying(true);
              loop.start(e.currentTarget);
            }}
            onPause={() => {
              setPlaying(false);
              loop.stop();
            }}
            onEnded={() => {
              setPlaying(false);
              loop.stop();
            }}
          />
        ) : (
          <p className="notice">Preview unavailable — type the ranges.</p>
        )}
      </div>
      <SegmentTimeline
        duration={duration}
        playhead={playhead}
        getTime={getTime}
        ranges={ranges}
        onRanges={setRanges}
        splits={splits}
        onSplits={setSplits}
        lead={
          <div className="transport__play">
            {playButton}
            {timecode}
          </div>
        }
        trail={liveToggle}
      />
      <details className="exact">
        <summary>
          <Icon name="chevronRight" size={18} className="exact__chev" />
          Exact times
          {ranges.length > 0 && <span className="chip__count">{ranges.length}</span>}
        </summary>
        <RangeEditor
          duration={duration}
          playhead={playhead}
          getTime={getTime}
          ranges={ranges}
          onChange={setRanges}
          onSeek={(t) => {
            const el = videoRef.current;
            if (el) {
              el.currentTime = t;
              tryPlay(el);
            }
            setPlayhead(t);
          }}
        />
      </details>
      <div className="stage-actions">
        <button type="button" className="btn btn--primary" onClick={() => onView("preview")}>
          <Icon name="eye" />
          Preview edited video
        </button>
      </div>
    </div>
  );
}
