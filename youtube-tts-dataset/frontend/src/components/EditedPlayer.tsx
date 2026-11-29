import { useMemo, useRef, useState } from "react";
import { deletedAt } from "./RangeEditor";
import { formatDuration } from "./ProgressRow";
import { useSkipLoop } from "./useSkipLoop";
import { Icon } from "./Icon";
import { keptParts, origToVirtual, virtualToOrig } from "./editedTimeline";

type Range = [number, number];

/** Plays the original media as if the deleted ranges were already cut out. */
export function EditedPlayer({ src, duration, deleted }: { src: string; duration: number; deleted: Range[] }) {
  const ref = useRef<HTMLVideoElement>(null);
  const kept = useMemo(() => keptParts(duration, deleted), [duration, deleted]);
  const total = kept.reduce((n, [s, e]) => n + (e - s), 0);
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);

  const tryPlay = (el: HTMLVideoElement) => {
    try {
      void el.play()?.catch(() => {});
    } catch {
      // playback is optional
    }
  };

  function sync(el: HTMLVideoElement) {
    const hit = deletedAt(deleted, el.currentTime);
    if (hit && !el.paused) {
      if (hit[1] >= (el.duration || duration) - 0.05) {
        el.pause();
        setPos(total);
        return;
      }
      el.currentTime = hit[1];
    }
    setPos(origToVirtual(kept, el.currentTime));
  }

  const loop = useSkipLoop(sync);

  function toggle() {
    const el = ref.current;
    if (!el) return;
    if (!el.paused) {
      el.pause();
      return;
    }
    if (pos >= total - 0.05) el.currentTime = virtualToOrig(kept, 0);
    else if (deletedAt(deleted, el.currentTime)) el.currentTime = virtualToOrig(kept, origToVirtual(kept, el.currentTime));
    tryPlay(el);
  }

  function scrub(v: number) {
    const el = ref.current;
    if (el) el.currentTime = virtualToOrig(kept, v);
    setPos(v);
  }

  let acc = 0;
  const joins = kept.slice(0, -1).map(([s, e]) => (acc += e - s));

  return (
    <div className="preview">
      <video
        ref={ref}
        className="studio-video"
        src={src}
        onTimeUpdate={(e) => sync(e.currentTarget)}
        onSeeked={(e) => sync(e.currentTarget)}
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
      <div className="preview__controls">
        <button type="button" className="btn btn--play" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
          <Icon name={playing ? "pause" : "play"} className="icon--fill" />
        </button>
        <div className="preview__scrub">
          <input
            type="range"
            aria-label="Edited video position"
            min={0}
            max={total}
            step="any"
            value={Math.min(pos, total)}
            onChange={(e) => scrub(e.target.valueAsNumber)}
          />
          {joins.map((v, i) => (
            <i key={i} className="preview__join" style={{ left: `${total > 0 ? (v / total) * 100 : 0}%` }} />
          ))}
        </div>
        <span className="num timecode">
          {formatDuration(pos)} / {formatDuration(total)}
        </span>
      </div>
    </div>
  );
}
