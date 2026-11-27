import { useCallback, useEffect, useRef } from "react";

/** Runs `check(el)` every animation frame while the element plays (timeupdate alone is too coarse to skip cleanly). */
export function useSkipLoop(check: (el: HTMLVideoElement) => void) {
  const latest = useRef(check);
  latest.current = check;
  const raf = useRef(0);
  const stop = useCallback(() => {
    if (raf.current) cancelAnimationFrame(raf.current);
    raf.current = 0;
  }, []);
  const start = useCallback(
    (el: HTMLVideoElement) => {
      stop();
      const tick = () => {
        if (el.paused || el.ended) {
          raf.current = 0;
          return;
        }
        latest.current(el);
        raf.current = requestAnimationFrame(tick);
      };
      raf.current = requestAnimationFrame(tick);
    },
    [stop],
  );
  useEffect(() => stop, [stop]);
  return { start, stop };
}
