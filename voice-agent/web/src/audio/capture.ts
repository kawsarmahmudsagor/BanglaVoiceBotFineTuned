/**
 * Start a capture, then keep it only if it is still wanted. The permission prompt can stay open
 * for seconds; if the call ended meanwhile, the new capture is stopped at once instead of
 * streaming the mic from the start screen.
 */
export async function startCapture<T extends { stop(): void }>(
  start: () => Promise<T>,
  stillWanted: () => boolean,
): Promise<T | null> {
  const capture = await start();
  if (stillWanted()) return capture;
  capture.stop();
  return null;
}
