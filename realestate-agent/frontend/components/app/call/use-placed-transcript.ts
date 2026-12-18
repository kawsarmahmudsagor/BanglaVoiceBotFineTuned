import { useMemo, useRef } from 'react';
import type { TranscriptItem } from '@/lib/voice-client/state';
import type { PlacedItem } from './place-results';

/**
 * The transcript with the time each item first appeared on this screen: the transcript itself has no
 * timestamps, and results (listings, forms) are placed in it by when they were revealed. The stamp
 * is made once per id, so rendering twice gives the same answer.
 */
export function usePlacedTranscript(transcript: TranscriptItem[]): PlacedItem[] {
  const seen = useRef(new Map<string, number>());
  return useMemo(() => {
    const now = Date.now();
    return transcript.map(({ id, role }) => {
      if (!seen.current.has(id)) seen.current.set(id, now);
      return { id, role, at: seen.current.get(id)! };
    });
  }, [transcript]);
}
