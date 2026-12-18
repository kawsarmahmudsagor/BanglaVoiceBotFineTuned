'use client';

import { cn } from '@/lib/shadcn/utils';
import type { AgentState } from '@/lib/voice-client/protocol';
import type { CallActivity } from './call-avatar';

const BAR_COUNT = 23;
const MIN_HEIGHT_PX = 5;
const MAX_HEIGHT_PX = 48;
// Tallest in the middle, with a fixed uneven wobble so the line does not read as a smooth hill.
const SHAPE = Array.from({ length: BAR_COUNT }, (_, i) => {
  const hill = Math.sin((Math.PI * (i + 0.5)) / BAR_COUNT);
  return hill * (0.65 + 0.35 * (((i * 37) % 10) / 10));
});

interface CallWaveformProps {
  activity: CallActivity;
  agentState: AgentState;
  /** The voice level the line follows, 0-1: the agent's or the caller's, whoever is talking. */
  level: number;
  className?: string;
}

/**
 * The voice line under the agent's name: brass for the agent, evergreen for the caller, each bar
 * sized by the current level. While the agent thinks it pulses instead of lying flat.
 */
export function CallWaveform({ activity, agentState, level, className }: CallWaveformProps) {
  const thinking = activity === null && agentState === 'thinking';
  const tone =
    activity === 'agent'
      ? 'text-brass'
      : activity === 'user'
        ? 'text-primary'
        : thinking
          ? 'text-brass/80'
          : 'text-foreground/45';
  const loud = activity === null ? 0 : Math.min(1, level * 3);

  return (
    <div
      aria-hidden="true"
      className={cn(
        'flex h-12 items-center justify-center gap-[5px] transition-colors duration-300',
        tone,
        className
      )}
    >
      {SHAPE.map((shape, i) => (
        <div
          key={i}
          style={{ height: MIN_HEIGHT_PX + (MAX_HEIGHT_PX - MIN_HEIGHT_PX) * loud * shape }}
          className={cn(
            'w-[3px] rounded-full bg-current transition-[height] duration-150 ease-out motion-reduce:transition-none',
            activity === null && 'opacity-25',
            thinking && 'animate-pulse'
          )}
        />
      ))}
    </div>
  );
}
