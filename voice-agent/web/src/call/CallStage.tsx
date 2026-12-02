import { XIcon } from "lucide-react";
import type { Status } from "../protocol";
import { CallAvatar } from "./CallAvatar";
import { CallWaveform } from "./CallWaveform";
import { callErrorText, callStatusLabel } from "./status";

interface CallStageProps {
  status: Status;
  connected: boolean;
  speakerMuted: boolean;
  error: string | null;
  onDismissError(): void;
  agentLevel: () => number;
  userLevel: () => number;
}

/** The middle of the call: the agent, its status, and the voice line. */
export function CallStage({ status, connected, speakerMuted, error, onDismissError, agentLevel, userLevel }: CallStageProps) {
  return (
    <div className="relative isolate flex h-full flex-col items-center justify-center px-4">
      {/* A low evergreen glow behind the agent. */}
      <div aria-hidden="true"
        className="pointer-events-none absolute inset-0 -z-10 bg-[radial-gradient(ellipse_70%_55%_at_50%_36%,color-mix(in_oklch,var(--color-user)_12%,transparent),transparent_70%)]" />
      <div className="p-10 @5xl:p-16 [@media(max-height:500px)]:p-4">
        <CallAvatar status={status} speakerMuted={speakerMuted} agentLevel={agentLevel} userLevel={userLevel}
          className="w-28 @5xl:w-48 [@media(max-height:500px)]:w-16" />
      </div>
      <div className="text-center">
        <h1 className="font-display text-xl font-semibold tracking-tight @5xl:text-[1.75rem]">Voice agent</h1>
        <p role="status" aria-live="polite" className="mt-1 text-sm text-ink-muted">
          {callStatusLabel(status, connected)}
          {speakerMuted && <span className="block text-xs text-agent">Speaker off</span>}
        </p>
        {error && (
          <p role="alert" className="mx-auto mt-2 flex max-w-sm items-center justify-center gap-1 text-sm text-danger">
            <span>{callErrorText(error)}</span>
            <button type="button" onClick={onDismissError} aria-label="Dismiss error"
              className="grid size-11 shrink-0 place-items-center rounded-full text-danger outline-none hover:bg-white/[0.08] focus-visible:ring-[3px] focus-visible:ring-ring/60">
              <XIcon aria-hidden="true" className="size-4" />
            </button>
          </p>
        )}
      </div>
      <CallWaveform status={status} speakerMuted={speakerMuted} agentLevel={agentLevel} userLevel={userLevel}
        className="mt-4 @5xl:mt-8" />
    </div>
  );
}
