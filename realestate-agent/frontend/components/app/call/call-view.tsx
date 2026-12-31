'use client';

import React, { useCallback, useMemo, useRef, useState } from 'react';
import { PresenceContext } from 'motion/react';
import { ApartmentShortlist } from '@/components/app/apartment-shortlist';
import { useVoiceSession } from '@/components/voice/voice-session-provider';
import { cn } from '@/lib/shadcn/utils';
import type { TranscriptItem } from '@/lib/voice-client/state';
import { useBookingForm, useEndCall, useListingFocus, useShortlist } from '@/lib/voice-events';
import { type CallActivity, CallAvatar } from './call-avatar';
import { ConversationButton } from './call-chat';
import { CallControls } from './call-controls';
import { CallOverlay } from './call-overlay';
import { CallWaveform } from './call-waveform';
import { dismissMerged, mergeCardResults } from './card-results';
import { ConversationPane } from './conversation-pane';
import { placeResults } from './place-results';
import { callNotice, statusLabel } from './status';
import { usePlacedTranscript } from './use-placed-transcript';

const CONVERSATION_ID = 'call-conversation';
// The caller counts as talking above this mic level (the voice session's 0-1 RMS).
const MIC_ACTIVE_LEVEL = 0.02;

export interface CallViewProps {
  /**
   * Shows the chat bubble that opens the Conversation UI (transcript and message box).
   *
   * @default true
   */
  supportsChatInput?: boolean;
  /** The agency's name, for the caption under the avatar ("Your Horizon Realty agent"). */
  companyName?: string;
  /** Optional class name merged onto the outer `<section>` container. */
  className?: string;
}

/**
 * The in-call screen. The Call UI: the agent's avatar with voice animations, Mic / End call, and
 * the latest search result or a booking form over the call. Its chat bubble opens the
 * Conversation UI, the call's transcript and message box, in a pane on the right. Always dark.
 * Lays itself out by its own width (`@container`). Needs a VoiceSessionProvider above it.
 */
export function CallView({
  supportsChatInput = true,
  companyName,
  ref,
  className,
  ...props
}: React.ComponentProps<'section'> & CallViewProps) {
  const { connection, agentState, transcript, micOn, speakerOn, levels, hangUp, preparing, error } =
    useVoiceSession();
  // The agent ends the call after its goodbye, the way the End call button does.
  useEndCall(() => hangUp());

  const shortlist = useShortlist();
  const focus = useListingFocus();
  const bookingForms = useBookingForm();

  // The conversation shows every result, each after the turn it belongs to.
  const results = useMemo(
    () => mergeCardResults(shortlist.results, focus.results),
    [shortlist.results, focus.results]
  );
  const dismissResult = (id: number) => dismissMerged(id, shortlist.dismiss, focus.dismiss);
  const placed = usePlacedTranscript(transcript);
  const placement = useMemo(() => placeResults(placed, results), [placed, results]);
  const renderResults = (list: typeof results | undefined) =>
    list?.length
      ? list.map((result) => (
          <ApartmentShortlist key={result.id} result={result} onDismiss={dismissResult} />
        ))
      : undefined;
  const renderAfterItem = (item: TranscriptItem) => renderResults(placement.byItemId.get(item.id));

  const activity: CallActivity =
    agentState === 'speaking'
      ? 'agent'
      : micOn && levels.mic > MIC_ACTIVE_LEVEL && agentState === 'listening'
        ? 'user'
        : null;

  const [conversationOpen, setConversationOpen] = useState(false);
  const conversationButtonRef = useRef<HTMLButtonElement>(null);
  const [overlayVisible, setOverlayVisible] = useState(false);
  const onEndCall = useCallback(() => hangUp(), [hangUp]);
  const notice = callNotice(connection, error);

  return (
    <section
      ref={ref}
      data-surface="call"
      aria-label="Call"
      className={cn(
        'dark bg-background text-foreground @container/call-root relative isolate flex h-full w-full overflow-hidden',
        className
      )}
      {...props}
    >
      {/*
        Cut the inside off from the view switcher's AnimatePresence (view-controller.tsx): when
        the call ends, only this section's own fade should gate the Start screen. Otherwise every
        listing card with an `exit` variant joins in, and a card that re-mounts as the transcript
        resets on disconnect never reports done -- the switch hangs on a blank panel.
      */}
      <PresenceContext.Provider value={null}>
        {/* Call UI */}
        <div className="@container relative flex min-w-0 flex-1 flex-col">
          {/* A low evergreen glow behind the agent. */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 -z-10 bg-[radial-gradient(ellipse_70%_55%_at_50%_36%,color-mix(in_oklch,var(--primary)_12%,transparent),transparent_70%)]"
          />

          {/* Stage */}
          <div className="relative min-h-0 flex-1">
            <div
              className={cn(
                'flex h-full flex-col items-center justify-center px-4 transition-[padding] duration-300 ease-out',
                // Make room for the result column, so it never covers the agent.
                overlayVisible && '@5xl:pl-[468px]'
              )}
            >
              <div className="p-10 @5xl:p-16 [@media(max-height:500px)]:p-4">
                <CallAvatar
                  activity={activity}
                  agentState={agentState}
                  agentLevel={levels.agent}
                  micLevel={levels.mic}
                  className="w-28 @5xl:w-48 [@media(max-height:500px)]:w-16"
                />
              </div>
              <div className="text-center">
                <p className="font-display text-xl font-semibold tracking-tight @5xl:text-[1.75rem]">
                  Your {companyName ? `${companyName} ` : ''}agent
                </p>
                <p role="status" aria-live="polite" className="text-muted-foreground mt-1 text-sm">
                  {statusLabel(connection, agentState, preparing)}
                  {notice && <span className="text-brass block text-xs">{notice}</span>}
                  {!speakerOn && <span className="text-brass block text-xs">Speaker off</span>}
                </p>
              </div>
              <CallWaveform
                activity={activity}
                agentState={agentState}
                level={activity === 'user' ? levels.mic : levels.agent}
                className="mt-4 @5xl:mt-8"
              />
            </div>

            <CallOverlay
              results={results}
              forms={bookingForms.forms}
              bookingActions={bookingForms}
              onVisibleChange={setOverlayVisible}
            />
          </div>

          {/* Dock */}
          <div className="relative grid shrink-0 grid-cols-[1fr_auto_1fr] items-center gap-2 px-3 pb-4 @5xl:px-6 @5xl:pb-8">
            <span />
            <CallControls onEndCall={onEndCall} />
            {supportsChatInput && (
              <ConversationButton
                ref={conversationButtonRef}
                open={conversationOpen}
                onOpenChange={setConversationOpen}
                controls={CONVERSATION_ID}
                className="justify-self-end"
              />
            )}
          </div>
        </div>

        {/* Conversation UI */}
        {supportsChatInput && (
          <ConversationPane
            id={CONVERSATION_ID}
            open={conversationOpen}
            onClose={() => {
              setConversationOpen(false);
              conversationButtonRef.current?.focus();
            }}
            agentState={agentState}
            items={transcript}
            renderAfterItem={renderAfterItem}
            trailingContent={renderResults(placement.unplaced)}
          />
        )}
      </PresenceContext.Provider>
    </section>
  );
}
