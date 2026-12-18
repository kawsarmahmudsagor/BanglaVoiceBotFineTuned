'use client';

import { Loader2Icon } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type { AppConfig } from '@/app-config';
import { CallView } from '@/components/app/call/call-view';
import { WelcomeView } from '@/components/app/welcome-view';
import { useVoiceSession } from '@/components/voice/voice-session-provider';
import { cn } from '@/lib/shadcn/utils';
import { useVisitorId } from '@/lib/visitor-id';

const MotionWelcomeView = motion.create(WelcomeView);
const MotionCallView = motion.create(CallView);

const VIEW_MOTION_PROPS = {
  variants: {
    visible: {
      opacity: 1,
    },
    hidden: {
      opacity: 0,
    },
  },
  initial: 'hidden',
  animate: 'visible',
  exit: 'hidden',
  transition: {
    duration: 0.5,
    ease: 'linear',
  },
};

/** Shown instead of the welcome view while a connect the user didn't press Start for is under
 * way. Its content fades in late, so a quick connect shows nothing at all. */
function ConnectingView({ ref, className }: React.ComponentProps<'div'>) {
  return (
    <div ref={ref} className={className} role="status" aria-live="polite">
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.4, duration: 0.3 }}
        className="text-muted-foreground flex flex-col items-center gap-3 text-sm"
      >
        <Loader2Icon aria-hidden="true" className="size-6 animate-spin" />
        Connecting…
      </motion.div>
    </div>
  );
}

const MotionConnectingView = motion.create(ConnectingView);

interface ViewControllerProps {
  appConfig: AppConfig;
  /** `fullscreen` covers the viewport; `panel` fills its (positioned) container, e.g. the chat
   * bubble's panel. */
  variant?: 'fullscreen' | 'panel';
  /** A connect started on the user's behalf (the chat bubble opening) is under way: show a
   * neutral connecting state, not the Start call screen. */
  autoConnecting?: boolean;
}

export function ViewController({
  appConfig,
  variant = 'fullscreen',
  autoConnecting = false,
}: ViewControllerProps) {
  const { connection, start } = useVoiceSession();
  const visitorId = useVisitorId();
  const isConnected = connection === 'connected';
  const isPanel = variant === 'panel';
  const showConnecting = !isConnected && autoConnecting;

  return (
    <AnimatePresence mode="wait">
      {/* Connecting (started automatically) */}
      {showConnecting && (
        <MotionConnectingView
          key="connecting"
          initial={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2, ease: 'linear' }}
          className={cn(isPanel && 'grid h-full place-content-center')}
        />
      )}
      {/* Welcome view */}
      {!isConnected && !showConnecting && (
        <MotionWelcomeView
          key="welcome"
          {...VIEW_MOTION_PROPS}
          startButtonText={appConfig.startButtonText}
          connecting={connection === 'connecting'}
          // The mic turns on once the call is up (the voice session does it); a refused mic only
          // shows a notice and text chat keeps working. A failed or busy start is toasted
          // (hooks/useAgentErrors).
          onStartCall={() => void start({ channel: 'inbound', visitorId: visitorId ?? undefined })}
          className={cn(isPanel && 'grid h-full place-content-center px-4')}
        />
      )}
      {/* Call view */}
      {isConnected && (
        <MotionCallView
          key="call-view"
          {...VIEW_MOTION_PROPS}
          supportsChatInput={appConfig.supportsChatInput}
          companyName={appConfig.companyName}
          className={isPanel ? 'absolute inset-0' : 'fixed inset-0'}
        />
      )}
    </AnimatePresence>
  );
}
