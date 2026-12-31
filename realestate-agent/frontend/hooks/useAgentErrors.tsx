import { ReactNode, useEffect } from 'react';
import { toast as sonnerToast } from 'sonner';
import { WarningIcon } from '@phosphor-icons/react';
import { HICCUP_CODES, HICCUP_TEXT, callNotice } from '@/components/app/call/status';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { useVoiceSession } from '@/components/voice/voice-session-provider';

interface ToastProps {
  title: ReactNode;
  description?: ReactNode;
}

function toastAlert(toast: ToastProps) {
  const { title, description } = toast;

  return sonnerToast.custom(
    (id) => (
      <Alert onClick={() => sonnerToast.dismiss(id)} className="bg-accent w-full md:w-[364px]">
        <WarningIcon weight="bold" />
        <AlertTitle>{title}</AlertTitle>
        {description && <AlertDescription>{description}</AlertDescription>}
      </Alert>
    ),
    { duration: 10_000 }
  );
}

/**
 * Tells the visitor when something goes wrong: a call that could not start (busy line, voice service
 * down), a reply the agent could not produce (the call stays up) and a refused microphone. Needs a
 * VoiceSessionProvider above it. `connectionNotices: false` leaves a busy line / down service to
 * the caller (the incoming-call page retries a busy line quietly and shows its own failure).
 */
export function useAgentErrors({ connectionNotices = true }: { connectionNotices?: boolean } = {}) {
  const { subscribe, connection, error } = useVoiceSession();

  // A failed tts/llm turn is only a hiccup; any other server error shows its own message. A busy
  // line is reported through the connection below.
  useEffect(
    () =>
      subscribe('error', (ev: { code: string; message: string }) => {
        if (ev.code === 'busy') return;
        if (HICCUP_CODES.has(ev.code)) toastAlert({ title: HICCUP_TEXT });
        else toastAlert({ title: ev.message });
      }),
    [subscribe]
  );

  useEffect(() => {
    const notice = callNotice(connection, error);
    if (connectionNotices && notice) toastAlert({ title: notice });
    // Once per connection change: the message comes with it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connection, connectionNotices]);

  // The session's own notice for a refused or missing mic (its text starts with "Microphone"):
  // typing still works.
  useEffect(() => {
    if (connection === 'connected' && error?.startsWith('Microphone')) {
      sonnerToast.warning('Microphone is off', {
        description: `${error} You can keep chatting by text.`,
      });
    }
  }, [connection, error]);
}
