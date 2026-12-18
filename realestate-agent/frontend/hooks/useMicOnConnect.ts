import { useEffect, useRef } from 'react';
import { toast } from 'sonner';
import { useSessionContext } from '@livekit/components-react';

/**
 * Turns the microphone on each time the session connects. Sessions start with the mic off
 * because enabling it inside `start()` makes a denied permission reject the whole connect;
 * here a denial only shows a toast and text chat keeps working.
 */
export function useMicOnConnect() {
  const { isConnected, room } = useSessionContext();
  const wasConnectedRef = useRef(false);

  useEffect(() => {
    const wasConnected = wasConnectedRef.current;
    wasConnectedRef.current = isConnected;
    if (!isConnected || wasConnected) return;

    // Audio capture constraints:
    // - autoGainControl: false -> Prevents boosting room noise; lets the agent tell
    //   the customer from background chatter by physical proximity / loudness.
    // - echoCancellation: true -> Cancels speaker feedback so the agent does not hear itself.
    // - noiseSuppression: true -> Enables browser-level DSP noise cancellation for steady ambient noise.
    // - voiceIsolation: true -> Enables hardware/OS-level neural voice isolation where supported by browser/OS.
    const audioCaptureOptions = {
      autoGainControl: false,
      echoCancellation: true,
      noiseSuppression: true,
      voiceIsolation: true,
      channelCount: 1,
    };
    room.options.audioCaptureDefaults = {
      ...room.options.audioCaptureDefaults,
      ...audioCaptureOptions,
    };
    room.localParticipant
      .setMicrophoneEnabled(true, audioCaptureOptions)
      .catch((error: unknown) => {
        console.warn('Could not turn on the microphone:', error);
        toast.warning('Microphone is off', {
          description:
            'We couldn’t use your microphone. You can keep chatting by text, or allow it and turn the mic on.',
        });
      });
  }, [isConnected, room]);
}
