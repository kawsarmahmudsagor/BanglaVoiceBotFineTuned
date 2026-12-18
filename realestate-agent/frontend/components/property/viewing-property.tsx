'use client';

import { useEffect } from 'react';
import { useChatBubble } from '@/components/chat-bubble/chat-bubble-context';
import { useVoiceSession } from '@/components/voice/voice-session-provider';

/**
 * Tells the agent which listing this page shows: sends the `viewing` command while a call is
 * connected, and an empty id when the page goes away. The agent keeps the last one, so it doesn't
 * matter whether the page or the call came first.
 */
export function ViewingProperty({ id }: { id: string }) {
  const { isConnected } = useChatBubble();
  const { send } = useVoiceSession();

  useEffect(() => {
    if (!isConnected) return;
    send({ type: 'viewing', property_id: id });
    return () => send({ type: 'viewing', property_id: '' });
  }, [send, isConnected, id]);

  return null;
}
