'use client';

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { useVoiceSession } from '@/components/voice/voice-session-provider';
import { useVisitorId } from '@/lib/visitor-id';

/** The panel's element id, for `aria-controls`. */
export const CHAT_PANEL_ID = 'chat-bubble-panel';

interface ChatBubbleContextValue {
  /**
   * Whether the chat panel is showing; only ever during a call. A closed panel is hidden, never
   * unmounted.
   */
  isOpen: boolean;
  /** Shows the panel of the call in progress (no-op outside a call). */
  open: () => void;
  /** Starts a call and shows the panel once it's connected; during a call, just shows it. */
  startCall: () => void;
  /** A call started by startCall() is connecting: the launcher shows a spinner. */
  autoConnecting: boolean;
  /** Hides the panel; the call keeps running. */
  close: () => void;
  /**
   * Whether the panel fills the viewport (from `sm` up; below it the panel is always a sheet).
   * Always true during a call: the call has no docked size.
   */
  isFullscreen: boolean;
  toggleFullscreen: () => void;
  /**
   * Back to the docked panel size, e.g. when a listing card opens its page behind the chat.
   * During a call, which is always fullscreen, it minimises the panel instead (the call goes on).
   */
  exitFullscreen: () => void;
  /** This browser's anonymous visitor id (null until mounted), for the chat history. */
  visitorId: string | null;
  isConnected: boolean;
}

const ChatBubbleContext = createContext<ChatBubbleContextValue | null>(null);

/**
 * Owns the public site's agent session and the bubble's open state. It wraps the (site) layout's
 * children and the ChatBubble as a plain context provider, so pages never remount and the call
 * survives client navigation between public pages.
 */
export function ChatBubbleProvider({ children }: { children: React.ReactNode }) {
  const { connection, start } = useVoiceSession();
  const visitorId = useVisitorId();
  const [isOpen, setIsOpen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const open = useCallback(() => setIsOpen(true), []);
  const close = useCallback(() => setIsOpen(false), []);
  const isConnected = connection === 'connected';
  const autoConnecting = connection === 'connecting';
  const startCall = useCallback(() => {
    if (connection === 'connecting' || connection === 'connected') {
      setIsOpen(true);
      return;
    }
    // The panel opens once connected (effect below), so the docked Start call screen never
    // shows in between; meanwhile the launcher shows a spinner. A call that cannot start is
    // toasted (hooks/useAgentErrors).
    void start({ channel: 'inbound', visitorId: visitorId ?? undefined });
  }, [connection, start, visitorId]);

  // Connected: show the call. Disconnected (the call ended): close the panel, so the launcher
  // goes back to the phone icon instead of leaving the Start call screen up.
  const wasConnected = useRef(false);
  useEffect(() => {
    if (!isConnected) {
      setIsOpen(false);
      setIsFullscreen(false);
    } else if (!wasConnected.current) {
      setIsOpen(true);
    }
    wasConnected.current = isConnected;
  }, [isConnected]);
  const toggleFullscreen = useCallback(() => setIsFullscreen((fullscreen) => !fullscreen), []);
  const exitFullscreen = useCallback(() => {
    if (isConnected) setIsOpen(false);
    else setIsFullscreen(false);
  }, [isConnected]);

  const value = useMemo<ChatBubbleContextValue>(
    () => ({
      // The panel only shows during a call (also covers the render before the effect closes it).
      isOpen: isOpen && isConnected,
      open,
      startCall,
      autoConnecting,
      close,
      isFullscreen: isFullscreen || isConnected,
      toggleFullscreen,
      exitFullscreen,
      visitorId,
      isConnected,
    }),
    [
      isOpen,
      open,
      startCall,
      autoConnecting,
      close,
      isFullscreen,
      toggleFullscreen,
      exitFullscreen,
      visitorId,
      isConnected,
    ]
  );

  return <ChatBubbleContext.Provider value={value}>{children}</ChatBubbleContext.Provider>;
}

/** The bubble's context, or null outside the public site (e.g. the standalone /chat page). */
export function useOptionalChatBubble(): ChatBubbleContextValue | null {
  return useContext(ChatBubbleContext);
}

export function useChatBubble(): ChatBubbleContextValue {
  const context = useContext(ChatBubbleContext);
  if (!context) throw new Error('useChatBubble must be used inside <ChatBubbleProvider>');
  return context;
}
