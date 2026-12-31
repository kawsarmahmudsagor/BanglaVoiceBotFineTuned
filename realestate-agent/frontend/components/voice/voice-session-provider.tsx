'use client';

import {
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useReducer,
  useRef,
  useState,
} from 'react';
import {
  type Mic,
  createExclusive,
  createPlayer,
  startCapture,
  startMic,
} from '@/lib/voice-client/audio';
import { Playback } from '@/lib/voice-client/playback';
import type {
  AgentState,
  ClientCommand,
  ServerEvent,
  VoiceChannel,
} from '@/lib/voice-client/protocol';
import {
  type Connection,
  type TranscriptItem,
  initialState,
  reducer,
} from '@/lib/voice-client/state';
import { VoiceSocket, socketUrl } from '@/lib/voice-client/ws';

export type { VoiceChannel } from '@/lib/voice-client/protocol';
export type { Connection, TranscriptItem } from '@/lib/voice-client/state';

// Same default as api-client.ts: same-origin /backend, proxied to FastAPI by next.config.ts.
const FASTAPI_URL = process.env.NEXT_PUBLIC_FASTAPI_URL || '/backend';
const LEVEL_POLL_MS = 100;

// The event payloads differ per type; subscribers narrow them (see lib/voice-events.ts).
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type EventListener = (ev: any) => void;

export interface StartOptions {
  channel: VoiceChannel;
  visitorId?: string;
  callScheduleId?: string;
}

export interface VoiceSessionValue {
  connection: Connection;
  agentState: AgentState;
  transcript: TranscriptItem[];
  micOn: boolean;
  setMic(on: boolean): void;
  /** Whether the agent's voice plays on the speakers; each call starts with it on. */
  speakerOn: boolean;
  setSpeaker(on: boolean): void;
  sendText(text: string): void;
  start(opts: StartOptions): Promise<void>;
  hangUp(): void;
  levels: { mic: number; agent: number };
  /** Raw command to the voice service (booking form actions). */
  send(cmd: ClientCommand): void;
  /** Called for every server event of this type, after the session state has been updated. */
  subscribe(type: string, fn: EventListener): () => void;
  /** The call waits for the voice service to load its models. */
  preparing: boolean;
  /** The last error message to show (busy / ticket / server error), or null. */
  error: string | null;
}

export const VoiceSessionContext = createContext<VoiceSessionValue | null>(null);

export function useVoiceSession(): VoiceSessionValue {
  const value = useContext(VoiceSessionContext);
  if (!value) throw new Error('useVoiceSession must be used inside <VoiceSessionProvider>');
  return value;
}

async function fetchTicket(opts: StartOptions): Promise<{ ticket: string; auto_gain?: boolean }> {
  const res = await fetch(`${FASTAPI_URL}/api/voice/ticket`, {
    method: 'POST',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      channel: opts.channel,
      visitor_id: opts.visitorId,
      call_schedule_id: opts.callScheduleId,
    }),
  });
  if (!res.ok) throw new Error(`Could not start the call (${res.status}).`);
  return (await res.json()) as { ticket: string; auto_gain?: boolean };
}

export function VoiceSessionProvider({ children }: { children: ReactNode }) {
  const [state, dispatch] = useReducer(reducer, initialState);
  const [levels, setLevels] = useState({ mic: 0, agent: 0 });
  const [speakerOn, setSpeakerOn] = useState(true);
  const socket = useRef<VoiceSocket | null>(null);
  const player = useRef<Playback | null>(null);
  const mic = useRef<Mic | null>(null);
  const turnId = useRef<number | null>(null);
  const ackedTurn = useRef<number | null>(null);
  const heardText = useRef('');
  // A second click while the permission prompt is open would start a second capture.
  const micExclusive = useRef(createExclusive()).current;
  // Bumped when the mic is switched off or the call ends: a capture still starting is stopped at once.
  const micGen = useRef(0);
  const listeners = useRef(new Map<string, Set<EventListener>>());
  const startingRef = useRef(false);
  // Whether this call's mic may even its levels out (not with speaker isolation).
  const autoGain = useRef(true);
  // Bumped by hangUp: a ticket fetch still running then must not open a socket.
  const startGen = useRef(0);
  const stateRef = useRef(state);
  stateRef.current = state;

  const send = useCallback((cmd: ClientCommand) => socket.current?.send(cmd), []);

  const subscribe = useCallback((type: string, fn: EventListener) => {
    let set = listeners.current.get(type);
    if (!set) listeners.current.set(type, (set = new Set()));
    set.add(fn);
    return () => {
      set.delete(fn);
    };
  }, []);

  const stopMic = useCallback(() => {
    micGen.current++;
    mic.current?.stop();
    mic.current = null;
  }, []);

  const closeAudio = useCallback(() => {
    stopMic();
    player.current?.close();
    player.current = null;
  }, [stopMic]);

  // The one speaker of the call, created on first use (audio or a config event).
  const speaker = useCallback((): Playback => {
    if (!player.current) {
      player.current = new Playback((format) =>
        createPlayer(format, () => {
          // The browser actually started playing this turn (stage timing on the server).
          const id = turnId.current;
          if (id == null || ackedTurn.current === id) return;
          ackedTurn.current = id;
          socket.current?.send({ type: 'playback_started', turn_id: id });
        })
      );
    }
    return player.current;
  }, []);

  const setSpeaker = useCallback(
    (on: boolean) => {
      setSpeakerOn(on);
      speaker().setMuted(!on);
    },
    [speaker]
  );

  const startCaptureNow = useCallback(async () => {
    const s = socket.current;
    if (!s) return;
    const gen = micGen.current;
    try {
      const started = await startCapture(
        () => startMic((pcm) => s.sendAudio(pcm), autoGain.current),
        () => micGen.current === gen && socket.current === s
      );
      if (!started) return;
      mic.current = started;
    } catch (err) {
      const denied =
        err instanceof DOMException &&
        (err.name === 'NotAllowedError' || err.name === 'SecurityError');
      dispatch({
        kind: 'notice',
        message: denied
          ? 'Microphone permission denied.'
          : `Microphone unavailable (${err instanceof Error ? err.message : String(err)}).`,
      });
      return;
    }
    s.send({ type: 'start_listening' });
    dispatch({ kind: 'mic', on: true });
  }, []);

  const setMic = useCallback(
    (on: boolean) => {
      void micExclusive(async () => {
        player.current?.resume();
        if (on) {
          if (mic.current || stateRef.current.connection !== 'connected') return;
          await startCaptureNow();
        } else {
          stopMic();
          socket.current?.send({ type: 'stop_listening' });
          dispatch({ kind: 'mic', on: false });
        }
      });
    },
    [micExclusive, startCaptureNow, stopMic]
  );

  const teardown = useCallback(() => {
    socket.current?.close();
    socket.current = null;
    closeAudio();
    turnId.current = null;
    ackedTurn.current = null;
  }, [closeAudio]);

  const handleEvent = useCallback(
    (e: ServerEvent) => {
      if (e.type === 'config' && e.output_format) speaker().announce(e.output_format);
      const newTurn =
        e.type === 'user_transcript' && !e.ignored && e.turn_id != null
          ? e.turn_id
          : e.type === 'assistant_start'
            ? e.turn_id
            : null;
      if (newTurn != null) {
        turnId.current = newTurn;
        heardText.current = '';
      }
      if (e.type === 'assistant_segment')
        heardText.current = `${heardText.current} ${e.text.trim()}`.trim();
      if (e.type === 'barge_in' && e.turn_id === turnId.current) {
        // Silence the speakers and tell the server what the caller had been sent so far.
        player.current?.flush();
        socket.current?.send({
          type: 'playback_cut',
          turn_id: e.turn_id,
          heard: heardText.current,
        });
      }
      dispatch({ kind: 'server', event: e });
      listeners.current.get(e.type)?.forEach((fn) => fn(e));
    },
    [speaker]
  );

  const start = useCallback(
    async (opts: StartOptions) => {
      if (startingRef.current) return;
      const phase = stateRef.current.connection;
      if (phase === 'connecting' || phase === 'connected') return;
      startingRef.current = true;
      const gen = startGen.current;
      teardown();
      dispatch({ kind: 'connecting' });
      setSpeakerOn(true); // the new call's speaker is a new, unmuted Playback
      try {
        const { ticket, auto_gain } = await fetchTicket(opts);
        if (startGen.current !== gen) return; // hung up while the ticket was on its way
        autoGain.current = auto_gain ?? true;
        const s = new VoiceSocket(socketUrl(ticket), {
          onOpen: () => {
            dispatch({ kind: 'opened' });
            void micExclusive(startCaptureNow);
          },
          onClose: (code) => {
            if (socket.current !== s) return;
            socket.current = null;
            closeAudio();
            dispatch({ kind: 'closed', code });
          },
          onEvent: handleEvent,
          onAudio: (buf) => speaker().push(buf),
        });
        socket.current = s;
      } catch (err) {
        if (startGen.current === gen) {
          dispatch({ kind: 'failed', message: err instanceof Error ? err.message : String(err) });
        }
      } finally {
        if (startGen.current === gen) startingRef.current = false;
      }
    },
    [teardown, closeAudio, handleEvent, speaker, micExclusive, startCaptureNow]
  );

  const hangUp = useCallback(() => {
    startGen.current++;
    startingRef.current = false;
    teardown();
    dispatch({ kind: 'hung_up' });
  }, [teardown]);

  const sendText = useCallback((text: string) => {
    player.current?.resume();
    socket.current?.send({ type: 'send_text', text });
  }, []);

  // Voice levels for the call UI, polled while a call is up.
  useEffect(() => {
    if (state.connection !== 'connected') {
      setLevels({ mic: 0, agent: 0 });
      return;
    }
    const timer = setInterval(
      () => setLevels({ mic: mic.current?.level() ?? 0, agent: player.current?.level() ?? 0 }),
      LEVEL_POLL_MS
    );
    return () => clearInterval(timer);
  }, [state.connection]);

  // Leaving the page ends the call.
  useEffect(() => teardown, [teardown]);

  const value = useMemo<VoiceSessionValue>(
    () => ({
      connection: state.connection,
      agentState: state.agentState,
      transcript: state.transcript,
      micOn: state.micOn,
      preparing: state.preparing,
      error: state.error,
      speakerOn,
      setSpeaker,
      setMic,
      sendText,
      start,
      hangUp,
      levels,
      send,
      subscribe,
    }),
    [state, levels, speakerOn, setSpeaker, setMic, sendText, start, hangUp, send, subscribe]
  );

  return <VoiceSessionContext.Provider value={value}>{children}</VoiceSessionContext.Provider>;
}
