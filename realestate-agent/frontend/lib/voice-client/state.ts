import type { AgentState, ServerEvent } from './protocol';
import { CLOSE_BAD_TICKET, CLOSE_BUSY, CLOSE_SERVICE_ENDED } from './protocol';

/** service_ended: the voice service ended the call itself (e.g. a model switch), not the visitor or agent. */
export type Connection =
  | 'idle'
  | 'connecting'
  | 'connected'
  | 'busy'
  | 'error'
  | 'ended'
  | 'service_ended';

export interface TranscriptItem {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  final: boolean;
}

export interface VoiceState {
  connection: Connection;
  agentState: AgentState;
  transcript: TranscriptItem[];
  micOn: boolean;
  /** The last error the server (or the ticket request) reported, for display. */
  error: string | null;
  /**
   * The call is up on a voice slot (its config event came). The socket opens before the server
   * looks for a free slot, so until then a busy error means no free slot; after it, never.
   */
  callStarted: boolean;
  /** The call waits for the voice service to load its models. */
  preparing: boolean;
}

export type Action =
  | { kind: 'server'; event: ServerEvent }
  | { kind: 'connecting' }
  | { kind: 'opened' }
  | { kind: 'closed'; code: number }
  | { kind: 'failed'; message: string }
  /** A problem that leaves the call up (e.g. the mic was refused: typing still works). */
  | { kind: 'notice'; message: string }
  | { kind: 'mic'; on: boolean }
  | { kind: 'hung_up' };

export const initialState: VoiceState = {
  connection: 'idle',
  agentState: 'idle',
  transcript: [],
  micOn: false,
  error: null,
  callStarted: false,
  preparing: false,
};

function last(items: TranscriptItem[]): TranscriptItem | undefined {
  return items[items.length - 1];
}

/** The id of the next item: transcripts only grow within a call, so the count is unique. */
function add(
  items: TranscriptItem[],
  role: TranscriptItem['role'],
  text: string,
  final: boolean
): TranscriptItem[] {
  return [...items, { id: `${role[0]}${items.length + 1}`, role, text, final }];
}

function replaceLast(items: TranscriptItem[], patch: Partial<TranscriptItem>): TranscriptItem[] {
  return items.map((m, i) => (i === items.length - 1 ? { ...m, ...patch } : m));
}

/** The assistant item still being spoken (the last one, not final). */
function openAssistant(items: TranscriptItem[]): TranscriptItem | undefined {
  const m = last(items);
  return m && m.role === 'assistant' && !m.final ? m : undefined;
}

function applyServer(state: VoiceState, e: ServerEvent): VoiceState {
  const items = state.transcript;
  switch (e.type) {
    case 'config':
      return { ...state, callStarted: true, preparing: false };
    case 'preparing':
      return { ...state, preparing: true };
    case 'status':
      return { ...state, agentState: e.state };
    case 'user_partial': {
      const m = last(items);
      const open = m && m.role === 'user' && !m.final;
      return {
        ...state,
        transcript: open ? replaceLast(items, { text: e.text }) : add(items, 'user', e.text, false),
      };
    }
    case 'user_transcript': {
      // A turn the agent ignored is not part of the conversation.
      const m = last(items);
      const open = m && m.role === 'user' && !m.final;
      if (e.ignored) return open ? { ...state, transcript: items.slice(0, -1) } : state;
      return {
        ...state,
        transcript: open
          ? replaceLast(items, { text: e.text, final: true })
          : add(items, 'user', e.text, true),
      };
    }
    case 'assistant_start':
    case 'assistant_delta':
      // Opens the reply's bubble; its text arrives sentence by sentence.
      return openAssistant(items)
        ? state
        : { ...state, transcript: add(items, 'assistant', '', false) };
    case 'assistant_segment': {
      const cur = openAssistant(items);
      if (!cur) return { ...state, transcript: add(items, 'assistant', e.text.trim(), false) };
      const text = cur.text ? `${cur.text} ${e.text.trim()}` : e.text.trim();
      return { ...state, transcript: replaceLast(items, { text }) };
    }
    case 'assistant_done': {
      const cur = openAssistant(items);
      if (!cur) {
        return e.text ? { ...state, transcript: add(items, 'assistant', e.text, true) } : state;
      }
      // Interrupted: only what was heard; else the whole reply.
      const text = e.interrupted ? (e.heard ?? cur.text) : e.text || cur.text;
      return { ...state, transcript: replaceLast(items, { text, final: true }) };
    }
    case 'error':
      // No free slot: only while the call is being set up. Mid-call, nothing ends the call on "busy".
      if (e.code === 'busy' && !state.callStarted)
        return { ...state, connection: 'busy', error: e.message };
      return { ...state, error: e.message };
    default:
      return state;
  }
}

export function reducer(state: VoiceState, action: Action): VoiceState {
  switch (action.kind) {
    case 'server':
      return applyServer(state, action.event);
    case 'connecting':
      return { ...initialState, connection: 'connecting' };
    case 'opened':
      return { ...state, connection: 'connected' };
    case 'closed': {
      const base = { ...state, agentState: 'idle' as const, micOn: false, preparing: false };
      // The busy error is followed by 1013; keep "busy" (and its message) instead of "ended".
      if (state.connection === 'busy' || (action.code === CLOSE_BUSY && !state.callStarted))
        return { ...base, connection: 'busy' };
      if (action.code === CLOSE_SERVICE_ENDED) return { ...base, connection: 'service_ended' };
      if (action.code === CLOSE_BAD_TICKET) {
        return {
          ...base,
          connection: 'error',
          error: state.error ?? 'The call ticket was rejected.',
        };
      }
      return { ...base, connection: state.connection === 'error' ? 'error' : 'ended' };
    }
    case 'failed':
      return {
        ...state,
        connection: 'error',
        error: action.message,
        agentState: 'idle',
        micOn: false,
      };
    case 'notice':
      return { ...state, error: action.message };
    case 'mic':
      return { ...state, micOn: action.on };
    case 'hung_up':
      return { ...state, connection: 'ended', agentState: 'idle', micOn: false };
  }
}
