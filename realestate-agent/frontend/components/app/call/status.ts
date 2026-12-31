import type { AgentState } from '@/lib/voice-client/protocol';
import type { Connection } from '@/lib/voice-client/state';

/** Shown when every voice slot is taken (the busy event). */
export const BUSY_TEXT = 'আমাদের এজেন্ট এখন অন্য কলে আছেন, একটু পরে আবার চেষ্টা করুন।';
/** While the voice service loads its models; the call then starts by itself. */
export const PREPARING_TEXT = 'এজেন্ট প্রস্তুত হচ্ছে…';
/** Shown when the voice service ended the call itself (e.g. a model switch): neutral, not the busy line. */
export const SERVICE_ENDED_TEXT = 'কলটি শেষ হয়েছে।';
/** Shown when the call could not be set up (the voice service is not running or refused the ticket). */
export const VOICE_DOWN_TEXT = 'ভয়েস সার্ভিস চালু নেই';
/** A tts/llm failure mid-call: the call stays connected, the agent just missed a reply. */
export const HICCUP_TEXT = 'একটু সমস্যা হয়েছে…';
/** Error event codes that are only a hiccup. */
export const HICCUP_CODES: ReadonlySet<string> = new Set(['tts_error', 'tts_failed', 'llm_error']);

/** What the call screen says under the agent's name. */
export function statusLabel(connection: Connection, state: AgentState, preparing = false): string {
  if (connection === 'connected' && preparing) return PREPARING_TEXT;
  switch (connection) {
    case 'ended':
    case 'service_ended':
    case 'error':
    case 'busy':
      return 'Call ended';
    case 'connected':
      switch (state) {
        case 'speaking':
          return 'Speaking…';
        case 'thinking':
          return 'Thinking…';
        case 'listening':
          return 'Listening…';
        default:
          return 'Connecting…';
      }
    default:
      return 'Connecting…';
  }
}

/**
 * Why a call is not up, for the screen the visitor is left on; null when there is nothing to explain.
 * No free slot has two reasons, another call or models that are not loaded: the service's message says which.
 */
export function callNotice(connection: Connection, message?: string | null): string | null {
  if (connection === 'busy') return message || BUSY_TEXT;
  if (connection === 'service_ended') return SERVICE_ENDED_TEXT;
  if (connection === 'error') return VOICE_DOWN_TEXT;
  return null;
}
