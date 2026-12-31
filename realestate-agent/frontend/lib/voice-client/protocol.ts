// Wire protocol of the voice service (realestate-agent/voice, WebSocket /ws?ticket=). The names are the
// playground's (voice-agent/web/src/protocol.ts); only the events and commands the call UI uses are typed.

export type VoiceChannel = 'inbound' | 'coldcall' | 'followup';
export type AgentState = 'idle' | 'listening' | 'thinking' | 'speaking';

export interface OutputFormat {
  sample_rate: number;
  channels: number;
  encoding: 'pcm_s16le';
}

export type ServerEvent =
  // The models are loading (a changed voice or LLM): the call starts by itself once they are.
  | { type: 'preparing' }
  | { type: 'config'; output_format?: OutputFormat | null }
  | { type: 'status'; state: AgentState }
  | { type: 'user_partial'; text: string }
  | { type: 'user_transcript'; text: string; turn_id: number | null; ignored?: boolean }
  | { type: 'assistant_start'; turn_id: number }
  | { type: 'assistant_delta'; text: string }
  | { type: 'assistant_segment'; turn_id: number; text: string; at_s: number | null }
  | { type: 'assistant_done'; text: string; interrupted: boolean; heard: string | null }
  | { type: 'barge_in'; turn_id: number }
  | { type: 'error'; code: string; message: string }
  // Real-estate events (payloads are wrapped: {type, items} / {type, card} / {type, form}).
  | { type: 'shortlist'; items: unknown[] }
  | { type: 'listing_focus'; card: unknown }
  | { type: 'booking_form'; form: { form_id: string; [key: string]: unknown } }
  | { type: 'booking_form_result'; ok: boolean; errors: Record<string, string> }
  | { type: 'end_call'; reason?: string };

export type ClientCommand =
  | { type: 'ping' }
  | { type: 'start_listening' }
  | { type: 'stop_listening' }
  | { type: 'stop_speaking' }
  | { type: 'send_text'; text: string }
  | { type: 'playback_started'; turn_id: number }
  | { type: 'playback_cut'; turn_id: number; heard: string }
  // The website page the caller has open: a listing id, '' once they leave it (voice/revoice/call.py).
  | { type: 'viewing'; property_id: string }
  // The booking commands carry their fields under `values` (form_id included), as voice/revoice/call.py reads them.
  | { type: 'booking_form_submit'; values: Record<string, unknown> }
  | { type: 'booking_form_confirm'; values: { form_id: string } }
  | { type: 'booking_form_edit'; values: { form_id: string } };

/** Close codes the server uses (voice/revoice/app.py). */
export const CLOSE_BUSY = 1013;
export const CLOSE_BAD_TICKET = 4401;
/** The service ended the call itself (a model switch): shown as a neutral "call ended". */
export const CLOSE_SERVICE_ENDED = 4000;
