import { describe, expect, it } from 'vitest';
import {
  BUSY_TEXT,
  PREPARING_TEXT,
  SERVICE_ENDED_TEXT,
  VOICE_DOWN_TEXT,
  callNotice,
  statusLabel,
} from './status';

describe('statusLabel', () => {
  it('names what the agent is doing while connected', () => {
    expect(statusLabel('connected', 'speaking')).toBe('Speaking…');
    expect(statusLabel('connected', 'thinking')).toBe('Thinking…');
    expect(statusLabel('connected', 'listening')).toBe('Listening…');
    expect(statusLabel('connected', 'idle')).toBe('Connecting…');
  });

  it('says the agent is getting ready while the models load', () => {
    expect(statusLabel('connected', 'idle', true)).toBe(PREPARING_TEXT);
    expect(statusLabel('ended', 'idle', true)).toBe('Call ended');
  });

  it('says so while the call is being set up or after it ended', () => {
    expect(statusLabel('connecting', 'idle')).toBe('Connecting…');
    expect(statusLabel('ended', 'idle')).toBe('Call ended');
    expect(statusLabel('error', 'idle')).toBe('Call ended');
    expect(statusLabel('busy', 'idle')).toBe('Call ended');
    expect(statusLabel('service_ended', 'idle')).toBe('Call ended');
  });
});

describe('callNotice', () => {
  it('explains a busy line and a voice service that is down, in Bangla', () => {
    expect(callNotice('busy')).toBe(BUSY_TEXT);
    expect(callNotice('busy', 'এজেন্ট এখনো প্রস্তুত নয়')).toBe('এজেন্ট এখনো প্রস্তুত নয়');
    expect(BUSY_TEXT).toBe('আমাদের এজেন্ট এখন অন্য কলে আছেন, একটু পরে আবার চেষ্টা করুন।');
    expect(callNotice('error')).toBe(VOICE_DOWN_TEXT);
    expect(VOICE_DOWN_TEXT).toBe('ভয়েস সার্ভিস চালু নেই');
  });

  it('says neutrally that the call ended when the service ended it', () => {
    expect(callNotice('service_ended')).toBe(SERVICE_ENDED_TEXT);
    expect(SERVICE_ENDED_TEXT).toBe('কলটি শেষ হয়েছে।');
  });

  it('has nothing to say otherwise', () => {
    for (const connection of ['idle', 'connecting', 'connected', 'ended'] as const) {
      expect(callNotice(connection)).toBeNull();
    }
  });
});
