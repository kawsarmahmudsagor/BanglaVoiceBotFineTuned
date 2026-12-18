import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ServerEvent } from './protocol';
import { type VoiceState, initialState, reducer } from './state';
import { HEARTBEAT_MS, VoiceSocket } from './ws';

class FakeWebSocket {
  static OPEN = 1;
  static last: FakeWebSocket;
  readyState = 1;
  binaryType = '';
  sent: (string | Uint8Array)[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: unknown }) => void) | null = null;
  onclose: ((e: { code: number }) => void) | null = null;
  constructor(public url: string) {
    FakeWebSocket.last = this;
  }
  send(data: string | Uint8Array) {
    this.sent.push(data);
  }
  close() {
    this.readyState = 3;
  }
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal('WebSocket', FakeWebSocket);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function connect() {
  let state: VoiceState = reducer(initialState, { kind: 'connecting' });
  const audio: ArrayBuffer[] = [];
  const socket = new VoiceSocket('ws://x/voice/ws?ticket=t', {
    onOpen: () => (state = reducer(state, { kind: 'opened' })),
    onClose: (code) => (state = reducer(state, { kind: 'closed', code })),
    onEvent: (event: ServerEvent) => (state = reducer(state, { kind: 'server', event })),
    onAudio: (buf) => audio.push(buf),
  });
  const ws = FakeWebSocket.last;
  return { socket, ws, audio, state: () => state };
}

describe('VoiceSocket', () => {
  it('a busy error followed by close 1013 leaves the connection busy', () => {
    const c = connect();
    c.ws.onopen?.();
    expect(c.state().connection).toBe('connected');
    c.ws.onmessage?.({
      data: JSON.stringify({ type: 'error', code: 'busy', message: 'try later' }),
    });
    expect(c.state().connection).toBe('busy');
    c.ws.onclose?.({ code: 1013 });
    expect(c.state().connection).toBe('busy');
    expect(c.state().error).toBe('try later');
  });

  it('a rejected ticket (4401) is an error, a normal close ends the call', () => {
    const bad = connect();
    bad.ws.onopen?.();
    bad.ws.onclose?.({ code: 4401 });
    expect(bad.state().connection).toBe('error');
    const ok = connect();
    ok.ws.onopen?.();
    ok.ws.onclose?.({ code: 1000 });
    expect(ok.state().connection).toBe('ended');
  });

  it('pings every 10 s while open and stops after close', () => {
    const c = connect();
    c.ws.onopen?.();
    expect(c.ws.sent).toEqual([]);
    vi.advanceTimersByTime(HEARTBEAT_MS);
    expect(c.ws.sent).toEqual([JSON.stringify({ type: 'ping' })]);
    vi.advanceTimersByTime(2 * HEARTBEAT_MS);
    expect(c.ws.sent).toHaveLength(3);
    c.ws.onclose?.({ code: 1000 });
    vi.advanceTimersByTime(HEARTBEAT_MS);
    expect(c.ws.sent).toHaveLength(3);
  });

  it('routes binary frames to the audio handler and ignores malformed JSON', () => {
    const c = connect();
    c.ws.onopen?.();
    const pcm = new Int16Array([1, 2, 3]).buffer;
    c.ws.onmessage?.({ data: pcm });
    c.ws.onmessage?.({ data: 'not json' });
    expect(c.audio).toEqual([pcm]);
    expect(c.state().connection).toBe('connected');
  });

  it('sends commands as JSON and mic audio as binary, only while open', () => {
    const c = connect();
    c.ws.onopen?.();
    c.socket.send({ type: 'start_listening' });
    const frame = new Int16Array(4);
    c.socket.sendAudio(frame);
    expect(c.ws.sent).toEqual([JSON.stringify({ type: 'start_listening' }), frame]);
    c.ws.readyState = 3;
    c.socket.send({ type: 'stop_listening' });
    expect(c.ws.sent).toHaveLength(2);
  });
});
