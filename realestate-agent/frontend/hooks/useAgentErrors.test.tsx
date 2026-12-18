// @vitest-environment jsdom
import { type ReactNode, createElement } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, render, renderHook } from '@testing-library/react';
import { HICCUP_TEXT, VOICE_DOWN_TEXT } from '@/components/app/call/status';
import {
  VoiceSessionContext,
  type VoiceSessionValue,
} from '@/components/voice/voice-session-provider';
import { useAgentErrors } from './useAgentErrors';

const custom = vi.hoisted(() => vi.fn());
vi.mock('sonner', () => ({ toast: { custom, dismiss: vi.fn(), warning: vi.fn() } }));

type Listener = (ev: object) => void;

function mount(connection: string, options?: { connectionNotices?: boolean }) {
  const listeners = new Set<Listener>();
  const value = {
    connection,
    agentState: 'listening',
    transcript: [],
    micOn: true,
    speakerOn: true,
    setSpeaker: () => {},
    levels: { mic: 0, agent: 0 },
    error: null,
    setMic: () => {},
    sendText: () => {},
    start: async () => {},
    hangUp: () => {},
    send: () => {},
    subscribe: (type: string, fn: Listener) => {
      if (type !== 'error') return () => {};
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
  } as unknown as VoiceSessionValue;
  renderHook(() => useAgentErrors(options), {
    wrapper: ({ children }: { children: ReactNode }) =>
      createElement(VoiceSessionContext.Provider, { value }, children),
  });
  return { emit: (ev: object) => act(() => listeners.forEach((fn) => fn(ev))) };
}

/** The text of the last toast shown. */
function lastToastText(): string {
  const render_ = custom.mock.calls.at(-1)![0] as (id: string) => ReactNode;
  return render(createElement('div', null, render_('t'))).container.textContent ?? '';
}

beforeEach(() => custom.mockClear());
afterEach(cleanup);

describe('useAgentErrors', () => {
  it.each(['llm_error', 'tts_error', 'tts_failed'])(
    'says %s was only a hiccup while the call stays connected',
    (code) => {
      const { emit } = mount('connected', { connectionNotices: false });
      emit({ type: 'error', code, message: 'boom' });
      expect(custom).toHaveBeenCalledTimes(1);
      expect(lastToastText()).toBe(HICCUP_TEXT);
    }
  );

  it('shows another server error with its own message', () => {
    const { emit } = mount('connected');
    emit({ type: 'error', code: 'bad_command', message: 'কিছু ভুল' });
    expect(lastToastText()).toBe('কিছু ভুল');
  });

  it('leaves a busy line to the connection', () => {
    const { emit } = mount('connected');
    emit({ type: 'error', code: 'busy', message: 'busy' });
    expect(custom).not.toHaveBeenCalled();
  });

  it('toasts a down service unless the caller handles connection notices itself', () => {
    mount('error');
    expect(lastToastText()).toBe(VOICE_DOWN_TEXT);
    custom.mockClear();
    mount('error', { connectionNotices: false });
    expect(custom).not.toHaveBeenCalled();
  });
});
