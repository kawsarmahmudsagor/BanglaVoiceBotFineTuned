// @vitest-environment jsdom
import { type ReactNode, createElement } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, renderHook } from '@testing-library/react';
import {
  VoiceSessionContext,
  type VoiceSessionValue,
} from '@/components/voice/voice-session-provider';
import { useBookingForm, useEndCall, useListingFocus, useShortlist } from './voice-events';

type Listener = (ev: any) => void; // eslint-disable-line @typescript-eslint/no-explicit-any

/** A VoiceSessionValue whose events the test emits itself; agentState is changed with rerender. */
function fakeSession() {
  const listeners = new Map<string, Set<Listener>>();
  const sent: unknown[] = [];
  const base = {
    connection: 'connected',
    transcript: [],
    micOn: true,
    speakerOn: true,
    setSpeaker: () => {},
    levels: { mic: 0, agent: 0 },
    preparing: false,
    error: null,
    setMic: () => {},
    sendText: () => {},
    start: async () => {},
    hangUp: () => {},
    send: (cmd: object) => sent.push(cmd),
    subscribe: (type: string, fn: Listener) => {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)!.add(fn);
      return () => listeners.get(type)!.delete(fn);
    },
  };
  const emit = (ev: { type: string; [k: string]: unknown }) =>
    act(() => listeners.get(ev.type)?.forEach((fn) => fn(ev)));
  const wrapper = ({ children, state }: { children: ReactNode; state: string }) =>
    createElement(
      VoiceSessionContext.Provider,
      { value: { ...base, agentState: state } as VoiceSessionValue },
      children
    );
  return { emit, sent, wrapper };
}

function setup<T>(hook: () => T, initial = 'listening') {
  const s = fakeSession();
  stateRef.value = initial;
  const r = renderHook(hook, {
    wrapper: ({ children }) => s.wrapper({ children, state: stateRef.value }),
  });
  const setAgent = (state: string) => {
    stateRef.value = state;
    r.rerender();
  };
  return { ...s, ...r, setAgent };
}
const stateRef = { value: 'listening' };

const card = (id: string) => ({ id, title: 't' + id }) as never;

beforeEach(() => {
  stateRef.value = 'listening';
  vi.useFakeTimers();
});
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

describe('useShortlist', () => {
  it('shows a result once the agent starts speaking', () => {
    const t = setup(() => useShortlist());
    t.emit({ type: 'shortlist', items: [card('1'), card('2')] });
    expect(t.result.current.results).toEqual([]);
    t.setAgent('speaking');
    expect(t.result.current.results).toHaveLength(1);
    expect(t.result.current.results[0].cards.map((c) => c.id)).toEqual(['1', '2']);
    act(() => t.result.current.dismiss(t.result.current.results[0].id));
    expect(t.result.current.results).toEqual([]);
  });

  it('shows a result that came during the "one moment" clip with the first sentence', () => {
    const t = setup(() => useShortlist());
    t.setAgent('thinking');
    t.setAgent('speaking'); // the clip
    t.emit({ type: 'shortlist', items: [card('1')] });
    expect(t.result.current.results).toEqual([]);
    t.emit({ type: 'assistant_segment', text: 'জি', at_s: 0 });
    expect(t.result.current.results).toHaveLength(1);
  });

  it('reveals after the fallback when the agent never speaks', () => {
    const t = setup(() => useShortlist());
    t.emit({ type: 'shortlist', items: [card('1')] });
    act(() => vi.advanceTimersByTime(60_000));
    expect(t.result.current.results).toHaveLength(1);
  });
});

describe('useListingFocus', () => {
  it('shows at once when the reply is already playing', () => {
    const t = setup(() => useListingFocus());
    t.setAgent('speaking');
    t.emit({ type: 'listing_focus', card: card('7') });
    expect(t.result.current.results.map((r) => r.cards[0].id)).toEqual(['7']);
  });

  it('otherwise waits for the speech to start', () => {
    const t = setup(() => useListingFocus());
    t.emit({ type: 'listing_focus', card: card('7') });
    expect(t.result.current.results).toEqual([]);
    t.setAgent('speaking');
    expect(t.result.current.results).toHaveLength(1);
  });
});

const form = (revision: number, extra = {}) => ({
  form_id: 'f1',
  state: 'collecting',
  revision,
  full_name: null,
  phone: null,
  property_title: 'P',
  proposed_datetime: null,
  errors: {},
  ...extra,
});

describe('useBookingForm', () => {
  it('shows a form when the agent speaks, then applies updates at once and ignores stale revisions', () => {
    const t = setup(() => useBookingForm());
    t.emit({ type: 'booking_form', form: form(1) });
    expect(t.result.current.form).toBeNull();
    t.setAgent('speaking');
    expect(t.result.current.form?.revision).toBe(1);
    t.setAgent('listening');
    t.emit({ type: 'booking_form', form: form(3, { full_name: 'Rafi' }) });
    expect(t.result.current.form?.full_name).toBe('Rafi');
    t.emit({ type: 'booking_form', form: form(2) });
    expect(t.result.current.form?.revision).toBe(3);
    expect(t.result.current.forms).toHaveLength(1);
  });

  it('submit sends the command and resolves on booking_form_result', async () => {
    const t = setup(() => useBookingForm());
    t.setAgent('speaking');
    t.emit({ type: 'booking_form', form: form(1) });
    let outcome: unknown;
    act(() => {
      void t.result.current
        .submit({ full_name: 'Rafi', phone: '01711234567' })
        .then((r) => (outcome = r));
    });
    expect(t.sent).toEqual([
      {
        type: 'booking_form_submit',
        values: { full_name: 'Rafi', phone: '01711234567', form_id: 'f1' },
      },
    ]);
    t.emit({ type: 'booking_form_result', ok: false, errors: { phone: 'bad' } });
    await vi.waitFor(() => expect(outcome).toEqual({ ok: false, errors: { phone: 'bad' } }));
  });

  it('confirm and edit send the form id', () => {
    const t = setup(() => useBookingForm());
    t.setAgent('speaking');
    t.emit({ type: 'booking_form', form: form(1) });
    act(() => {
      void t.result.current.confirm();
      void t.result.current.edit();
    });
    expect(t.sent).toEqual([
      { type: 'booking_form_confirm', values: { form_id: 'f1' } },
      { type: 'booking_form_edit', values: { form_id: 'f1' } },
    ]);
  });

  it('submit rejects after 15 s without a result', async () => {
    const t = setup(() => useBookingForm());
    t.setAgent('speaking');
    t.emit({ type: 'booking_form', form: form(1) });
    const failure = t.result.current.submit({ full_name: 'R', phone: '0' }).then(
      () => 'resolved',
      (e: Error) => e.message
    );
    await vi.advanceTimersByTimeAsync(15_000);
    await expect(failure).resolves.toMatch(/timed out/);
  });

  it('submit rejects when there is no form', async () => {
    const t = setup(() => useBookingForm());
    await expect(t.result.current.submit({})).rejects.toThrow(/no booking form/);
  });
});

describe('useEndCall', () => {
  it('calls onEnd after the goodbye has finished playing', () => {
    const onEnd = vi.fn();
    const t = setup(() => useEndCall(onEnd), 'speaking');
    t.emit({ type: 'end_call', reason: 'done' });
    act(() => vi.advanceTimersByTime(5_000));
    expect(onEnd).not.toHaveBeenCalled();
    t.setAgent('listening');
    act(() => vi.advanceTimersByTime(600));
    expect(onEnd).toHaveBeenCalledWith('done');
    expect(onEnd).toHaveBeenCalledTimes(1);
  });

  it('waits for the goodbye to play when end_call arrives while thinking', () => {
    const onEnd = vi.fn();
    const t = setup(() => useEndCall(onEnd), 'thinking');
    t.emit({ type: 'end_call' });
    act(() => vi.advanceTimersByTime(5_000));
    expect(onEnd).not.toHaveBeenCalled();
    t.setAgent('speaking');
    act(() => vi.advanceTimersByTime(5_000));
    expect(onEnd).not.toHaveBeenCalled();
    t.setAgent('listening');
    act(() => vi.advanceTimersByTime(600));
    expect(onEnd).toHaveBeenCalledTimes(1);
  });

  it('ends anyway after 15 s if the agent still shows as speaking', () => {
    const onEnd = vi.fn();
    const t = setup(() => useEndCall(onEnd), 'speaking');
    t.emit({ type: 'end_call' });
    act(() => vi.advanceTimersByTime(15_000));
    expect(onEnd).toHaveBeenCalledTimes(1);
  });
});
