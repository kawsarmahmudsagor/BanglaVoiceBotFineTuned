import { describe, expect, it } from 'vitest';
import type { ServerEvent } from './protocol';
import { type VoiceState, initialState, reducer } from './state';

function run(
  events: ServerEvent[],
  from: VoiceState = reducer(initialState, { kind: 'connecting' })
): VoiceState {
  return events.reduce((s, event) => reducer(s, { kind: 'server', event }), from);
}

describe('voice state', () => {
  it('tracks the agent state from status events', () => {
    expect(run([{ type: 'status', state: 'thinking' }]).agentState).toBe('thinking');
  });

  it('builds a user item from partials, finalized by the transcript', () => {
    let s = run([
      { type: 'user_partial', text: 'আমি' },
      { type: 'user_partial', text: 'আমি একটা' },
    ]);
    expect(s.transcript).toEqual([{ id: 'u1', role: 'user', text: 'আমি একটা', final: false }]);
    s = run([{ type: 'user_transcript', text: 'আমি একটা ফ্ল্যাট চাই', turn_id: 1 }], s);
    expect(s.transcript).toEqual([
      { id: 'u1', role: 'user', text: 'আমি একটা ফ্ল্যাট চাই', final: true },
    ]);
  });

  it('skips a transcript the agent ignored', () => {
    expect(
      run([{ type: 'user_transcript', text: 'hm', turn_id: null, ignored: true }]).transcript
    ).toEqual([]);
  });

  it('drops the half-written bubble of a transcript the agent ignored', () => {
    expect(
      run([
        { type: 'user_partial', text: 'অন্য কেউ' },
        { type: 'user_transcript', text: 'অন্য কেউ কথা', turn_id: null, ignored: true },
      ]).transcript
    ).toEqual([]);
  });

  it('streams an assistant reply sentence by sentence and finalizes it', () => {
    const s = run([
      { type: 'user_transcript', text: 'হ্যালো', turn_id: 1 },
      { type: 'assistant_delta', text: 'জি' },
      { type: 'assistant_segment', turn_id: 1, text: 'জি বলুন।', at_s: 0 },
      { type: 'assistant_segment', turn_id: 1, text: 'কী লাগবে?', at_s: 1 },
    ]);
    expect(s.transcript[1]).toMatchObject({
      role: 'assistant',
      text: 'জি বলুন। কী লাগবে?',
      final: false,
    });
    const done = run(
      [{ type: 'assistant_done', text: 'জি বলুন। কী লাগবে?', interrupted: false, heard: null }],
      s
    );
    expect(done.transcript).toHaveLength(2);
    expect(done.transcript[1]).toMatchObject({ text: 'জি বলুন। কী লাগবে?', final: true });
  });

  it('keeps only what was heard of an interrupted reply', () => {
    const s = run([
      { type: 'assistant_start', turn_id: 1 },
      { type: 'assistant_segment', turn_id: 1, text: 'এক।', at_s: 0 },
      { type: 'assistant_segment', turn_id: 1, text: 'দুই।', at_s: 1 },
      { type: 'assistant_done', text: 'এক। দুই।', interrupted: true, heard: 'এক।' },
    ]);
    expect(s.transcript).toEqual([{ id: 'a1', role: 'assistant', text: 'এক।', final: true }]);
  });

  it('a reply with no open bubble (done only) is added whole', () => {
    const s = run([{ type: 'assistant_done', text: 'ধন্যবাদ', interrupted: false, heard: null }]);
    expect(s.transcript).toEqual([{ id: 'a1', role: 'assistant', text: 'ধন্যবাদ', final: true }]);
  });

  it('busy error sets the connection to busy; other errors only set the message', () => {
    expect(run([{ type: 'error', code: 'busy', message: 'b' }]).connection).toBe('busy');
    // The socket opens before the server looks for a slot: still setting up until config comes.
    const opened = reducer(reducer(initialState, { kind: 'connecting' }), { kind: 'opened' });
    expect(run([{ type: 'error', code: 'busy', message: 'b' }], opened).connection).toBe('busy');
    const s = run([{ type: 'error', code: 'tts_error', message: 'tts' }], {
      ...initialState,
      connection: 'connected',
    });
    expect(s.connection).toBe('connected');
    expect(s.error).toBe('tts');
  });

  it('a busy error mid-call does not end the call', () => {
    const live = run([{ type: 'config', output_format: null }], {
      ...initialState,
      connection: 'connected',
    });
    const s = run(
      [
        { type: 'error', code: 'busy', message: 'b' },
        { type: 'error', code: 'reply_in_progress', message: 'r' },
      ],
      live
    );
    expect(s.connection).toBe('connected');
    expect(s.error).toBe('r');
    expect(reducer(live, { kind: 'closed', code: 1013 }).connection).toBe('ended');
  });

  it('a close by the service (model switch) is a neutral ended state, not busy', () => {
    const live = run([{ type: 'config', output_format: null }], {
      ...initialState,
      connection: 'connected',
    });
    expect(reducer(live, { kind: 'closed', code: 4000 }).connection).toBe('service_ended');
  });

  it('waits as preparing until the call is up', () => {
    const opened = reducer(reducer(initialState, { kind: 'connecting' }), { kind: 'opened' });
    const waiting = run([{ type: 'preparing' }], opened);
    expect(waiting.preparing).toBe(true);
    expect(waiting.connection).toBe('connected');
    expect(run([{ type: 'config', output_format: null }], waiting).preparing).toBe(false);
    expect(reducer(waiting, { kind: 'closed', code: 1013 }).preparing).toBe(false);
  });

  it('a busy close before the call started is still busy', () => {
    const opened = reducer(reducer(initialState, { kind: 'connecting' }), { kind: 'opened' });
    expect(reducer(opened, { kind: 'closed', code: 1013 }).connection).toBe('busy');
  });

  it('starting a call clears the previous transcript', () => {
    const s = run([{ type: 'user_transcript', text: 'x', turn_id: 1 }]);
    expect(reducer(s, { kind: 'connecting' }).transcript).toEqual([]);
  });

  it('a mic notice keeps the call up', () => {
    const s = reducer(
      { ...initialState, connection: 'connected' },
      { kind: 'notice', message: 'mic denied' }
    );
    expect(s).toMatchObject({ connection: 'connected', error: 'mic denied' });
  });
});
