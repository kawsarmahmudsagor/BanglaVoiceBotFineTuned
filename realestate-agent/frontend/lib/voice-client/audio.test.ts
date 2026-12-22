import { afterEach, describe, expect, it, vi } from 'vitest';
import { createPlayer, micConstraints } from './audio';

/** Just enough Web Audio for createPlayer: the gain node is what the test looks at. */
function stubAudio() {
  const gain = { gain: { value: 1 }, connect: vi.fn() };
  class FakeContext {
    state = 'running';
    sampleRate = 24000;
    destination = {};
    audioWorklet = { addModule: () => Promise.resolve() };
    createGain = () => gain;
    createAnalyser = () => ({ fftSize: 0, connect: vi.fn(), getFloatTimeDomainData: vi.fn() });
    close = vi.fn();
    resume = vi.fn();
  }
  vi.stubGlobal('AudioContext', FakeContext);
  vi.stubGlobal(
    'AudioWorkletNode',
    class {
      port = { postMessage: vi.fn(), onmessage: null };
      connect = vi.fn();
    }
  );
  vi.stubGlobal('URL', { createObjectURL: () => 'blob:x', revokeObjectURL: vi.fn() });
  return gain;
}

afterEach(() => vi.unstubAllGlobals());

describe('createPlayer speaker switch', () => {
  const format = { sample_rate: 24000, channels: 1, encoding: 'pcm_s16le' } as const;

  it('plays through a gain node that starts open', () => {
    const gain = stubAudio();
    createPlayer(format, () => {});
    expect(gain.gain.value).toBe(1);
    expect(gain.connect).toHaveBeenCalled();
  });

  it('closes the gain when muted and opens it again', () => {
    const gain = stubAudio();
    const player = createPlayer(format, () => {});
    player.setMuted(true);
    expect(gain.gain.value).toBe(0);
    player.setMuted(false);
    expect(gain.gain.value).toBe(1);
  });
});

describe('micConstraints', () => {
  it('leaves loudness alone only for speaker isolation', () => {
    expect(micConstraints(true)).not.toHaveProperty('autoGainControl');
    expect(micConstraints(false)).toMatchObject({
      autoGainControl: false,
      echoCancellation: true,
      noiseSuppression: true,
    });
  });
});
