import { PLAYER_PROCESSOR, PLAYER_WORKLET_SOURCE } from './player-worklet';
import type { OutputFormat } from './protocol';
import { RECORDER_PROCESSOR, RECORDER_WORKLET_SOURCE } from './recorder-worklet';

// ---- PCM helpers -------------------------------------------------------------------------------

/** Linear-interpolation resampler. Returns a copy when the rates are equal. */
export function resample(input: Float32Array, inRate: number, outRate: number): Float32Array {
  if (inRate === outRate) return new Float32Array(input);
  const outLen = Math.round((input.length * outRate) / inRate);
  const out = new Float32Array(outLen);
  const ratio = inRate / outRate;
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, input.length - 1);
    const frac = pos - i0;
    out[i] = input[i0] * (1 - frac) + input[i1] * frac;
  }
  return out;
}

/** s16le bytes -> Float32 [-1, 1). */
export function pcm16ToFloat(buf: ArrayBuffer): Float32Array {
  const ints = new Int16Array(buf, 0, Math.floor(buf.byteLength / 2));
  const out = new Float32Array(ints.length);
  for (let i = 0; i < ints.length; i++) out[i] = ints[i] / 32768;
  return out;
}

/** Root-mean-square level of an audio block, clamped to 0-1. */
export function rmsLevel(samples: Float32Array): number {
  if (samples.length === 0) return 0;
  let sum = 0;
  for (const s of samples) sum += s * s;
  return Math.min(1, Math.sqrt(sum / samples.length));
}

function analyserLevel(analyser: AnalyserNode, buf: Float32Array<ArrayBuffer>): number {
  analyser.getFloatTimeDomainData(buf);
  return rmsLevel(buf);
}

function workletUrl(source: string): string {
  return URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
}

// ---- Exclusive / capture guards ----------------------------------------------------------------

/** Runs at most one async action at a time; calls made while one is running are ignored. */
export function createExclusive(): (action: () => Promise<void>) => Promise<void> {
  let running = false;
  return async (action) => {
    if (running) return;
    running = true;
    try {
      await action();
    } finally {
      running = false;
    }
  };
}

/**
 * Start a capture, then keep it only if it is still wanted. The permission prompt can stay open for
 * seconds; if the call ended meanwhile, the new capture is stopped at once.
 */
export async function startCapture<T extends { stop(): void }>(
  start: () => Promise<T>,
  stillWanted: () => boolean
): Promise<T | null> {
  const capture = await start();
  if (stillWanted()) return capture;
  capture.stop();
  return null;
}

// ---- Player ------------------------------------------------------------------------------------

export interface Player {
  push(buf: ArrayBuffer): void;
  /** Drops queued audio (barge-in, stop). */
  flush(): void;
  close(): void;
  /** Resume the AudioContext; call from a user gesture (browsers block autoplay). */
  resume(): void;
  /** The reply's current level, 0-1. */
  level(): number;
  /** Silences (or restores) the speakers; the reply keeps playing and its level still reads. */
  setMuted(muted: boolean): void;
}

/** Streams server TTS PCM (s16le at format.sample_rate) to the speakers. */
export function createPlayer(format: OutputFormat, onStarted: () => void): Player {
  const ctx = new AudioContext();
  let node: AudioWorkletNode | null = null;
  const pending: Float32Array[] = [];
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 512;
  const levelBuf = new Float32Array(analyser.fftSize);
  // The speaker switch: the analyser taps the node before it, so levels keep reading while muted.
  const gain = ctx.createGain();
  gain.connect(ctx.destination);
  const url = workletUrl(PLAYER_WORKLET_SOURCE);

  const post = (m: Float32Array) => node!.port.postMessage(m, [m.buffer]);

  void ctx.audioWorklet
    .addModule(url)
    .then(() => {
      node = new AudioWorkletNode(ctx, PLAYER_PROCESSOR, {
        numberOfInputs: 0,
        outputChannelCount: [1],
      });
      node.port.onmessage = (e: MessageEvent) => {
        if (e.data === 'started') onStarted();
      };
      node.connect(gain);
      node.connect(analyser);
      pending.splice(0).forEach(post);
    })
    .finally(() => URL.revokeObjectURL(url));

  return {
    push(buf) {
      if (ctx.state === 'suspended') void ctx.resume();
      const samples = resample(pcm16ToFloat(buf), format.sample_rate, ctx.sampleRate);
      if (node) post(samples);
      else pending.push(samples);
    },
    flush() {
      pending.length = 0;
      node?.port.postMessage('flush');
    },
    close() {
      void ctx.close();
    },
    resume() {
      if (ctx.state === 'suspended') void ctx.resume();
    },
    level() {
      return node ? analyserLevel(analyser, levelBuf) : 0;
    },
    setMuted(muted) {
      gain.gain.value = muted ? 0 : 1;
    },
  };
}

// ---- Mic ---------------------------------------------------------------------------------------

export interface Mic {
  stop(): void;
  /** The caller's current voice level, 0-1. */
  level(): number;
}

/**
 * What to ask of the mic. Speaker isolation tells the customer from the room by loudness, so there
 * automatic gain control, which turns quiet voices up, is off, and the system's own voice isolation
 * is on where the browser has it.
 */
export function micConstraints(autoGain: boolean): MediaTrackConstraints {
  const base = { echoCancellation: true, noiseSuppression: true, channelCount: 1 };
  if (autoGain) return base;
  return { ...base, autoGainControl: false, voiceIsolation: true } as MediaTrackConstraints;
}

/** Capture the mic and deliver 16 kHz mono Int16 frames of 40 ms. */
export async function startMic(onFrame: (pcm: Int16Array) => void, autoGain = true): Promise<Mic> {
  const media = await navigator.mediaDevices.getUserMedia({ audio: micConstraints(autoGain) });
  const ctx = new AudioContext();
  const url = workletUrl(RECORDER_WORKLET_SOURCE);
  try {
    await ctx.audioWorklet.addModule(url);
  } catch (e) {
    media.getTracks().forEach((t) => t.stop());
    void ctx.close();
    throw e;
  } finally {
    URL.revokeObjectURL(url);
  }
  const source = ctx.createMediaStreamSource(media);
  // No outputs: the node is still processed, and nothing is played back.
  const node = new AudioWorkletNode(ctx, RECORDER_PROCESSOR, {
    numberOfInputs: 1,
    numberOfOutputs: 0,
  });
  node.port.onmessage = (e: MessageEvent) => onFrame(e.data as Int16Array);
  source.connect(node);
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 512;
  source.connect(analyser);
  const levelBuf = new Float32Array(analyser.fftSize);
  return {
    level: () => analyserLevel(analyser, levelBuf),
    stop() {
      source.disconnect();
      node.port.onmessage = null;
      media.getTracks().forEach((t) => t.stop());
      void ctx.close();
    },
  };
}
