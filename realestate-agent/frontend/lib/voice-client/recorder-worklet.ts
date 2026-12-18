// AudioWorklet source (loaded through a Blob URL, so it needs no bundler support for worklets):
// mic Float32 at the context rate -> 16 kHz Int16 frames of 40 ms (640 samples).
export const RECORDER_PROCESSOR = 'recorder-processor';

export const RECORDER_WORKLET_SOURCE = `
const TARGET_RATE = 16000;
const FRAME_SECONDS = 0.04;

function resample(input, inRate, outRate) {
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

class RecorderProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.inFrame = Math.round(sampleRate * FRAME_SECONDS);
    this.outFrame = Math.round(TARGET_RATE * FRAME_SECONDS);
    this.buf = new Float32Array(this.inFrame);
    this.fill = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    let i = 0;
    while (i < ch.length) {
      const n = Math.min(ch.length - i, this.inFrame - this.fill);
      this.buf.set(ch.subarray(i, i + n), this.fill);
      this.fill += n;
      i += n;
      if (this.fill === this.inFrame) {
        const f = resample(this.buf, sampleRate, TARGET_RATE).subarray(0, this.outFrame);
        const pcm = new Int16Array(f.length);
        for (let k = 0; k < f.length; k++) {
          const s = Math.max(-1, Math.min(1, f[k]));
          pcm[k] = Math.round(s < 0 ? s * 32768 : s * 32767);
        }
        this.port.postMessage(pcm, [pcm.buffer]);
        this.fill = 0;
      }
    }
    return true;
  }
}

registerProcessor('recorder-processor', RecorderProcessor);
`;
