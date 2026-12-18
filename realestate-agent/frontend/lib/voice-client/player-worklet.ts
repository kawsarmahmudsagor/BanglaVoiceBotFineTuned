// AudioWorklet source (loaded through a Blob URL): plays queued Float32 chunks, silence when empty;
// "flush" clears the queue; posts "started" when output begins after the queue was empty.
export const PLAYER_PROCESSOR = 'player-processor';

export const PLAYER_WORKLET_SOURCE = `
class PlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;
    this.wasEmpty = true;
    this.port.onmessage = (e) => {
      if (e.data === 'flush') {
        this.queue = [];
        this.offset = 0;
        this.wasEmpty = true;
      } else if (e.data instanceof Float32Array) {
        this.queue.push(e.data);
      }
    };
  }

  process(_inputs, outputs) {
    const channels = outputs[0];
    const out = channels[0];
    let i = 0;
    while (i < out.length && this.queue.length) {
      const cur = this.queue[0];
      const n = Math.min(out.length - i, cur.length - this.offset);
      out.set(cur.subarray(this.offset, this.offset + n), i);
      i += n;
      this.offset += n;
      if (this.offset >= cur.length) {
        this.queue.shift();
        this.offset = 0;
      }
    }
    out.fill(0, i);
    for (let c = 1; c < channels.length; c++) channels[c].set(out);
    const wrote = i > 0;
    if (wrote && this.wasEmpty) this.port.postMessage('started');
    this.wasEmpty = !wrote;
    return true;
  }
}

registerProcessor('player-processor', PlayerProcessor);
`;
