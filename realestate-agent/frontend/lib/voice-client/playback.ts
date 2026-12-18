import type { Player } from './audio';
import type { OutputFormat } from './protocol';

/** The voice service sends 24 kHz mono PCM unless a config event announced another format. */
export const DEFAULT_OUTPUT: OutputFormat = {
  sample_rate: 24000,
  channels: 1,
  encoding: 'pcm_s16le',
};

export type PlayerFactory = (format: OutputFormat) => Player;

/**
 * The call's speaker: one player at the announced output format. Audio that arrives before any
 * config event plays at DEFAULT_OUTPUT; a config event with another rate swaps the player once, and
 * later audio keeps using it (it never falls back to the default).
 */
export class Playback {
  private player: Player | null = null;
  private rate: number | null = null;
  private announced: OutputFormat | null = null;
  private muted = false;

  constructor(private readonly create: PlayerFactory) {}

  /** The format the server announced (config event). */
  announce(format: OutputFormat): void {
    this.announced = format;
    if (this.player && this.rate !== format.sample_rate) this.open(format);
  }

  push(buf: ArrayBuffer): void {
    (this.player ?? this.open(this.announced ?? DEFAULT_OUTPUT)).push(buf);
  }

  flush(): void {
    this.player?.flush();
  }

  resume(): void {
    this.player?.resume();
  }

  /** Mutes or restores the speakers; it holds across the player swap a config event may cause. */
  setMuted(muted: boolean): void {
    this.muted = muted;
    this.player?.setMuted(muted);
  }

  level(): number {
    return this.player?.level() ?? 0;
  }

  close(): void {
    this.player?.close();
    this.player = null;
    this.rate = null;
    this.announced = null;
  }

  private open(format: OutputFormat): Player {
    this.player?.close();
    this.rate = format.sample_rate;
    this.player = this.create(format);
    this.player.setMuted(this.muted);
    return this.player;
  }
}
