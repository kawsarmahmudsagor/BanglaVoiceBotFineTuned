import { describe, expect, it, vi } from 'vitest';
import type { Player } from './audio';
import { DEFAULT_OUTPUT, Playback } from './playback';
import type { OutputFormat } from './protocol';

function setup() {
  const made: { format: OutputFormat; player: Player & { pushed: number } }[] = [];
  const playback = new Playback((format) => {
    const player = {
      pushed: 0,
      push() {
        this.pushed++;
      },
      flush: vi.fn(),
      close: vi.fn(),
      resume: vi.fn(),
      level: () => 0.5,
      setMuted: vi.fn(),
    };
    made.push({ format, player });
    return player;
  });
  return { playback, made };
}
const fmt = (sample_rate: number): OutputFormat => ({
  sample_rate,
  channels: 1,
  encoding: 'pcm_s16le',
});
const frame = new ArrayBuffer(4);

describe('Playback', () => {
  it('plays at the default format when nothing was announced, with one player', () => {
    const { playback, made } = setup();
    playback.push(frame);
    playback.push(frame);
    expect(made).toHaveLength(1);
    expect(made[0].format).toEqual(DEFAULT_OUTPUT);
    expect(made[0].player.pushed).toBe(2);
  });

  it('keeps the announced rate: audio frames do not recreate the player', () => {
    const { playback, made } = setup();
    playback.announce(fmt(32000));
    for (let i = 0; i < 5; i++) playback.push(frame);
    expect(made).toHaveLength(1);
    expect(made[0].format.sample_rate).toBe(32000);
    expect(made[0].player.pushed).toBe(5);
  });

  it('swaps the player once when a config with another rate arrives after audio started', () => {
    const { playback, made } = setup();
    playback.push(frame);
    playback.announce(fmt(32000));
    playback.push(frame);
    playback.push(frame);
    expect(made.map((m) => m.format.sample_rate)).toEqual([24000, 32000]);
    expect(made[0].player.close).toHaveBeenCalledTimes(1);
    expect(made[1].player.pushed).toBe(2);
  });

  it('close forgets the announcement for the next call', () => {
    const { playback, made } = setup();
    playback.announce(fmt(32000));
    playback.push(frame);
    playback.close();
    playback.push(frame);
    expect(made.map((m) => m.format.sample_rate)).toEqual([32000, 24000]);
  });

  it('mutes the current speaker and keeps it muted across a player swap', () => {
    const { playback, made } = setup();
    playback.push(frame);
    playback.setMuted(true);
    expect(made[0].player.setMuted).toHaveBeenLastCalledWith(true);
    playback.announce(fmt(32000));
    expect(made).toHaveLength(2);
    expect(made[1].player.setMuted).toHaveBeenCalledWith(true);
    playback.setMuted(false);
    expect(made[1].player.setMuted).toHaveBeenLastCalledWith(false);
  });

  it('starts unmuted', () => {
    const { playback, made } = setup();
    playback.push(frame);
    expect(made[0].player.setMuted).toHaveBeenCalledWith(false);
  });
});
