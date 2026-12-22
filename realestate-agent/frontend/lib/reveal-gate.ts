import type { AgentState } from '@/lib/voice-client/protocol';

/**
 * Holds what a tool sent (cards, a new booking form) until the agent speaks about it. That moment is the reply's
 * first sentence, not only the agent starting to speak: a "one moment" clip may already be playing while the search
 * runs, and then no start is coming. A reply that ends or is dropped without a sentence releases it too, and
 * the timer is the last safety net.
 */
export class RevealGate<T> {
  private pending: T[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private readonly reveal: (items: T[]) => void,
    private readonly fallbackMs: number,
    private state: AgentState | null
  ) {}

  hold(item: T): void {
    this.pending.push(item);
    if (this.timer) clearTimeout(this.timer);
    this.timer = setTimeout(() => this.flush(), this.fallbackMs);
  }

  /** The agent's state changed: it starts speaking, or the reply is over. */
  onState(state: AgentState | null): void {
    const before = this.state;
    this.state = state;
    if (state !== before && (state === 'speaking' || state === 'listening')) this.flush();
  }

  /** A sentence of the reply is about to be heard (an assistant_segment event; the clip has none). */
  onSentence(): void {
    this.flush();
  }

  clear(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.pending = [];
  }

  private flush(): void {
    const due = this.pending;
    this.clear();
    if (due.length > 0) this.reveal(due);
  }
}
