/** One line of the call's transcript, stamped with when it first appeared on this screen. */
export interface PlacedItem {
  id: string;
  role: 'user' | 'assistant';
  /** Epoch ms. */
  at: number;
}

/**
 * Pins each result (search result, listing or booking form) to the turn it arrived in: after the
 * last item of that turn (the agent's reply), just before the caller's next message. The turn is
 * the latest caller item that appeared before the result was revealed.
 *
 * Returns the results to show after each item id, plus any with no item to sit under yet (an
 * empty transcript).
 */
export function placeResults<T extends { revealedAt: number }>(
  items: PlacedItem[],
  results: T[]
): { byItemId: Map<string, T[]>; unplaced: T[] } {
  const byItemId = new Map<string, T[]>();
  const unplaced: T[] = [];

  for (const result of results) {
    let turnStart = -1;
    items.forEach((m, i) => {
      if (m.role === 'user' && m.at <= result.revealedAt) turnStart = i;
    });
    const nextUser = items.findIndex((m, i) => i > turnStart && m.role === 'user');
    const turnEnd = nextUser === -1 ? items.length - 1 : nextUser - 1;

    if (turnEnd < 0) {
      unplaced.push(result);
      continue;
    }
    const anchorId = items[turnEnd].id;
    byItemId.set(anchorId, [...(byItemId.get(anchorId) ?? []), result]);
  }

  return { byItemId, unplaced };
}
