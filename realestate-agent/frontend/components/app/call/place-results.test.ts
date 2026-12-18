import { describe, expect, it } from 'vitest';
import { type PlacedItem, placeResults } from './place-results';

const item = (id: string, role: PlacedItem['role'], at: number): PlacedItem => ({ id, role, at });
const result = (id: number, revealedAt: number) => ({ id, revealedAt });

describe('placeResults', () => {
  const items = [
    item('u1', 'user', 100),
    item('a2', 'assistant', 150),
    item('u3', 'user', 300),
    item('a4', 'assistant', 350),
  ];

  it('pins a result after the last item of the turn it was revealed in', () => {
    const placed = placeResults(items, [result(1, 200), result(2, 400)]);
    expect(placed.byItemId.get('a2')).toEqual([result(1, 200)]);
    expect(placed.byItemId.get('a4')).toEqual([result(2, 400)]);
    expect(placed.unplaced).toEqual([]);
  });

  it('keeps several results of one turn in order', () => {
    const placed = placeResults(items, [result(1, 160), result(2, 170)]);
    expect(placed.byItemId.get('a2')).toEqual([result(1, 160), result(2, 170)]);
  });

  it('leaves a result with nothing to sit under unplaced', () => {
    expect(placeResults([], [result(1, 10)]).unplaced).toEqual([result(1, 10)]);
  });
});
