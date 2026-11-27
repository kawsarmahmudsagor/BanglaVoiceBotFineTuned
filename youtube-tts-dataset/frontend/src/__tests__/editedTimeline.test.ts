import { editSummary, keptParts, origToVirtual, segmentsOf, subtractRange, virtualToOrig } from "../components/editedTimeline";

test("no deletions: the whole video, identity mapping", () => {
  const k = keptParts(100, []);
  expect(k).toEqual([[0, 100]]);
  expect(virtualToOrig(k, 30)).toBe(30);
  expect(origToVirtual(k, 30)).toBe(30);
});

test("deletion at the start", () => {
  const k = keptParts(100, [[0, 10]]);
  expect(k).toEqual([[10, 100]]);
  expect(virtualToOrig(k, 0)).toBe(10);
  expect(virtualToOrig(k, 5)).toBe(15);
  expect(origToVirtual(k, 5)).toBe(0);
  expect(origToVirtual(k, 20)).toBe(10);
});

test("deletion in the middle", () => {
  const k = keptParts(100, [[10, 30]]);
  expect(k).toEqual([[0, 10], [30, 100]]);
  expect(virtualToOrig(k, 5)).toBe(5);
  expect(virtualToOrig(k, 10)).toBe(30);
  expect(virtualToOrig(k, 15)).toBe(35);
  expect(origToVirtual(k, 5)).toBe(5);
  expect(origToVirtual(k, 20)).toBe(10);
  expect(origToVirtual(k, 35)).toBe(15);
});

test("deletion at the end", () => {
  const k = keptParts(100, [[90, 100]]);
  expect(k).toEqual([[0, 90]]);
  expect(virtualToOrig(k, 90)).toBe(90);
  expect(virtualToOrig(k, 500)).toBe(90);
  expect(origToVirtual(k, 95)).toBe(90);
});

test("unsorted, overlapping and out-of-range deletions are merged and clamped", () => {
  expect(keptParts(100, [[20, 40], [10, 30], [95, 150]])).toEqual([[0, 10], [40, 95]]);
  expect(keptParts(100, [[0, 100]])).toEqual([]);
  expect(virtualToOrig([], 3)).toBe(0);
});

test("editSummary counts deleted, remaining and joins", () => {
  expect(editSummary(100, [[10, 30], [50, 60]])).toEqual({ deleted: 30, remaining: 70, joins: 2 });
  expect(editSummary(100, [[0, 10], [90, 100]])).toEqual({ deleted: 20, remaining: 80, joins: 0 });
  expect(editSummary(100, [])).toEqual({ deleted: 0, remaining: 100, joins: 0 });
});

test("segmentsOf splits the timeline at sorted unique points", () => {
  expect(segmentsOf(100, [])).toEqual([[0, 100]]);
  expect(segmentsOf(100, [60, 30, 30, 0, 100])).toEqual([[0, 30], [30, 60], [60, 100]]);
});

test("subtractRange cuts a span out of the deleted ranges", () => {
  expect(subtractRange([[10, 40]], [20, 30])).toEqual([[10, 20], [30, 40]]);
  expect(subtractRange([[10, 40], [50, 60]], [10, 40])).toEqual([[50, 60]]);
  expect(subtractRange([[10, 40]], [0, 15])).toEqual([[15, 40]]);
});

test("subtractRange drops slivers shorter than 0.05 s", () => {
  expect(subtractRange([[10, 40]], [10.02, 40])).toEqual([]);
  expect(subtractRange([[10, 40]], [0, 39.98])).toEqual([]);
});
