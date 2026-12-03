import { cutText, nudge, snapTime, wordsMatch, type TimedWord } from "../components/trimModel";

const orig = { start: 10, end: 20 };
const near = (a: number, b: number) => expect(a).toBeCloseTo(b, 6);

test("nudge moves a handle by the step and stays inside the original span", () => {
  near(nudge({ start: 10, end: 20 }, orig, "end", -0.02).end, 19.98);
  near(nudge({ start: 10, end: 20 }, orig, "start", 0.1).start, 10.1);
  expect(nudge({ start: 10, end: 20 }, orig, "end", 0.1)).toEqual({ start: 10, end: 20 });
  expect(nudge({ start: 10, end: 20 }, orig, "start", -0.02)).toEqual({ start: 10, end: 20 });
});

test("nudge keeps at least 1 s between the handles", () => {
  near(nudge({ start: 10, end: 11.05 }, orig, "end", -0.1).end, 11);
  near(nudge({ start: 18.95, end: 20 }, orig, "start", 0.1).start, 19);
});

test("cutText keeps the words through or from the clicked one", () => {
  expect(cutText("এক দুই তিন।", 1, "end")).toBe("এক দুই");
  expect(cutText("এক দুই তিন।", 1, "start")).toBe("দুই তিন।");
  expect(cutText("  এক   দুই ", 0, "end")).toBe("এক");
});

const w = (text: string, start: number, end: number): TimedWord => ({ text, start, end });

test("snapTime end: word end + 0.1 s, not past the next word or the span", () => {
  near(snapTime([w("a", 11, 12), w("b", 12.05, 13)], 0, "end", orig), 12.05);
  near(snapTime([w("a", 11, 12), w("b", 12.5, 13)], 0, "end", orig), 12.1);
  near(snapTime([w("a", 11, 19.95)], 0, "end", orig), 20);
});

test("snapTime start: word start - 0.05 s, not before the previous word or the span", () => {
  near(snapTime([w("a", 10, 10.98), w("b", 11, 12)], 1, "start", orig), 10.98);
  near(snapTime([w("a", 10, 10.5), w("b", 11, 12)], 1, "start", orig), 10.95);
  near(snapTime([w("a", 10.02, 11)], 0, "start", orig), 10);
});

test("wordsMatch needs equal, non-zero word counts", () => {
  const ws = [w("a", 1, 2), w("b", 2, 3), w("c", 3, 4)];
  expect(wordsMatch("এক দুই তিন।", ws)).toBe(true);
  expect(wordsMatch("এক দুই তিন চার", ws)).toBe(false);
  expect(wordsMatch("", [])).toBe(false);
});

test("handles never land outside an original edge that is not on a millisecond", () => {
  const odd = { start: 60.0000625, end: 72.9899375 };
  expect(nudge({ start: 60.0000625, end: 72.9 }, odd, "end", 0.1).end).toBeLessThanOrEqual(odd.end);
  expect(nudge({ start: 60.05, end: 72.9899375 }, odd, "start", -0.1).start).toBeGreaterThanOrEqual(odd.start);
  expect(snapTime([w("a", 72.5, 72.98)], 0, "end", odd)).toBeLessThanOrEqual(odd.end);
});
