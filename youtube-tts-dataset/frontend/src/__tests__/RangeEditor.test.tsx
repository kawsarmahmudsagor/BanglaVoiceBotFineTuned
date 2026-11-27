import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { vi } from "vitest";
import { RangeEditor, deletedAt, mergeRanges } from "../components/RangeEditor";

test("mergeRanges sorts and merges overlaps", () => {
  expect(mergeRanges([[5, 8], [1, 3], [7, 10]])).toEqual([[1, 3], [5, 10]]);
});

function Harness({ playhead, onRanges }: { playhead: { v: number }; onRanges?: (r: [number, number][]) => void }) {
  const [ranges, setRanges] = useState<[number, number][]>([]);
  return (
    <RangeEditor
      duration={100}
      playhead={playhead.v}
      ranges={ranges}
      onChange={(r) => {
        setRanges(r);
        onRanges?.(r);
      }}
      onSeek={() => {}}
    />
  );
}

test("delete from 2 then delete to 1 swaps into [1, 2]", () => {
  const seen: [number, number][][] = [];
  const { rerender } = render(<Harness playhead={{ v: 2 }} onRanges={(r) => seen.push(r)} />);
  fireEvent.click(screen.getByRole("button", { name: "Delete from" }));
  rerender(<Harness playhead={{ v: 1 }} onRanges={(r) => seen.push(r)} />);
  fireEvent.click(screen.getByRole("button", { name: "Delete to" }));
  expect(seen.at(-1)).toEqual([[1, 2]]);
});

test("help text says marks are parts to remove", () => {
  render(<RangeEditor duration={100} playhead={0} ranges={[]} onChange={() => {}} onSeek={() => {}} />);
  expect(screen.getByText("Mark the parts to remove. Everything else is split into 15–25 s clips.")).toBeTruthy();
});

test("rows are labelled Deleted and drawn as deleted spans", () => {
  const { container } = render(
    <RangeEditor duration={100} playhead={0} ranges={[[1, 2], [5, 6]]} onChange={() => {}} onSeek={() => {}} />,
  );
  expect(screen.getAllByText("Deleted")).toHaveLength(2);
  expect(container.querySelectorAll(".ranges__span--deleted")).toHaveLength(2);
});

test("restore removes a deleted range", () => {
  const onChange = vi.fn();
  render(
    <RangeEditor duration={100} playhead={0} ranges={[[1, 2], [5, 6]]} onChange={onChange} onSeek={() => {}} />,
  );
  fireEvent.click(screen.getAllByRole("button", { name: "Restore" })[0]);
  expect(onChange).toHaveBeenCalledWith([[5, 6]]);
});

test("typed end beyond the duration clamps", () => {
  const onChange = vi.fn();
  render(<RangeEditor duration={100} playhead={0} ranges={[[1, 2]]} onChange={onChange} onSeek={() => {}} />);
  fireEvent.change(screen.getByLabelText("End of deleted range 1"), { target: { value: "250" } });
  expect(onChange).toHaveBeenCalledWith([[1, 100]]);
});

test("Preview seeks 2 s before the deleted range; summary shows merged deleted and remaining time", () => {
  const onSeek = vi.fn();
  render(<RangeEditor duration={125} playhead={0} ranges={[[10, 30], [20, 40]]} onChange={() => {}} onSeek={onSeek} />);
  fireEvent.click(screen.getAllByRole("button", { name: "Preview" })[0]);
  expect(onSeek).toHaveBeenCalledWith(8);
  expect(screen.getByText("Deleted: 0:30 · Remaining: 1:35 of 2:05")).toBeTruthy();
});

test("summary clamps deleted time to the video", () => {
  render(<RangeEditor duration={60} playhead={0} ranges={[[50, 90]]} onChange={() => {}} onSeek={() => {}} />);
  expect(screen.getByText("Deleted: 0:10 · Remaining: 0:50 of 1:00")).toBeTruthy();
});

test("deletedAt finds the deleted range containing a time", () => {
  expect(deletedAt([[10, 20], [30, 40]], 15)).toEqual([10, 20]);
  expect(deletedAt([[10, 20], [30, 40]], 20)).toBeNull();
  expect(deletedAt([[10, 20], [15, 25]], 21)).toEqual([10, 25]);
  expect(deletedAt([[10, 20]], 5)).toBeNull();
});

test("deletedAt treats the very end of a range as outside", () => {
  expect(deletedAt([[10, 20]], 19.9995)).toBeNull();
  expect(deletedAt([[10, 20]], 19.9)).toEqual([10, 20]);
});

test("Delete from / to read the live player time", () => {
  const onChange = vi.fn();
  render(
    <RangeEditor duration={100} playhead={0} getTime={() => 7.04} ranges={[]} onChange={onChange} onSeek={() => {}} />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Delete from" }));
  fireEvent.click(screen.getByRole("button", { name: "Delete to" }));
  expect(onChange).toHaveBeenCalledWith([[7, 7]]);
});
