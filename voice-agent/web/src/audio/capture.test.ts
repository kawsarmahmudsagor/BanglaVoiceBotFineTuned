import { describe, it, expect, vi } from "vitest";
import { startCapture } from "./capture";

describe("startCapture", () => {
  it("keeps the capture while it is still wanted", async () => {
    const mic = { stop: vi.fn() };
    expect(await startCapture(async () => mic, () => true)).toBe(mic);
    expect(mic.stop).not.toHaveBeenCalled();
  });
  it("stops a capture that finished starting after the call ended", async () => {
    const mic = { stop: vi.fn() };
    expect(await startCapture(async () => mic, () => false)).toBeNull();
    expect(mic.stop).toHaveBeenCalledOnce();
  });
});
