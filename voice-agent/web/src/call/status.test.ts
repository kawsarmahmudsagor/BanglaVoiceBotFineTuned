import { describe, it, expect } from "vitest";
import { callActivity, callErrorText, callStatusLabel } from "./status";

describe("callStatusLabel", () => {
  it("names each state", () => {
    expect(callStatusLabel("idle", true)).toBe("Connected");
    expect(callStatusLabel("listening", true)).toBe("Listening…");
    expect(callStatusLabel("thinking", true)).toBe("Thinking…");
    expect(callStatusLabel("speaking", true)).toBe("Speaking…");
  });
  it("says Connecting… while the socket is down, whatever the status", () => {
    expect(callStatusLabel("speaking", false)).toBe("Connecting…");
    expect(callStatusLabel("idle", false)).toBe("Connecting…");
  });
});

describe("callActivity", () => {
  it("follows whose voice is live", () => {
    expect(callActivity("speaking")).toBe("agent");
    expect(callActivity("listening")).toBe("user");
    expect(callActivity("thinking")).toBeNull();
    expect(callActivity("idle")).toBeNull();
  });
});

describe("callErrorText", () => {
  it("rewords the playground's Stop hint: the call page has no Stop button", () => {
    expect(callErrorText("A reply is already in progress. Press Stop first."))
      .toBe("The agent is still replying. Send your message when it finishes.");
  });
  it("passes other errors through", () => {
    expect(callErrorText("Microphone permission denied — typing still works.")).toBe("Microphone permission denied — typing still works.");
  });
});
