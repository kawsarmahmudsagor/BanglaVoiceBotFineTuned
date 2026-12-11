import { describe, it, expect } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { Composer } from "./Composer";

const noop = () => {};
const render = (connected: boolean, status: "idle" | "speaking") => renderToStaticMarkup(
  <Composer status={status} listening={false} connected={connected} onToggleMic={noop} onSend={noop} onStop={noop}
    onClear={noop} onStartCall={noop} />);
const startCall = (html: string) => html.match(/<button[^>]*>(?:(?!<\/button>).)*Start call<\/button>/)?.[0] ?? "";

describe("Composer Start call", () => {
  it("is there and enabled when connected and idle", () => {
    const b = startCall(render(true, "idle"));
    expect(b).not.toBe("");
    expect(b).not.toContain("disabled");
  });
  it("is disabled while disconnected or while the bot speaks", () => {
    expect(startCall(render(false, "idle"))).toContain("disabled");
    expect(startCall(render(true, "speaking"))).toContain("disabled");
  });
});
