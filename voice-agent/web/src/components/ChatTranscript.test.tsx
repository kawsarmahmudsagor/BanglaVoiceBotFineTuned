import { describe, it, expect } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { ChatTranscript } from "./ChatTranscript";

describe("ChatTranscript tool calls", () => {
  it("lists each call with its arguments and result", () => {
    const html = renderToStaticMarkup(<ChatTranscript partial={null} messages={[{ id: 1, role: "assistant", text: "ok",
      streaming: false, interrupted: false,
      tools: [{ name: "get_delivery_quote", arguments: { area: "মিরপুর" }, result: { charge: 60 }, ms: 3 }] }]} />);
    expect(html).toContain("Tool calls (1)");
    expect(html).toContain("get_delivery_quote");
    expect(html).toContain("{&quot;area&quot;:&quot;মিরপুর&quot;}");
    expect(html).toContain("{&quot;charge&quot;:60}");
  });
});
