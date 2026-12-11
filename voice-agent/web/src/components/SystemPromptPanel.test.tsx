import { describe, it, expect } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { SystemPromptPanel } from "./SystemPromptPanel";

const S = { system_prompt: "x", temperature: 0.7, top_p: 0.8, max_tokens: 256, voice: "v", rag_template: "{context}" };

describe("SystemPromptPanel seller prompt", () => {
  it("offers the seller prompt when the server has one", () => {
    const html = renderToStaticMarkup(<SystemPromptPanel settings={S} defaults={S} disabled={false} onChange={() => {}}
      sellerPrompt="SELLER" />);
    expect(html).toContain("Seller prompt (trained)");
  });
  it("offers the Sellora prompt when the server has one", () => {
    const html = renderToStaticMarkup(<SystemPromptPanel settings={S} defaults={S} disabled={false} onChange={() => {}}
      selloraPrompt="SELLORA" />);
    expect(html).toContain("Sellora prompt (trained)");
  });
  it("has no such button otherwise", () => {
    expect(renderToStaticMarkup(<SystemPromptPanel settings={S} defaults={S} disabled={false} onChange={() => {}} />))
      .not.toMatch(/Seller prompt|Sellora prompt/);
  });
});
