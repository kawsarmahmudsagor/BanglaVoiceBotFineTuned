import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ComparePage from "./page";

const api = vi.hoisted(() => ({
  listRuns: vi.fn(), getRun: vi.fn(), getMetrics: vi.fn(), getRecipeVersion: vi.fn(), ApiError: class extends Error {},
}));
vi.mock("@/lib/api", () => api);
vi.mock("next/navigation", () => ({ useSearchParams: () => new URLSearchParams("ids=r-a,r-b") }));

const run = (id: string, name: string) => ({
  id, name, state: "done", recipe: { name: "cfg", number: 1 }, eval: { metrics: { cer: 0.1 }, samples_dir: null },
});

describe("compare names", () => {
  it("shows each run's name with its id", async () => {
    api.listRuns.mockResolvedValue([{ id: "r-a" }, { id: "r-b" }]);
    api.getRun.mockImplementation(async (id: string) => run(id, id === "r-a" ? "Sonya · IndicF5 · from base · Dec 7" : "Farhan · IndicF5 · from base · Dec 4"));
    api.getMetrics.mockResolvedValue({ items: [], next_offset: 0 });
    api.getRecipeVersion.mockResolvedValue({ spec: {} });
    render(<ComparePage />);
    const link = await screen.findByRole("link", { name: "Sonya · IndicF5 · from base · Dec 7" });
    expect(link).toHaveAttribute("href", "/runs/r-a");
    expect(screen.getAllByText("r-a").length).toBeGreaterThan(0);
    expect(screen.getByRole("columnheader", { name: "Farhan · IndicF5 · from base · Dec 4" })).toBeInTheDocument();
  });
});
