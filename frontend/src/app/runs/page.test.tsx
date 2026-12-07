import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import RunsPage from "./page";

const api = vi.hoisted(() => ({ listRuns: vi.fn(), deleteRun: vi.fn() }));
vi.mock("@/lib/api", () => api);
vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn() }),
  usePathname: () => "/runs",
  useSearchParams: () => new URLSearchParams(),
}));

const row = (id: string, state: string) => ({
  id, state, recipe: "cfg", recipe_number: 1, task: "tts", backend: "f5", commercial_ok: true,
  created_at: null, started_at: null, finished_at: null,
});

beforeEach(() => {
  api.listRuns.mockReset();
  api.deleteRun.mockReset();
  api.listRuns.mockResolvedValue([row("r-done", "done"), row("r-run", "training"), row("r-fail", "failed")]);
});

describe("runs list delete", () => {
  it("has a Delete button on every row, enabled only for finished runs", async () => {
    render(<RunsPage />);
    expect(await screen.findByRole("button", { name: "Delete run r-done" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Delete run r-fail" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Delete run r-run" })).toBeDisabled();
  });

  it("deletes a done run after confirmation and removes its row", async () => {
    api.deleteRun.mockResolvedValue({ deleted: "r-done" });
    const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
    render(<RunsPage />);
    const button = await screen.findByRole("button", { name: "Delete run r-done" });
    fireEvent.click(button);
    expect(api.deleteRun).not.toHaveBeenCalled();
    fireEvent.click(button);
    await waitFor(() => expect(screen.queryByText("r-done")).toBeNull());
    expect(api.deleteRun).toHaveBeenCalledWith("r-done");
    expect(confirm.mock.calls[1][0]).toMatch(/trained model/);
    confirm.mockRestore();
  });

  it("keeps the row and shows why when the server refuses", async () => {
    api.deleteRun.mockRejectedValue(new Error("a registered model points at this run"));
    const confirm = vi.spyOn(window, "confirm").mockReturnValue(true);
    render(<RunsPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Delete run r-fail" }));
    expect(await screen.findByText(/Cannot delete run r-fail \(a registered model points at this run\)/)).toBeInTheDocument();
    expect(screen.getByText("r-fail")).toBeInTheDocument();
    confirm.mockRestore();
  });
});

describe("runs list names", () => {
  it("shows the readable name as the link and the id below it", async () => {
    api.listRuns.mockResolvedValue([{ ...row("r-86c911af", "done"), name: "Sonya · IndicF5 · from base · Dec 7", auto_name: "Sonya · IndicF5 · from base · Dec 7", custom_name: null }]);
    render(<RunsPage />);
    const link = await screen.findByRole("link", { name: "Sonya · IndicF5 · from base · Dec 7" });
    expect(link).toHaveAttribute("href", "/runs/r-86c911af");
    expect(screen.getByText("r-86c911af")).toBeInTheDocument();
  });
});
