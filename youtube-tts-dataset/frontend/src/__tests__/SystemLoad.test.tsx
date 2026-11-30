import { render, screen } from "@testing-library/react";
import { vi } from "vitest";
import * as api from "../api";
import { SystemLoad, loadLevel } from "../components/SystemLoad";

vi.mock("../api", async (orig) => ({ ...(await orig<typeof import("../api")>()), getSystemLoad: vi.fn() }));

test("shows CPU, RAM, GPU and VRAM meters from /api/system", async () => {
  vi.mocked(api.getSystemLoad).mockResolvedValue({
    cpu_pct: 38.4, ram_used_gb: 22.49, ram_total_gb: 31.1,
    gpus: [{ name: "RTX 4060", util_pct: 97, mem_used_gb: 3.87, mem_total_gb: 8, temp_c: 49 }],
  });
  render(<SystemLoad />);
  const cpu = await screen.findByRole("meter", { name: "CPU" });
  expect(cpu.getAttribute("aria-valuenow")).toBe("38");
  expect(screen.getByRole("meter", { name: "RAM" }).textContent).toContain("22/31 GB");
  const gpu = screen.getByRole("meter", { name: "GPU" });
  expect(gpu.getAttribute("aria-valuenow")).toBe("97");
  expect(gpu.className).toContain("sysload__item--danger");
  expect(screen.getByRole("meter", { name: "VRAM" }).textContent).toContain("3.9/8.0 GB");
});

test("no GPU: only CPU and RAM; nothing at all before the first reading", async () => {
  vi.mocked(api.getSystemLoad).mockResolvedValue({ cpu_pct: 5, ram_used_gb: 4, ram_total_gb: 16, gpus: [] });
  const { container } = render(<SystemLoad />);
  expect(container.textContent).toBe("");
  await screen.findByRole("meter", { name: "CPU" });
  expect(screen.queryByRole("meter", { name: "GPU" })).toBeNull();
});

test("loadLevel thresholds", () => {
  expect([loadLevel(10), loadLevel(70), loadLevel(90)]).toEqual(["ok", "warn", "danger"]);
});
