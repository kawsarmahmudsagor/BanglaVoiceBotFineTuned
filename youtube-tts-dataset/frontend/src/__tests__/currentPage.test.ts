import { vi } from "vitest";
import { currentPage, redirectLegacyStudioHash } from "../App";
import { pickApp } from "../routes";

afterEach(() => window.history.replaceState(null, "", "/"));

test("pathname /studio is the studio app, not a dashboard page", () => {
  window.history.replaceState(null, "", "/studio");
  expect(pickApp(window.location.pathname)).toBe("studio");
});

test("the hash picks the dashboard page", () => {
  window.history.replaceState(null, "", "/#/review");
  expect(currentPage()).toBe("review");
});

test("hash studio is no longer a dashboard page and falls back to jobs", () => {
  window.history.replaceState(null, "", "/#/studio");
  expect(currentPage()).toBe("jobs");
});

test.each(["#/studio", "#studio", "#/studio/"])("old bookmark %s redirects to /studio", (hash) => {
  const replace = vi.fn();
  expect(redirectLegacyStudioHash({ hash, replace })).toBe(true);
  expect(replace).toHaveBeenCalledWith("/studio");
});

test.each(["", "#/jobs", "#/studios"])("hash %j does not redirect", (hash) => {
  const replace = vi.fn();
  expect(redirectLegacyStudioHash({ hash, replace })).toBe(false);
  expect(replace).not.toHaveBeenCalled();
});
