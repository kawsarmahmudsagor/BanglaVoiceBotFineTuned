import { pickApp } from "../routes";

test.each(["/studio", "/studio/", "/studio//"])("%s picks the studio app", (p) => {
  expect(pickApp(p)).toBe("studio");
});

test.each(["/", "", "/index.html", "/studios", "/studio/x"])("%s picks the dashboard", (p) => {
  expect(pickApp(p)).toBe("dashboard");
});
