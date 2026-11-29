import { render } from "@testing-library/react";
import { ICON_NAMES, Icon } from "../components/Icon";

test.each(ICON_NAMES)("icon %s is a decorative 20px svg", (name) => {
  const { container } = render(<Icon name={name} />);
  const svg = container.querySelector("svg")!;
  expect(svg.getAttribute("aria-hidden")).toBe("true");
  expect(svg.getAttribute("width")).toBe("20");
  expect(svg.getAttribute("stroke")).toBe("currentColor");
  expect(svg.childElementCount).toBeGreaterThan(0);
});
