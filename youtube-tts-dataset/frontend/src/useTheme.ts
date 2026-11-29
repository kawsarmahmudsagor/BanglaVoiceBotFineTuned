import { useEffect, useState } from "react";
import type { IconName } from "./components/Icon";
import { readStored, writeStored } from "./storage";

export const THEMES = ["system", "light", "dark"] as const;
export type Theme = (typeof THEMES)[number];
export const THEME_ICON: Record<Theme, IconName> = { system: "monitor", light: "sun", dark: "moon" };

/** Theme choice under `ytds.theme`; "system" follows the OS. Cycles system -> light -> dark. */
export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    const t = readStored("ytds.theme");
    return THEMES.includes(t as Theme) ? (t as Theme) : "system";
  });
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") delete root.dataset.theme;
    else root.dataset.theme = theme;
    writeStored("ytds.theme", theme);
  }, [theme]);
  const cycle = () => setTheme((t) => THEMES[(THEMES.indexOf(t) + 1) % THEMES.length]);
  return [theme, cycle];
}
