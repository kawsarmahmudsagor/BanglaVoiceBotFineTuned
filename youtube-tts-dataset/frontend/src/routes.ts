export type AppName = "studio" | "dashboard";

/** Which top-level app a pathname belongs to. The backend serves index.html at /studio and /studio/. */
export function pickApp(pathname: string): AppName {
  return pathname.replace(/\/+$/, "") === "/studio" ? "studio" : "dashboard";
}
