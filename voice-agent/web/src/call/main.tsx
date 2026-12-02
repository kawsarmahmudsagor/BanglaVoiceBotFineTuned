import { createRoot } from "react-dom/client";
import CallApp from "./CallApp";
import "@fontsource-variable/public-sans";
import "@fontsource-variable/bricolage-grotesque";
import "@fontsource/noto-sans-bengali/bengali-400.css";   // bundled: Bangla renders offline
import "@fontsource/noto-sans-bengali/bengali-600.css";
import "./call.css";

// No StrictMode: its double-mounted effects would open two WebSockets in dev, and
// the single-client server would answer the second with session_busy.
createRoot(document.getElementById("root")!).render(<CallApp />);
