import { createRoot } from "react-dom/client";
import App from "./App";
// Noto Sans Bengali bundled (Bengali subset, 400/600), so Bangla renders without internet access.
import "@fontsource/noto-sans-bengali/bengali-400.css";
import "@fontsource/noto-sans-bengali/bengali-600.css";
import "./styles.css";

// No StrictMode: its double-mounted effects would open two WebSockets in dev, and
// the single-client server would answer the second with session_busy.
createRoot(document.getElementById("root")!).render(<App />);
