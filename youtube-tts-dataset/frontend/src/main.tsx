import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App, redirectLegacyStudioHash } from "./App";
import { pickApp } from "./routes";
import { StudioApp } from "./studio/StudioApp";
import "./styles/tokens.css";
import "./styles/components.css";
import "./styles/dashboard.css";
import "./styles/studio.css";

const studio = pickApp(window.location.pathname) === "studio";
if (!studio) redirectLegacyStudioHash();

createRoot(document.getElementById("root")!).render(
  <StrictMode>{studio ? <StudioApp /> : <App />}</StrictMode>,
);
