import "./index.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { applyTheme, getSettings } from "./stores/settings";

applyTheme(getSettings().theme);
// Acompanha a preferência do sistema quando o tema é "system".
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => applyTheme(getSettings().theme));

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
