// Darkroom design system first: tokens (both themes, bundled IBM Plex fonts), then the opt-in component sheet.
import "./design/tokens.css";
import "./design/ui.css";
import { warmDrafts } from "./draftTextures";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { initI18n, onLocaleChange, t } from "./i18n";
import "./studio.css";
import "./theme.css";
import "./theme-scene.css";
import "./theme-production.css";
import "./theme-dark.css";
import "./theme-studio-extensions.css";
import "./workbench.css";

// Default to Apple Pro Dark graphite; persisted in localStorage for 1-click toggle.
try {
  const savedTheme = localStorage.getItem("asset-studio.theme");
  document.documentElement.dataset.theme = savedTheme === "light" ? "light" : "dark";
} catch {
  document.documentElement.dataset.theme = "dark";
}

const showTitle = () => {
  document.title = t("AssetStudio · AI 游戏资产工作区");
};

// The first paint waits for the interface language (instant for Chinese, one local chunk otherwise),
// so no frame shows untranslated text.
void Promise.all([initI18n(), warmDrafts()]).then(() => {
  showTitle();
  onLocaleChange(showTitle);
  createRoot(document.getElementById("root")!).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
});
