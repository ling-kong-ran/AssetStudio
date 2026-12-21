import { Moon, Sun } from "lucide-react";
import { LOCALES, useT, type Locale } from "../i18n";
import { Select } from "../shell/Plate";
import { PaneHead, SettingsRow, SettingsSection } from "./shared";

export default function AppearancePane({
  locale,
  onLocale,
  theme,
  onTheme,
}: {
  locale: Locale;
  onLocale: (next: Locale) => void;
  theme: "dark" | "light";
  onTheme: (next: "dark" | "light") => void;
}) {
  const t = useT();
  const localeName = LOCALES.find((l) => l.id === locale)?.name ?? locale;

  return (
    <div className="sw-pane">
      <PaneHead
        title={t("语言与外观")}
        state={`${localeName} · ${theme === "dark" ? t("深色") : t("浅色")}`}
      />
      <div className="sw-pane-body">
        <SettingsSection title={t("界面")}>
          <SettingsRow label={t("界面语言")}>
            <Select
              label={t("界面语言")}
              value={locale}
              onChange={(v) => onLocale(v as Locale)}
              options={LOCALES.map((l) => ({ value: l.id, label: l.name }))}
              className="sw-field-md"
            />
          </SettingsRow>
          <SettingsRow label={t("外观主题")}>
            <div className="seg" role="radiogroup" aria-label={t("外观主题")}>
              <button
                type="button"
                role="radio"
                aria-checked={theme === "dark"}
                className={theme === "dark" ? "is-active" : undefined}
                onClick={() => onTheme("dark")}
              >
                <Moon className="i sm" />
                <span>{t("深色")}</span>
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={theme === "light"}
                className={theme === "light" ? "is-active" : undefined}
                onClick={() => onTheme("light")}
              >
                <Sun className="i sm" />
                <span>{t("浅色")}</span>
              </button>
            </div>
          </SettingsRow>
        </SettingsSection>
      </div>
    </div>
  );
}
