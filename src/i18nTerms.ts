import { t, tc } from "./i18n";

/** Short label of a VFX category in filters and cards ("战斗特效" shows as "战斗"); other categories through tc(). */
export function localizeVfxCategory(category: string): string {
  if (category === "战斗特效") return t("战斗"); // i18n-ignore: category data
  if (category === "环境特效") return t("环境"); // i18n-ignore: category data
  if (category === "交互特效") return t("交互"); // i18n-ignore: category data
  return tc(category);
}
