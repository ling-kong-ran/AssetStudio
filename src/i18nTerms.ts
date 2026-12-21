import { t, tc } from "./i18n";
import type { EffectKind } from "./types";

// Labels of the effect-kind enum. Names, descriptions, categories, tags, layer and node names of
// built-in effects are content data: they are shown through tc() (src/i18n.ts, docs/I18N.md 15).

const KIND_NAMES: Record<EffectKind, () => string> = {
  rune: () => t("符文"),
  portal: () => t("传送门"),
  sparks: () => t("火花"),
  trail: () => t("拖尾"),
  shockwave: () => t("冲击波"),
  mist: () => t("迷雾"),
  fissure: () => t("地裂"),
  lightning: () => t("电弧"),
  slash: () => t("重斩"),
  beam: () => t("光束"),
  shield: () => t("护盾"),
  vortex: () => t("旋涡"),
  meteor: () => t("陨星"),
  frost: () => t("冰爆"),
  flame: () => t("烈焰"),
};

export function localizeEffectKind(kind: EffectKind): string {
  return KIND_NAMES[kind]?.() ?? kind;
}

/** Short label of a VFX category in filters and cards ("战斗特效" shows as "战斗"); other categories through tc(). */
export function localizeVfxCategory(category: string): string {
  if (category.startsWith("战斗")) return t("战斗"); // i18n-ignore: category data
  if (category.startsWith("环境")) return t("环境"); // i18n-ignore: category data
  if (category.startsWith("交互")) return t("交互"); // i18n-ignore: category data
  return tc(category);
}
