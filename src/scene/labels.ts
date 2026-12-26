import { t } from "../i18n";

/** What the fields of a shot are called in the interface. A name that means something else in one place has an entry with
 * its owner: `pose.target`. tests/backend/scene/test_scene_format.py holds this table against the format. */
const FIELDS: Record<string, () => string> = {
  mm: () => t("焦距"),
  sensor: () => t("感光高度"),
  fStop: () => t("光圈"),
  focus: () => t("对焦"),
  subjects: () => t("拍摄主体"),
  fill: () => t("占画面"),
  height: () => t("取哪一段"),
  side: () => t("方位"),
  tilt: () => t("俯角"),
  roll: () => t("画面倾斜"),
  offset: () => t("偏离中心"),
  follow: () => t("跟随"),
  position: () => t("机位（米）"),
  target: () => t("看向（米）"),
};
const HINTS: Record<string, () => string> = {
  mm: () => t("取景相同时，短焦站得近、纵深被拉开，长焦站得远、纵深被压平。"),
  sensor: () => t("相机感光面的高度，不设就是 24 mm。"),
  fStop: () => t("数值越小，对焦以外越模糊。不设时全部清晰。"),
  focus: () => t("设了光圈后，哪里清晰。"),
  subjects: () => t("画面拍谁。不设时拍场景里除布景以外的所有东西。"),
  fill: () => t("主体一共占画面高或宽的多少，先到哪边算哪边。超过 100% 会切掉一部分。"),
  height: () => t("只拍主体从下到上的这一段，0 是脚，100% 是顶。"),
  side: () => t("相机站在主体的哪一侧：0° 正面，90° 主体左侧，180° 背面。"),
  tilt: () => t("向下看多少度，负数是从低处往上看。"),
  roll: () => t("正数让地平线向右倾。"),
  offset: () => t("把主体从画面中心移开：向右、向上各占画面的多少。"),
  follow: () => t("开头定好后不动，或一直跟着主体走。"),
};
const OPTIONS: Record<string, () => string> = {
  start: () => t("开头定好"),
  always: () => t("一直跟随"),
  linear: () => t("匀速"),
  in: () => t("慢慢开始"),
  out: () => t("慢慢停下"),
  smooth: () => t("慢起慢停"),
  subject: () => t("拍摄主体"),
};
const AXES: Record<string, () => string[]> = {
  height: () => [t("从"), t("到")],
  offset: () => [t("向右"), t("向上")],
  position: () => ["X", "Y", "Z"],
  target: () => ["X", "Y", "Z"],
};

const named = (table: Record<string, () => string>, owner: string, name: string) => (table[`${owner}.${name}`] ?? table[name])?.();
export const fieldLabel = (owner: string, name: string) => named(FIELDS, owner, name) ?? name;
export const fieldHint = (owner: string, name: string) => named(HINTS, owner, name);
export const optionLabel = (name: string) => OPTIONS[name]?.() ?? name;
export const axisLabels = (name: string) => AXES[name]?.();
