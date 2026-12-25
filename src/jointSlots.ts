import { t } from "./i18n";

export type Lane = "torso" | "arms" | "legs" | "other";

interface JointSlot {
  label: () => string;
  lane: Lane;
  /** The hand a finger belongs to. */
  hand?: "left_hand" | "right_hand";
  /** The end of a limb: the two joints that carry it. */
  limb?: readonly [upper: string, mid: string];
}

const FINGERS: Array<[slot: string, left: (n: number) => string, right: (n: number) => string]> = [
  ["thumb", (n) => t("左手拇指第 {n} 节", { n }), (n) => t("右手拇指第 {n} 节", { n })],
  ["index", (n) => t("左手食指第 {n} 节", { n }), (n) => t("右手食指第 {n} 节", { n })],
  ["middle", (n) => t("左手中指第 {n} 节", { n }), (n) => t("右手中指第 {n} 节", { n })],
  ["ring", (n) => t("左手无名指第 {n} 节", { n }), (n) => t("右手无名指第 {n} 节", { n })],
  ["little", (n) => t("左手小指第 {n} 节", { n }), (n) => t("右手小指第 {n} 节", { n })],
];

const fingers = (side: "left" | "right") => FINGERS.flatMap(([finger, left, right]) => [1, 2, 3].map((n): [string, JointSlot] =>
  [`${side}_${finger}_${n}`, { label: () => (side === "left" ? left : right)(n), lane: "arms", hand: `${side}_hand` }]));

/** The joints of a rig map (`SKELETON_STANDARD_MAPS` in `core_daemon/motion_edit.py`), in the order they are listed in. */
const SLOTS = new Map<string, JointSlot>([
  ["hips", { label: () => t("骨盆"), lane: "torso" }],
  ["spine", { label: () => t("脊柱"), lane: "torso" }],
  ["chest", { label: () => t("胸腔"), lane: "torso" }],
  ["upper_chest", { label: () => t("上胸"), lane: "torso" }],
  ["neck", { label: () => t("颈部"), lane: "torso" }],
  ["head", { label: () => t("头部"), lane: "torso" }],
  ["jaw", { label: () => t("下颌"), lane: "torso" }],
  ["left_shoulder", { label: () => t("左锁骨"), lane: "arms" }],
  ["left_upper_arm", { label: () => t("左肩"), lane: "arms" }],
  ["left_lower_arm", { label: () => t("左肘"), lane: "arms" }],
  ["left_hand", { label: () => t("左手腕"), lane: "arms", limb: ["left_upper_arm", "left_lower_arm"] }],
  ["right_shoulder", { label: () => t("右锁骨"), lane: "arms" }],
  ["right_upper_arm", { label: () => t("右肩"), lane: "arms" }],
  ["right_lower_arm", { label: () => t("右肘"), lane: "arms" }],
  ["right_hand", { label: () => t("右手腕"), lane: "arms", limb: ["right_upper_arm", "right_lower_arm"] }],
  ["left_upper_leg", { label: () => t("左髋"), lane: "legs" }],
  ["left_lower_leg", { label: () => t("左膝"), lane: "legs" }],
  ["left_foot", { label: () => t("左脚踝"), lane: "legs", limb: ["left_upper_leg", "left_lower_leg"] }],
  ["left_toes", { label: () => t("左脚掌"), lane: "legs" }],
  ["right_upper_leg", { label: () => t("右髋"), lane: "legs" }],
  ["right_lower_leg", { label: () => t("右膝"), lane: "legs" }],
  ["right_foot", { label: () => t("右脚踝"), lane: "legs", limb: ["right_upper_leg", "right_lower_leg"] }],
  ["right_toes", { label: () => t("右脚掌"), lane: "legs" }],
  ...fingers("left"),
  ...fingers("right"),
]);

export const JOINT_SLOTS: readonly string[] = [...SLOTS.keys()];

/** What a joint is called. A slot that only a person's own rig map has is shown as it is written there. */
export const jointLabel = (slot: string): string => SLOTS.get(slot)?.label() ?? slot;
export const laneOf = (slot: string): Lane => SLOTS.get(slot)?.lane ?? "other";
export const handOf = (slot: string): string | null => SLOTS.get(slot)?.hand ?? null;
export const limbOf = (slot: string) => SLOTS.get(slot)?.limb ?? null;
/** The joints whose keys make up the pose of one: a hand or a foot is where its limb brings it. */
export const posedWith = (slot: string): readonly string[] => [...(limbOf(slot) ?? []), slot];
