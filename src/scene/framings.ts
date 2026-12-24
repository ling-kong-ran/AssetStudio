import { t } from "../i18n";
import type { Framing } from "../types";

/** Values of the framing of a shot that are often wanted together. Applied they stand in its fields like any others. */
export interface Ready {
  id: string;
  label: string;
  values: Partial<Framing>;
}
const ready = (id: string, label: () => string, values: Partial<Framing>): Ready => ({ id, get label() { return label(); }, values });

export const READY: { id: string; label: string; options: Ready[] }[] = [
  {
    id: "size",
    get label() { return t("景别"); },
    options: [
      ready("far", () => t("远景"), { fill: 0.35, height: [0, 1] }),
      ready("full", () => t("全景"), { fill: 0.82, height: [0, 1] }),
      ready("half", () => t("中景"), { fill: 0.86, height: [0.5, 1] }),
      ready("near", () => t("近景"), { fill: 0.8, height: [0.75, 1] }),
      ready("close", () => t("特写"), { fill: 0.86, height: [0.85, 1] }),
    ],
  },
  {
    id: "side",
    get label() { return t("方位"); },
    options: [
      ready("front", () => t("正面"), { side: 0 }),
      ready("quarter", () => t("斜前"), { side: 35 }),
      ready("left", () => t("左侧"), { side: 90 }),
      ready("right", () => t("右侧"), { side: -90 }),
      ready("back", () => t("背面"), { side: 180 }),
    ],
  },
  {
    id: "tilt",
    get label() { return t("高低"); },
    options: [
      ready("low", () => t("低角度"), { tilt: -20 }),
      ready("level", () => t("平视"), { tilt: 0 }),
      ready("above", () => t("高角度"), { tilt: 35 }),
      ready("top", () => t("正上方"), { tilt: 85 }),
    ],
  },
];

const equal = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
/** Whether a framing has these values. `rest` is what a left-out field means. */
export const isReady = (frame: Framing, one: Ready, rest: Record<string, unknown>) =>
  Object.entries(one.values).every(([key, value]) => equal(frame[key as keyof Framing] ?? rest[key], value));

/** The framing with these values. What says no more than its absence is left out. */
export function withReady(frame: Framing, one: Ready, rest: Record<string, unknown>): Framing {
  const next = { ...frame, ...one.values };
  return Object.fromEntries(Object.entries(next).filter(([key, value]) => !(key in rest) || !equal(value, rest[key]))) as unknown as Framing;
}
