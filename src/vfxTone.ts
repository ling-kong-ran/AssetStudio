import * as T from "three";

/** Linear colour of a layer of this tone (core_daemon/vfx_design.py tone_color): gold,
 * neutral and char are fixed, the others derive from the item colour. Neutral stays grey in
 * smoke; char is a near-black soot for scorch marks and the darkest smoke. */
export function toneColor(target: T.Color, tone: string | undefined) {
  if (tone === "gold") target.setRGB(0.99, 0.64, 0.22);
  if (tone === "neutral") target.setRGB(0.52, 0.49, 0.42);
  if (tone === "char") target.setRGB(0.014, 0.012, 0.011);
  if (tone === "light") target.lerp(new T.Color(1, 1, 1), 0.48);
  if (tone === "deep") target.multiplyScalar(0.46);
  return target;
}
