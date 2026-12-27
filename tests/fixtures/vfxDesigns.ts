import { readFileSync } from "node:fs";
import type { VfxGraph } from "../../src/vfx";

// The synthetic designs of tests/fixtures/vfx, one file each, the way the workshop saves a source file. The backend
// tests render the same files. Finished presets are cloud presets and are not in the repository.
export type DesignName = "area_burst" | "lasting_aura" | "lightning" | "melee_slash" | "held_lines" | "on_a_body" | "projectile_impact" | "shield" | "swept_surface" | "travelling_shot" | "weather";
type Source = { name: string; color: string; category: string; graph: VfxGraph };

const read = (name: DesignName): Source => JSON.parse(readFileSync(new URL(`./vfx/${name}.json`, import.meta.url), "utf8"));

export const design = (name: DesignName): VfxGraph => read(name).graph;
export function fields(name: DesignName) {
  const { name: title, color, category } = read(name);
  return { name: title, color, category, tags: ["测试"] };
}
