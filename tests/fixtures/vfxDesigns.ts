import fixture from "./vfx-designs.json" with { type: "json" };
import type { VfxGraph } from "../../src/vfx";

// Synthetic designs for browser tests (planned by the local planner, see tests/backend/vfx_designs.py). Finished
// presets are cloud presets and are not in the repository.
type Name = "campfire" | "shield" | "strike" | "rain";
type Fields = { name: string; kind: string; color: string; category: string; tags: string[] };

export const design = (name: Name): VfxGraph => structuredClone(fixture.designs[name] as unknown as VfxGraph);
export const fields = (name: Name): Fields => structuredClone(fixture.items[name] as Fields);
