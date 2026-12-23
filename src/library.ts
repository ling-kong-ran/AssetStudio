// Finished presets come from the daemon (core_daemon/vfx_library.py, src/vfxPresets.ts): nothing here ships a design.
import type { VfxCategory } from "./types";

export const VFX_CATEGORIES: readonly VfxCategory[] = [
  "战斗特效",
  "环境特效",
  "交互特效",
];
