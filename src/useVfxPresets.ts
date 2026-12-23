import { usePresetList } from "./presets";
import { VFX_PRESETS_ROUTE, type VfxPreset } from "./vfxPresets";

/** The VFX library, what ships with the app and the cloud catalogue: name, thumbnail and what each preset is for this account. */
export function useVfxPresets() {
  return usePresetList<VfxPreset>(VFX_PRESETS_ROUTE);
}
