---
name: assetstudio-character-assembly
description: Use when combining a rigged character GLB and retargeted motion clips into a saved Character Assembly and baking it to one multi-clip GLB.
---

# Character Assembly (Rig + Motion Clips)

## When to use
- You already have a rigged character GLB (`rig_asset_id`) and one or more compatible motion clip assets, and want to bundle them into one reusable character preset and bake a multi-clip game GLB.
- Do **not** use to author or retarget individual motion clips (use `assetstudio-motion` first) or to stage multiple actors, cameras, and audio (use `assetstudio-scene`).

## Steps
1. **Verify inputs exist in the library**:
   - List stored GLBs via `assets(action="list")` and existing assemblies via `character_assembly(action="list")`.
   - Confirm each motion clip is already retargeted/compatible with the target rig (use `motion(action="retarget")` if needed).
2. **Save (or update) the assembly**:
   ```json
   character_assembly(
     action="save",
     name="Paladin_CombatSet",
     rig_asset_id="glb-hero01",
     clips=[{"assetId": "glb-idle01", "name": "Idle"}, {"assetId": "glb-slash01", "name": "Slash"}],
     tags=["character", "combat"]
   )
   ```
   Pass `assembly_id="<existing_id>"` to update an existing assembly in place.
3. **Bake into one archived multi-clip GLB**:
   ```json
   character_assembly(action="bake", assembly_id="<asm_id>", replace_previous_bake=true)
   ```
   Set `replace_previous_bake=false` only when you intentionally want to keep older baked GLB revisions in the library.
4. **Verify & hand off**:
   - Inspect the baked GLB via `assets(action="get", asset_id="<baked_id>")` or `motion(action="audit_quality", asset_id="<baked_id>")`.
   - Use the baked `assetId` in `scene(action="add_actor")`, `scene(action="compose")`, or `assets(action="publish")`.
   - Remove obsolete records with `character_assembly(action="delete", assembly_id="<asm_id>")`.

## Stop conditions
- **Done**: `character_assembly(action="bake")` succeeds, returns an archived `assetId` containing all requested clips, and passes `motion(action="audit_quality")` if checked.
- **Hand back to user**: missing rig asset ID or incompatible skeleton hierarchy requiring manual retargeting.

## Complete worked example
```json
// 1. Check existing assemblies
character_assembly(action="list")

// 2. Save assembly combining hero rig and 2 clips
character_assembly(
  action="save",
  name="Scout_Locomotion",
  rig_asset_id="glb-scout_rig",
  clips=[
    {"assetId": "glb-scout_idle", "name": "Idle"},
    {"assetId": "glb-scout_run", "name": "Run"}
  ],
  tags=["scout"]
)
// -> returns {assembly: {id: "asm_12ab..."}}

// 3. Bake into a single multi-clip GLB
character_assembly(action="bake", assembly_id="asm_12ab...", replace_previous_bake=true)
// -> returns baked asset record with id "glb-baked..."
```

## Decisions that go wrong most often
- **Mixing un-retargeted clips onto a different skeleton**: always retarget clips onto `rig_asset_id` first via `motion(action="retarget")`, or the baked animations will deform or fail.
- **Leaving orphaned baked GLBs**: keep `replace_previous_bake=true` during iterative tweaks so the library stays clean.
