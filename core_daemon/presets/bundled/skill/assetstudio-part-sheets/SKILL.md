---
name: assetstudio-part-sheets
description: Use when decomposing a complex multi-part 3D concept into isolated 2x2 component sheets, reviewing each sheet, and assembling them into a game asset.
---

# Part Sheets & Modular Assembly (`component_views` + `build_game_asset`)

## Workflow nodes
Follow the assigned split, draw or blueprint section of `workflow-nodes.md`. One reusable prototype may have many placements. Keep attached detail on its host. Draw missing evidence only when assigned. The top view has the front down.

## Standalone jobs
- A concept has multiple occluded or distinct functional assemblies where a single whole-object turnaround merges parts or hides interior faces.
- For simpler single-body concepts, use `assetstudio-modeling` (`create_asset`) instead.

## Steps
1. **Inspect the source**: call `model_3d(action="component_views", params={"ref_image_path": "/abs/path/concept.png", "target_length": 1.2})` (`target_length` is the longest side of the whole object in metres and is required in this first call only; always pass the latest `data.id` as top-level `job_id`).
2. **Plan functional assemblies and contracts**: submit `params.inventory` (mapping each id to an observation in the original) and `params.components` with `id`, `label`, `description`, `details` (list of visible features), `center_y_up`, `size_y_up` (metres, Y-up), plus optional `placements`, `interfaces` (attach point, mating shape/size, clearance, `joint`), `material`, `palette`, `triangle_budget`, and `texture_budget_px`.
   - The person limits how many components are drawn and built on their own, counted without `mirror_of` / `instance_of` ones and without copies. The first answer names the number. Plan within it before any sheet is drawn: join fixed neighbours and name what was joined in `details`.
   - Repeated identical parts belong on ONE component via `placements` (or `mirror_of` / `instance_of`): they are built ONCE and instanced during assembly, never modelled again per copy.
   - Add `view_notes` for orientation/occlusion, `radial_counts` (3..90, more cannot be counted in a picture) for countable circular patterns, and `isolate_first: true` for small parts attached to neighbors.
   - Sheets must come from AssetStudio's configured image channel OR your own image tool passed via `sheet_path`. Never crop, trace, paint over tiles, or substitute mesh renders.
3. **Poll while generating**: keep the server alive and poll `model_3d(action="component_views", job_id="<cs_id>")` until `stage` is `"review"` or `"incomplete"`.
4. **Review and repair every sheet**: open `reviewPath` and every `sheetPath` at native size (grid: `iso, top / front, right`). Fix defects in one batched pass (`correction` + `redraw_views`/`redraw_boxes`), then record per-view and per-detail reviews bound to `sheetSha256`.
5. **Model the assigned component**:
   - **Hard-surface / mechanical / architectural / parametric parts**: build crisp named meshes with `model_3d(action="blender_build", params={"script_path": "...", "category": "scene_prop", "preserve_parts": True, "bake_ao": False, "bake_pbr": False})` and bind via `component_assets={"core": {"asset_id": "glb-...", "preserve_nodes": True}}`.
   - Use online generation only for an explicitly assigned provider task with an isolated single view. Shape alone never selects a provider.

## Complete worked example
```json
// 1. Initialize component set from whole concept
model_3d(action="component_views", params={"ref_image_path": "/abs/path/generator.png", "target_length": 0.8})
// -> data.id = "cs_a1b2..."

// 2. Submit inventory and 2 functional units + 1 mirrored wheel
model_3d(action="component_views", job_id="cs_a1b2...", params={
  "inventory": {"chassis": "main engine housing with vents", "wheel_l": "left spoked wheel", "wheel_r": "symmetric right wheel"},
  "components": [
    {"id": "chassis", "label": "Chassis", "description": "Steel generator housing excluding wheels", "details": ["louvered side vents", "top fuel cap"], "center_y_up": [0, 0.35, 0], "size_y_up": [0.5, 0.45, 0.7]},
    {"id": "wheel_l", "label": "Left Wheel", "description": "Spoked rubber wheel excluding axle frame", "details": ["6 spokes", "treaded rim"], "radial_counts": {"right": 6}, "center_y_up": [-0.3, 0.15, 0.2], "size_y_up": [0.08, 0.3, 0.3]},
    {"id": "wheel_r", "label": "Right Wheel", "mirror_of": "wheel_l", "center_y_up": [0.3, 0.15, 0.2], "size_y_up": [0.08, 0.3, 0.3]}
  ]
})

// 3. After polling to review and inspecting sheets, record review
model_3d(action="component_views", job_id="cs_c3d4...", params={
  "components": [
    {"id": "chassis", "review": {"accept": true, "sheet_sha256": "<sha>", "views": {"iso": "clean box housing", "top": "cap centered", "front": "symmetric vents", "right": "correct depth"}, "details": ["vents recessed cleanly", "fuel cap raised on top"]}},
    {"id": "wheel_l", "review": {"accept": true, "sheet_sha256": "<sha>", "views": {"iso": "clean wheel", "top": "proper width", "front": "rim profile accurate", "right": "6 distinct spokes"}, "details": ["6 evenly spaced spokes", "treaded outer tire"]}}
  ]
})

// 4. Assemble and build LODs + engine bundle
model_3d(action="build_game_asset", params={"component_set_id": "cs_e5f6...", "budget": 16000, "platform": "pc"})
```

## Decisions that go wrong most often
- Group trim and fasteners inside their parent assembly's `details`. Count reusable parts separately from functional groups and placement count.
- **Cropping the source image as a `sheet_path`**: strictly forbidden; sheets must be freshly generated isolated 2x2 drawings.
- **Forgetting to update `job_id`**: every revision returns a NEW `data.id`; always pass the latest `data.id`.
- **Approving without inspecting `inspectionPath` clay renders**: the clay render shows geometry only. A feature the sheet shows as raised, recessed or open and the clay does not needs geometry via `blender_build` + `component_assets`.

## Stop conditions
- **Done**: every component's `inspectionPath` (color + clay), `contactChecks`, and `clayRadialCounts` pass.
- **Hand back to user**: `imageRedrawAvailable` is false and you have no image tool, or a component fails repeatedly after changing strategy. Give the honest reason.
