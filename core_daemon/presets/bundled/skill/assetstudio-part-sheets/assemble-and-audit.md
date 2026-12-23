# Assemble and Audit Component Assets (`assemble-and-audit`)

## 1. Run assembly & game packaging
```json
model_3d(action="build_game_asset", params={
  "component_set_id": "<latest_cs_id>",
  "budget": 24000,
  "category": "medium_prop",
  "platform": "pc"
})
```
- You can adjust per-unit `method` (`auto`, `axial`, `component_loft`, `visual_hull`, `part_hull`) or placement on `component_views` without triggering any image redraw.

## 2. Inspect actual 3D geometry (color + clay)
- Open every `componentModels[].inspectionPath` at close range. Compare generated drawings against both **color** and **clay** renders.
- Inspect `assemblyRenders`, `contactChecks`, independent pivots, underside/back views, and LOD meshes (triangle counts alone do not catch collapsed geometry).
- Any relief, seam, vent, or opening that only exists in color paint and vanishes in clay must be rebuilt as real geometry.

## 3. Replace weak components via Blender
1. Author crisp meshes in Blender with each moving part's origin on its pivot axis and call:
   ```json
   model_3d(action="blender_build", params={"script_path": "/abs/path/part.py", "category": "scene_prop", "preserve_parts": true, "bake_ao": false, "bake_pbr": false})
   ```
2. Re-run `build_game_asset` with `component_assets`:
   ```json
   model_3d(action="build_game_asset", params={
     "component_set_id": "<latest_cs_id>",
     "component_assets": {"core": {"asset_id": "glb-...", "nodes": ["Case", "Lid"], "preserve_nodes": true}}
   })
   ```
   `preserve_nodes: true` keeps separate roots and pivots per mesh (check `components[].nodes[].pivotYUp`), while mirroring updates both donor and mirror automatically.

## 4. Complete a tracked task
Call `model_3d(action="task_complete")` with the assembled `asset_id` and `params.deliverables.componentReviews`:
- Map each independent component ID to `{"accept": true, "masterSha256": "<componentModels[].masterSha256>", "details": ["close-up finding per detail in order"]}`.
- For every `uncertain` view in `clayRadialCounts`, add `"radialReviews": {"front": {"count": 8, "observation": "counted 8 distinct cutouts clockwise on clay render"}}`. Never approve a count mismatch.
- Note that inferred sheets are never held-out observations.
