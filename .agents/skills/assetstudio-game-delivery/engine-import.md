# Engine Import & Publishing (`engine-import`)

## 1. Static checks vs real engine verification
AssetStudio's delivery bundles include re-import validation in Blender (triangle count within ±1%, bounds within ±0.5%, packed textures, and LOD count) plus engine readiness metadata. Those are **static bundle checks** — always remind the user to verify materials, pivots, colliders, and LOD switches inside the target engine.

## 2. Publishing into a game project
Use `assets(action="publish")` once the asset is archived:
```json
assets(action="publish", asset_id="<glb_id>", target="godot", project_path="/abs/path/project", open_engine=false)
```
- **`blender`**: imports via `bridges/blender/import_glb.py` (available on all tiers).
- **`godot`**: exports GLB + `bridges/godot/import_model.gd` helper for Godot 4 (`+Y` up, metres).
- **`unity`**: exports GLB + `bridges/unity/AssetStudioBridge.cs` setup + packed ORM/MetallicSmoothness textures.
- **`unreal`**: exports GLB/FBX + Unreal assembly/import script; `compact_textures` deduplicates identical glTF sampler/image pairs so Unreal does not create duplicate texture assets.

## 3. Managing the archived asset
- Inspect metadata & disk path: `assets(action="get", asset_id="<glb_id>")`.
- Check revision lineage: `assets(action="history", asset_id="<glb_id>")`.
- Rename or tag for search/filtering: `assets(action="tag", asset_id="<glb_id>", name="...", category="...", tags=["..."])`.
- List across all projects: `assets(action="list", project="all")`.
- Use the archived `assetId` directly in `scene(action="compose")` or `scene(action="add_actor")`, or rig/animate it in `motion`.
