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

### Updating a delivered model (Godot, Unity, Unreal)
A plain `publish` adds the model next to what is there. To replace an earlier version and keep the references to it and the changes made in the project:
```json
assets(action="deliveries", asset_id="<new_glb_id>", target="unity", project_path="/abs/path/project")
// -> {delivered: false, updatable: [{assetId, name, path, direct}]}
assets(action="publish", asset_id="<new_glb_id>", target="unity", project_path="/abs/path/project", replaces="<assetId from updatable>")
```
- Update only when the user asked to replace the model in the game; with several entries in `updatable`, ask which one.
- `direct: true` means one was made from the other and both are the same kind of asset. The rest only share a source, for example two clips made for one character.
- `missingParts` in the result lists parts and clips the old version had and the new one does not. In Godot and Unity, changes the project made on those parts no longer apply; in Unreal the old part or clip stays as its own asset. Tell the user.
- `keptAssets` lists materials, textures and clips the project had changed. They stay as they were, so they may not fit the new version: tell the user.
- Unreal: the editor must be closed (409 otherwise). An update takes one or two editor starts. Meshes are matched by asset name; if none matches, or a static model became a skinned one, the answer is 409: publish it as a new asset.
- To go back, publish the older version with `replaces` set to the newer one.
- Blender and UE5 bundles nobody imported answer 422: publish those as new assets.

## 3. Managing the archived asset
- Inspect metadata & disk path: `assets(action="get", asset_id="<glb_id>")`.
- Check revision lineage: `assets(action="history", asset_id="<glb_id>")`.
- Rename or tag for search/filtering: `assets(action="tag", asset_id="<glb_id>", name="...", category="...", tags=["..."])`.
- List across all projects: `assets(action="list", project="all")`.
- Use the archived `assetId` directly in `scene(action="compose")` or `scene(action="add_actor")`, or rig/animate it in `motion`.
