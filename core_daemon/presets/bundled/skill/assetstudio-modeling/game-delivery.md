# Game Delivery (`game-delivery`)

For full budget tables and engine import verification, see `assetstudio-game-delivery` (`reference-budgets` and `engine-import`).

## 1. Pre-delivery scene hygiene
- Delete all helper objects (`Carved_BaseMesh`, temporary boolean cutters).
- Ground the mesh at bottom-center origin (`X=0`, `Y=0` centered, `min Z = 0.0`).
- Pass real-world longest dimension in metres as `target_length`.

## 2. Triangle budgets & quad quality (`core_daemon/data/game_budgets.json`)
- Preserve the editable high-poly source. Apply delivery constraints only to derived assets.
- Read the current task's `gameBudgets` and target platform for LOD levels, triangle limits, topology checks, texel density and texture limits. Respect task overrides.

## 3. Run multi-format delivery and re-import check
```json
model_3d(action="blender_session", params={
  "session_id": "<task_id>", "op": "deliver",
  "category": "medium_prop", "platform": "pc",
  "engines": ["generic", "unreal", "unity", "godot"],
  "formats": ["glb", "fbx", "obj", "usd", "blend"],
  "collision": true, "target_length": 1.2,
  "ref_4view_path": "<4view.png>", "task_id": "<task_id>", "name": "<asset_name>"
})
```
- All engine presets (`generic`, `unreal`, `unity`, `godot`) and formats (`glb`, `fbx`, `obj`, `usd`, `blend`) are available on every plan, and exports may be used commercially: GLB extras and bundle manifests carry `licence: "commercial"` with `licenceUntil: "perpetual"`, or the subscription's end date `YYYY-MM-DD` when paid cloud content is inside.
- Run `fit_iso_camera` first and pass `ref_4view_path` so automatic retopo runs `isoGuard` (up to 3 retries with +25% budget bump if `iso` drops > 1 point).
- Every exported file is re-imported in a clean scene to verify triangles (±1%), dimensions (±0.5%), textures, and LOD count. If delivery fails, call `model_3d(action="task_fail")` with the real reason.

## 4. Complete the task and optionally publish
After the final `task_update` includes `isoScored: true`, call:
```json
model_3d(action="task_complete", params={"task_id": "<task_id>", "asset_id": "<deliver.assetId>", "deliverables": "<deliver>"})
```
To wire the asset into an engine project, call `assets(action="publish", asset_id="<assetId>", target="unity|unreal|godot|blender")`.
