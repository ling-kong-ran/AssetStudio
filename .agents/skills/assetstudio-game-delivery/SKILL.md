---
name: assetstudio-game-delivery
description: Use when packaging, auditing, budgeting, exporting, or publishing a finished 3D asset into Unity, Unreal, Godot, or Blender.
---

# Game Delivery & Engine Import

## When to use
- A 3D model has passed visual review (`asset_preview` or `audit_diff`) and needs budget-checked LODs, colliders, engine texture packing, multi-format export, or engine publishing.
- You want to audit an existing GLB's structure, pivots, and projections via `model_3d(action="delivery_audit")`, or manage/publish archived GLBs via `assets`.

## Evidence
Keep the editable high-poly Blender project and high-resolution lossless GLB as independent immutable sources. Derive game meshes from the selected archive revision. Record platform and source hashes, UV and bake evidence, texture bindings, LOD silhouettes, moving pivots, actual collision sweeps and editor round trips. A small working preview cannot establish the resolution of either master. Preserve source versions on every re-export.

Workflow reviewers inspect supplied outputs only. Record generation, independent readback, native editor import and in-game validation separately. An archive or a single imported LOD cannot prove full-package acceptance. Report untested targets.

## Standalone steps
1. **Choose the delivery path that matches your workflow**:
   - **Single-concept job (`sa_*`)**: call `model_3d(action="asset_deliver", job_id="<sa_id>", params={"review": {"PartName": "verified; inferred"}})`.
   - **4-view `blender_session` task (`am_*`)**: delete helper meshes (`Carved_BaseMesh`), verify bottom-center origin, call `model_3d(action="blender_session", params={"session_id": "<task_id>", "op": "deliver", "category": "medium_prop", "platform": "pc", "target_length": 1.2, "ref_4view_path": "<4view.png>", "task_id": "<task_id>", "name": "<name>"})`, then `model_3d(action="task_complete")`.
   - **Component set or existing static GLB**: call `model_3d(action="build_game_asset", params={"component_set_id": "<cs_id>", "category": "medium_prop", "platform": "pc"})` (or pass `asset_id` / `source_glb_path`).
2. **Audit any GLB independently (optional)**:
   ```json
   model_3d(action="delivery_audit", asset_id="<glb_id>", params={"ref_4view_path": "/abs/path/sheet.png", "expected_parts": 5})
   ```
3. **Publish into a target engine project**:
   ```json
   assets(action="publish", asset_id="<glb_id>", target="godot", project_path="/abs/path/godot_proj", open_engine=false)
   ```
   Supported targets: `blender`, `godot`, `unity`, `unreal`.
   For a new version of a model that is already in a Godot, Unity or Unreal project, see "Updating a delivered model" in `engine-import.md`.

## Complete worked example
```json
// 1. Deliver single-concept job after ready=true and review passes
model_3d(action="asset_deliver", job_id="sa_4bac4c0820f94a04b248", params={
  "review": {
    "Body": "matches all 4 turnaround views and oblique; underside inferred",
    "TrackL": "grounded at Z=0, no overlap",
    "TrackR": "mirrored from TrackL",
    "ArmL": "joined cleanly at shoulder",
    "ArmR": "mirrored from ArmL",
    "Antenna": "mounted cleanly on top"
  }
})
// -> returns {asset: {id: "glb-9a12..."}, bundlePath: "...", ...}

// 2. Tag for the project library and publish to Godot
assets(action="tag", asset_id="glb-9a12...", name="Tracked_Scout_Robot", category="medium_prop", tags=["robot", "prop"])
assets(action="publish", asset_id="glb-9a12...", target="godot", project_path="/abs/path/my_game")
```

## Decisions that go wrong most often
- **Claiming engine verification from static scores**: `asset_deliver` / `build_game_asset` readiness checks are static bundle checks only; never claim an engine import succeeded unless the user or an actual engine run verified pivots, materials, and LODs inside that engine.
- **Non-commercial exports on the Free plan**: every engine preset, format (`glb`/`fbx`/`obj`/`usd`/`blend`), and `assets(action="publish")` target works on both Free and Commercial plans. Exports made without a Commercial licence carry `asset.extras.assetstudio.licence = "non-commercial"` (and `"licence": "non-commercial"` in manifests); engine import scripts print a one-line notice without refusing. Re-exporting with an active Commercial licence writes `"commercial"` plus `licenceUntil` (`"perpetual"` once 12 paid months are reached, or the plan expiry `YYYY-MM-DD`).
- **Omitting `ref_4view_path` in `blender_session(op="deliver")`**: disables `isoGuard` retopo quality protection (`retopo.isoGuard.ran=false`).
- **Missing inventory keys in `asset_deliver` `review`**: every key in the preview's `inventory` must have a matching entry in `params.review`.

## Stop conditions
- **Done**: delivery archives the asset (`assetId`), re-import checks pass (triangles ±1%, bounds ±0.5%, textures & LODs intact), and `assets(action="publish")` succeeds if requested.
- **Hand back to user**: paid content/preset entitlement or online error (`HTTP_402`/`NOT_ENTITLED`/`ONLINE_REQUIRED`), retopo fails to meet `quadRatio >= 0.99`, or the user needs to run final in-engine visual sign-off.
