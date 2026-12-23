# Editing, Auditing & Exporting Clips (`edit-and-export`)

## 1. Measure before editing
```json
motion(action="analyze", asset_id="<anim_id>", params={"clipIndex": 0})
```
Read frame count, duration, FPS, and joint summary before trimming or blending.

## 2. Non-destructive clip transforms
- **Seamless loop**: `motion(action="trim_loop", asset_id="<id>", params={"startFrame": 0, "endFrame": 48, "loopBlendFrames": 8})`.
- **Style & root motion**: `motion(action="stylize", asset_id="<id>", params={"speed": 1.15, "amplitude": 1.1, "armSpace": 0.05, "posture": 0.0, "rootMotionMode": "in_place"})`.
- **Mirror left/right**: `motion(action="mirror", asset_id="<id>")`.
- **Upper/lower body layering**: `motion(action="blend_layers", asset_id="<base_id>", overlay_asset_id="<upper_id>", params={"mask": "upper_body", "weight": 1.0})`.
- **Combo / sequence chaining**: `motion(action="sequence", name="Attack_Combo", items=[{"assetId": "<id1>", "speed": 1.0, "blendFrames": 6}, {"assetId": "<id2>", "speed": 1.1, "blendFrames": 8}])`.

## 3. Direct curve & joint editing
- **Single joint tweak**: `motion(action="edit_joint", asset_id="<id>", params={...})`.
- **Full document edit**: fetch via `motion(action="get_doc", asset_id="<id>", params={"clipIndex": 0})`, modify the returned `doc`, then bake a new revision via `motion(action="commit_doc", asset_id="<id>", params={"doc": {...}})`. The server compiles before saving so invalid docs never corrupt history.

## 4. Audit & pack for game engines
1. Render visual contact sheet + run linter:
   ```json
   motion(action="audit_quality", asset_id="<id>", params={"numFrames": 12, "makeMp4": true, "includeHandCloseup": true, "runLinter": true})
   ```
2. Pack multiple clips onto one rig GLB. For a character that is played in Godot or Unity, use `assetstudio-character-assembly`, where each clip gets a role:
   ```json
   motion(action="pack_clips", target_model_id="<rig_id>", name="Hero_AllClips", items=[{"assetId": "<idle_id>", "name": "Idle"}, {"assetId": "<run_id>", "name": "Run"}])
   ```
3. Export an engine-ready package:
   ```json
   motion(action="export_pack", asset_id="<id>", target_model_id="<rig_id>", params={"format": "glb", "skeletonStandard": "mixamo", "fps": 30, "rootMotionMode": "in_place", "onlyAnimation": false})
   ```
