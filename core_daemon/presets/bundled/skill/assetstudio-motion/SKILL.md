---
name: assetstudio-motion
description: Use when generating, importing, retargeting, editing, diagnosing, or exporting skeletal animations for humanoid characters.
---

# Motion Studio (Generate, Retarget, Edit, Export)

## When to use
- You need a skeletal character animation clip from cloud presets, explicit IK/FK keyframes, BVH/FBX/GLB mocap, or video pose extraction.
- You need to retarget a motion clip onto a character GLB, solve 52-bone hand poses, fix a broken rig/bone map, edit curves/joints, or pack/export multi-clip animations.
- Do **not** use for rigid prop hinges/spins (use `assetstudio-joints`) or saving reusable rig+clips presets (use `assetstudio-character-assembly`).

## Steps
1. **Create or import a base clip** (pick one):
   - **Cloud CC0 preset**: `motion(action="list_presets", category="combat")` -> `motion(action="generate_preset", preset_id="<id>", target_model_id="<char_glb_id>")` (optionally chain explicit clip IDs with `motion(action="sequence", ...)`).
   - **Direct IK keyframes (preferred for custom motions)**: `motion(action="keyframe_build", name="hammer_slam", params={"fps": 30, "duration": 1.6, "keyframes": [{"time": 0.0, "ease": "smooth", "pose": {"crouch": 0.06, "hip_shift": [0, 0], "hips_rot": [0, -15, 0], "chest_rot": [5, -18, 0], "left_foot_pos": [0.14, 0.05, 0.12], "right_foot_pos": [-0.14, 0.05, -0.10], "left_hand": {"pos": [0.18, 1.15, 0.32]}, "right_hand": {"pos": [-0.02, 1.25, 0.36]}}}, {"time": 0.65, "ease": "snap_in", "pose": {"crouch": 0.24, "hip_shift": [0, 0.25], "chest_rot": [28, 22, 0], "left_foot_pos": [0.15, 0.05, 0.35], "right_foot_pos": [-0.15, 0.05, -0.10], "left_hand": {"pos": [0.06, 0.42, 0.56]}, "right_hand": {"pos": [-0.10, 0.52, 0.62]}}}]})` (also supports FK `poses` fallback; pass `asset_id` when iterating on an existing motion after reading `get_doc` → `sourcePlan`).
   - **Mocap or video**: `motion(action="import_mocap", file_path="/abs/path/walk.bvh")` or `motion(action="extract_video", file_path="/abs/path/clip.mp4", params={"footLock": true})`.
2. **Inspect & fix target rig if retargeting**:
   - No skeleton yet? A static standing humanoid can be rigged with `propose_rig` -> `bind_rig` (see `assetstudio-motion/retarget-and-rig`).
   - Check bone mapping via `motion(action="get_rig_map", target_model_id="<char_glb_id>")` and save fixes via `update_rig_map`.
   - Run `motion(action="diagnose_rig", asset_id="<glb_id>")` and `repair_rig` if needed.
   - Retarget with `motion(action="retarget", asset_id="<motion_id>", target_model_id="<char_glb_id>", params={"groundFeet": true, "antiClip": true})` (optionally pass explicit `leftHandPose` / `rightHandPose` values such as `"fist"`, `"open_wave"`, `"relaxed"`, etc.).
3. **Edit & refine**:
   - Inspect clip stats via `motion(action="analyze", asset_id="<id>")`.
   - Trim/loop (`trim_loop`), change pacing/posture/root motion (`stylize`), flip side (`mirror`), mask-blend upper/lower body (`blend_layers`), chain clips (`sequence`), or edit keyframes (`get_doc` -> `commit_doc` or `edit_joint`).
   - Optionally solve finger poses (`apply_hand_pose`).
4. **Audit & export**:
   - Visual/linter check: `motion(action="audit_quality", asset_id="<id>", params={"numFrames": 12, "runLinter": true})`.
   - Multi-clip GLB or engine package: `motion(action="pack_clips", target_model_id="<char_id>", items=[...])` or `motion(action="export_pack", asset_id="<id>", params={"format": "glb", "skeletonStandard": "mixamo", "fps": 30, "rootMotionMode": "in_place"})`.

## Complete worked example
```json
// 1. Check character rig mapping
motion(action="get_rig_map", target_model_id="glb-hero01")

// 2. Author a custom motion via explicit IK keyframes and retarget onto the hero
motion(action="keyframe_build", target_model_id="glb-hero01", name="Hero_CombatIdle", params={"fps": 30, "duration": 2.0, "keyframes": [...]})
// -> returns {asset: {id: "glb-anim01"}}

// 3. Make a seamless loop and apply closed fist hand poses
motion(action="trim_loop", asset_id="glb-anim01", params={"startFrame": 0, "endFrame": 60, "loopBlendFrames": 8})
// -> returns {asset: {id: "glb-anim02"}}
motion(action="apply_hand_pose", asset_id="glb-anim02", params={"leftHandPose": "fist", "rightHandPose": "fist"})
// -> returns {asset: {id: "glb-anim03"}}

// 4. Audit and export
motion(action="audit_quality", asset_id="glb-anim03")
motion(action="export_pack", asset_id="glb-anim03", target_model_id="glb-hero01", params={"format": "glb", "fps": 30, "rootMotionMode": "in_place"})
```

## Decisions that go wrong most often
- **Retrying unavailable cloud presets**: `list_presets` shows cloud access; `AUTH_REQUIRED`, `NOT_ENTITLED`, `ONLINE_REQUIRED`, `OFFLINE_NOT_CACHED`, or `LICENCE_EXPIRED` mean stop and tell the user what is missing. Build the motion another way only if they ask for it. Paid presets require an active Commercial subscription online.
- **Passing unmapped custom skeletons straight to `retarget`**: always run `get_rig_map` first; if key bones are unmapped, call `update_rig_map` with an explicit `skeletonStandard` or explicit `boneMap`/`rigProfile` (confirming any `spatialProposal` entries manually).
- **Wrong joint names in `keyframe_build`**: if a joint name fails validation, read the `allowed joints` list returned in the `HTTP_422` error and fix the names.
- **Forgetting `rootMotionMode`**: specify `"in_place"` for gameplay locomotion controllers unless the engine explicitly consumes root motion.

## Stop conditions
- **Done**: `audit_quality` passes without critical rig errors and the final clip/pack GLB is archived (or handed to `character_assembly` / `scene`).
- **Hand back to user**: cloud preset entitlement/offline error, unrecoverable non-humanoid skeleton, or user review of rendered audit frames is needed.
