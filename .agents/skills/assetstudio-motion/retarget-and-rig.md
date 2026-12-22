# Retargeting & Rig Maps (`retarget-and-rig`)

## 0. Give a static humanoid a skeleton
Only for a model without a skeleton. It must be one standing humanoid, ideally in a T or A pose. Fingers, faces, clothes and four-legged bodies are not covered. It runs locally, needs no Blender and costs nothing.
1. Look at the model and pass the axis its face points to. Nothing is saved:
   ```json
   motion(action="propose_rig", asset_id="<static_glb_id>", params={"front": "+Z"})
   ```
   Returns `joints` (positions in the model's own coordinates), `sources` per joint (`measured`, `mirrored` from the other side, `estimated` from proportions) and `warnings`.
2. Check the joints that are not `measured` against renders of the model and correct their positions. Then bind; `skeletonStandard` decides the bone names, so choose the one the project uses:
   ```json
   motion(action="bind_rig", asset_id="<static_glb_id>", name="Hero_Rigged", params={"front": "+Z", "skeletonStandard": "unity", "joints": {"hips": [0, 0.98, 0.01], "...": []}})
   ```
   The result is a new version facing +Z with its bone map saved; the original does not change. Relay its `warnings`.
3. Retarget a walk onto it and look at it (section 2, then `audit_quality`). Move a joint that bends in the wrong place and bind the original again.

## 1. Inspect and repair the target skeleton first
1. Check bone mapping:
   ```json
   motion(action="get_rig_map", target_model_id="<char_glb_id>")
   ```
   If major bones (Hips, Spine, Left/Right Arm, ForeArm, Hand, UpLeg, Leg, Foot) are missing, save an explicit `skeletonStandard` or explicit `boneMap` overrides:
   ```json
   motion(action="update_rig_map", target_model_id="<char_glb_id>", params={"boneMap": {"hips": "pelvis", "right_hand": "hand_r"}})
   ```
2. Run the rig linter and auto-repair if issues appear:
   ```json
   motion(action="diagnose_rig", asset_id="<char_glb_id>", params={"fps": 30})
   motion(action="repair_rig", asset_id="<char_glb_id>", name="Hero_Repaired")
   ```

## 2. Retarget cleanly onto the character
```json
motion(action="retarget", asset_id="<motion_glb_id>", target_model_id="<char_glb_id>", params={
  "alignRestPose": true,
  "groundFeet": true,
  "loopBlendFrames": 6,
  "antiClip": true
})
```
- Omit `leftHandPose` / `rightHandPose` to keep source finger animation, pass an explicit preset (`"source"`, `"relaxed"`, `"fist"`, `"open_wave"`, `"sword_grip"`, `"staff_grip"`, `"shield_grip"`, `"gun_grip"`, `"cast_open"`, `"point"`), or run `motion(action="apply_hand_pose", asset_id="<retargeted_id>", params={"leftHandPose": "staff_grip", "rightHandPose": "fist"})` afterward for 52-bone hand solving.
- To bundle multiple clips onto one reusable character preset, continue with `assetstudio-character-assembly`.
