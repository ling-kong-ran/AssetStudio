# Retargeting & Rig Maps (`retarget-and-rig`)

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
