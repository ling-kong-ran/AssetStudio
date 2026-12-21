# Retargeting, Rig Maps & Weapons (`retarget-and-rig`)

## 1. Inspect and repair the target skeleton first
1. Check bone mapping:
   ```json
   motion(action="get_rig_map", target_model_id="<char_glb_id>")
   ```
   If major bones (Hips, Spine, Left/Right Arm, ForeArm, Hand, UpLeg, Leg, Foot) are missing, save overrides:
   ```json
   motion(action="update_rig_map", target_model_id="<char_glb_id>", params={"autoFill": true, "boneMap": {"Hips": "pelvis", "RightHand": "hand_r"}})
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
  "leftHandPose": "auto",
  "rightHandPose": "auto",
  "antiClip": true
})
```
- Use `leftHandPose` / `rightHandPose` (`"auto"`, `"fist"`, `"open"`, `"grip"`, `"point"`, `"relaxed"`) or run `motion(action="apply_hand_pose", asset_id="<retargeted_id>", params={"leftHandPose": "grip", "rightHandPose": "fist"})` afterward for 52-bone hand solving.

## 3. Socket a weapon onto a bone
```json
motion(action="attach_weapon", asset_id="<char_or_anim_id>", target_model_id="<weapon_glb_id>", params={
  "boneName": "RightHand",
  "offsetX": 0.0, "offsetY": 0.04, "offsetZ": 0.0,
  "rotX": -75.0, "rotY": 8.0, "rotZ": 10.0,
  "scale": 1.0
})
```
- If you do not have a custom weapon GLB yet, omit `target_model_id` and pass `params={"weaponPreset": "rune_staff"}`.
- To bundle multiple clips + weapons into one reusable character preset, continue with `assetstudio-character-assembly`.
