# Changing, joining and exporting clips

`motion(action="analyze", asset_id="<id>", params={"clipIndex": 0})` gives frames, seconds, frame rate and joints. Look there before cutting. Frames count at 30 per second.

## Change one clip

| Action | `params` | What it does |
|---|---|---|
| `trim_loop` | `clipIndex`, `startFrame`, `endFrame`, `loopBlendFrames`, `preserveRootMotion` | Keeps both endpoints, from frame 0 to the end when omitted. The endpoints must be distinct. Select `clipIndex` from 0 in a file with several clips. `loopBlendFrames` defaults to 0 for a cut without looping. A positive count blends the last frames into the first pose and marks this clip as looping. `preserveRootMotion` defaults to true and keeps horizontal travel. False also blends the final position back. |
| `stylize` | `speed`, `amplitude`, `armSpace`, `posture`, `rootMotionMode` | `speed` plays faster above 1. `amplitude` enlarges the turns of all joints above 1. `armSpace` moves the arms off the body, `posture` leans the back. `rootMotionMode` is `in_place` or `root_motion`. |
| `mirror` | none | Swaps left and right. |
| `apply_hand_pose` | `leftHandPose`, `rightHandPose` | Sets the fingers for the whole clip: `relaxed`, `fist`, `weapon_grip`, `open_wave`, `cast_claw`, `point`, `bow_draw`, `gun_trigger`, or `source` to leave them. A hand that is not named keeps its fingers. |
| `edit_joint` | `joint`, `frame`, `rotation`, `speed`, `clipIndex` | Writes one key: `rotation` is `[x, y, z]` in degrees in the space of the parent bone, `joint` the name of the bone in the file. For more than one pose use the document below. |

## Pose keys

`motion(action="get_doc", asset_id="<id>")` returns `doc`, and `design` and `clips` of a designed motion. Send the changed `doc` to `motion(action="commit_doc", asset_id="<id>", params={"doc": {...}})`: a new version is saved. A document that does not fit is refused and nothing is saved.

`doc.overrides` has the pose keys. They lie on top of the clip `baseAssetId`, which stays as it is, so a key can be changed or left out again later. `keysInClip: true` says that keys are already part of that clip, because the motion was made out of one with keys or saved by an older version; those can no longer be changed one by one.

| Field of a key | Meaning |
|---|---|
| `bone`, `frame` | A name from `get_rig_map` (`left_upper_arm`) or the name of a bone in the file, and the frame at 30 per second (`doc.fps`). |
| `rotation` | The joint at that frame in the space of its parent, as a quaternion `[x, y, z, w]`. |
| `translation` | Its place in metres in the space of its parent. On another body only the hips have one: as far from the motion there as from the one here, in the size of that body. |
| `ease` | How it runs into the next key of the same joint: `linear`, `smooth`, or `step`, which holds it. |
| `reach` | `[before, after]` in frames: how soon the motion is back to itself where this joint has no other key on that side. `null` runs up to the end of the clip. In a loop the first and the last frame are the same moment: a key on one of them stands on both. |
| `body` | Which body the values were read on: `{"modelId": "<character>"}` or `{"mannequin": "female"}`. Leave it out for the skeleton of the clip itself. |

Between two keys of a joint the motion of the clip goes on underneath; only the difference runs from one key to the other. `autoPhysics` with `physicsBlend` keeps standing feet still and lets jumps fall as gravity has it, along `contacts`.

## Join clips

- `motion(action="blend_layers", asset_id="<base>", overlay_asset_id="<other>", params={"mask": "upper_body", "weight": 1.0})` plays the other clip on a part of the body: `full`, `upper_body`, `left_arm` or `right_arm`.
- `motion(action="sequence", name="...", items=[{"assetId": "<a>"}, {"assetId": "<b>", "speed": 1.1, "blendFrames": 8}])` plays the selected clips in order. A single item extracts or retimes that clip. `clipIndex` counts from 0 and is required for a file with several clips. Each `speed` is a positive multiplier, 1 when omitted. `blendFrames` is the number of samples shared with the preceding sequence at 30 fps after changing speed, 8 when omitted. 0 keeps both poses at the cut. A transition cannot use more samples than either side has.
- `loopBlendFrames` counts frames after the first, which supplies the pose to blend into. A sequence defaults to 0 and plays once. A positive count marks it for looping.
- The shared samples blend poses and horizontal velocities. `params.loopBlendFrames` blends the end back to the starting pose while keeping the horizontal path. Clips on the same skeleton keep the union of their channels, including fingers and morph weights. A channel the clip does not animate has its rest value. Different skeletons are converted to the 17-joint rig. This leaves out other channels and returns `mode: "proxy"`, `fingersDropped: true` and a warning.
- `motion(action="pack_clips", target_model_id="<character>", items=[{"assetId": "<a>", "name": "Idle"}])` puts several clips into one file. For a character that is played in an engine use `assetstudio-character-assembly`.

## Export

```json
motion(action="export_pack", asset_id="<id>", target_model_id="<character>", params={"format": "glb", "skeletonStandard": "source", "fps": 30, "rootMotionMode": "in_place", "onlyAnimation": false})
```
`skeletonStandard` renames the bones: `source` keeps them, the others are `ue5`, `unity` and `mixamo`. `in_place` suits a character that game code moves; `root_motion` keeps the way it travels in the clip. The answer lists the files and what an engine needs to know.
