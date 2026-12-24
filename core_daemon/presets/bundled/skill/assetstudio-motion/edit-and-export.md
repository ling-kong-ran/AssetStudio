# Changing, joining and exporting clips

`motion(action="analyze", asset_id="<id>", params={"clipIndex": 0})` gives frames, seconds, frame rate and joints. Look there before cutting. Frames count at 30 per second.

## Change one clip

| Action | `params` | What it does |
|---|---|---|
| `trim_loop` | `startFrame`, `endFrame`, `loopBlendFrames` | Keeps that part. With `loopBlendFrames` above 0 the last frames run into the first pose; 0 only cuts. |
| `stylize` | `speed`, `amplitude`, `armSpace`, `posture`, `rootMotionMode` | `speed` plays faster above 1. `amplitude` enlarges the turns of all joints above 1. `armSpace` moves the arms off the body, `posture` leans the back. `rootMotionMode` is `in_place` or `root_motion`. |
| `mirror` | none | Swaps left and right. |
| `apply_hand_pose` | `leftHandPose`, `rightHandPose` | Sets the fingers for the whole clip: `relaxed`, `fist`, `weapon_grip`, `open_wave`, `cast_claw`, `point`, `bow_draw`, `gun_trigger`, or `source` to leave them. A hand that is not named keeps its fingers. |
| `edit_joint` | `joint`, `frame`, `rotation`, `speed`, `clipIndex` | Writes one key: `rotation` is `[x, y, z]` in degrees in the space of the parent bone, `joint` the name of the bone in the file. |

`motion(action="get_doc", asset_id="<id>")` returns the whole clip as curves, and the design of a designed motion; `motion(action="commit_doc", asset_id="<id>", params={"doc": {...}})` saves the changed document as a new version. A document that does not fit is refused and nothing is saved.

## Join clips

- `motion(action="blend_layers", asset_id="<base>", overlay_asset_id="<other>", params={"mask": "upper_body", "weight": 1.0})` plays the other clip on a part of the body: `full`, `upper_body`, `left_arm` or `right_arm`.
- `motion(action="sequence", name="...", items=[{"assetId": "<a>"}, {"assetId": "<b>", "speed": 1.1, "blendFrames": 8}])` plays them one after the other. Both must be on the same skeleton.
- `motion(action="pack_clips", target_model_id="<character>", items=[{"assetId": "<a>", "name": "Idle"}])` puts several clips into one file. For a character that is played in an engine use `assetstudio-character-assembly`.

## Export

```json
motion(action="export_pack", asset_id="<id>", target_model_id="<character>", params={"format": "glb", "skeletonStandard": "source", "fps": 30, "rootMotionMode": "in_place", "onlyAnimation": false})
```
`skeletonStandard` renames the bones: `source` keeps them, the others are `ue5`, `unity` and `mixamo`. `in_place` suits a character that game code moves; `root_motion` keeps the way it travels in the clip. The answer lists the files and what an engine needs to know.
