# Skeletons and retargeting

## Give a standing humanoid a skeleton

For a model without a skeleton that stands upright, best with the arms out in a T or A pose. Fingers, faces, clothes and four-legged bodies are not covered. It runs on this computer.

1. `motion(action="propose_rig", asset_id="<model>", params={"front": "+Z"})`: `front` is the axis the face points to (`+Z`, `-Z`, `+X`, `-X`); look at the model to find it. Nothing is saved. The answer has a position for each joint in the model's own coordinates and says where it comes from: `measured`, `mirrored` from the other side, or `estimated` from proportions.
2. Compare every joint that is not `measured` with a picture of the model and correct its position.
3. `motion(action="bind_rig", asset_id="<model>", params={"front": "+Z", "skeletonStandard": "unity", "joints": {...}})` saves a new version with skeleton and skin, facing +Z. `skeletonStandard` decides the names of the bones; take the one the project uses. Pass its `warnings` on to the user.
4. Put a walk on it. Where a joint bends in the wrong place, move it and bind the original model again.

## Bone maps

`motion(action="get_rig_map", target_model_id="<character>")` returns the file's `hierarchy`, the saved choices in `savedMap`, and the result after applying VRM data or the selected skeleton standard in `effectiveMap`. Each `mappingIssues` entry identifies a slot that needs a new choice. `spatialProposal` reports a possible correspondence from positions and has no effect until explicitly saved.

`motion(action="update_rig_map", target_model_id="<character>", params={"boneMap": ...})` replaces the saved slot assignments. For each slot use the selected hierarchy row's `reference`. This is the exact joint name when unique. For a repeated or absent name it is an object with `assetId` and the zero-based glTF `node` index. Each index belongs to that exact file. Read a new asset's hierarchy before selecting any of its nodes. The same values work in `rigProfile.slotMap`. `effectiveNodes` reports the resulting indices for this file.

`motion(action="diagnose_rig", asset_id="<character>")` lists faults of the skeleton; `motion(action="repair_rig", asset_id="<character>")` corrects the ones that can be corrected without a decision.

## Retarget

```json
motion(action="retarget", asset_id="<clip>", target_model_id="<character>", params={"groundFeet": true, "alignRestPose": true, "antiClip": true})
```

- `alignRestPose` accounts for characters that stand differently at rest (T against A pose). Without it their arms are off by that difference.
- `groundFeet` puts the feet back on the floor for a character of other proportions. Turn it off for a motion in the air.
- `antiClip` keeps the arms out of a wider body. Turn it off when the hands have to touch it.
- Retargeting uses the first clip. To select a different clip, extract it with `sequence` first.
- `loopBlendFrames` defaults to 0, retaining the original ending and playback mark. A positive count blends the last frames at 30 fps into the first pose, preserves horizontal travel and marks the result for looping. The first frame supplies that pose and cannot count toward the transition.
- `leftHandPose` and `rightHandPose` set the fingers; `assetstudio-motion/edit-and-export` lists the names. Without them the fingers of the clip stay.
