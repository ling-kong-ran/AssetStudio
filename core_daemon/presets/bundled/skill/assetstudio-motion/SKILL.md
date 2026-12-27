---
name: assetstudio-motion
description: Use when making, importing, retargeting, editing or exporting skeletal animation, or giving a humanoid model a skeleton.
---

# Motion workshop

Every action that changes a clip saves a new version; the one it came from stays. Rigid hinges and wheels belong to `assetstudio-joints`, a character with several clips to `assetstudio-character-assembly`.

## Where a clip comes from

- `motion(action="list_presets")` lists the recorded motions that come with the app, with `category` `locomotion`, `combat` or `interact`. Take one with `motion(action="generate_preset", preset_id="<id>", target_model_id="<character>")` when it is what was asked for.
- Everything else is designed. Read `assetstudio-motion/design`, get the format and the clips a design may start from with `motion(action="contract")`, look at it with `motion(action="check", params={"design": {...}})` and save it with `motion(action="design", name="...", params={"design": {...}, "category": "combat"})`. `check` returns what was measured to be wrong and pictures (`sheetPath`): open them. Correct the design and check again until nothing is left that you did not mean.
- `motion(action="import_mocap", file_path="...")` reads BVH, FBX and GLB. `motion(action="extract_video", file_path="...")` takes the poses of one person from a video.
- `motion(action="text_to_motion", prompt="...", params={"provider": "cloud_api"})` asks a motion service that the person has connected themselves; `local_neural` is one on this computer. An error says when none is connected. Use it only when the person asks for that service: anything else from words is a design.

A design becomes a version of another motion only when you pass `asset_id`. Leave it out for a new motion.

## Onto a character

1. A model without a skeleton needs one first: see `assetstudio-motion/retarget-and-rig`.
2. `motion(action="retarget", asset_id="<clip>", target_model_id="<character>")` puts the clip on the character. When it fails for an unknown bone, repair the bone map as that chapter says.

## Changing a clip

`assetstudio-motion/edit-and-export` has every parameter. `stylize` changes speed, reach and posture, `trim_loop` keeps a part or makes a loop, `mirror` swaps the sides, `blend_layers` takes each half of the body from another clip, `sequence` puts clips one after the other, `edit_joint` sets a single pose. They work on the finished frames and leave the rest of them as it is. A clip that was designed can also be changed in its design, which is then solved anew as a whole: `motion(action="get_doc", asset_id="<id>")` returns it as `design` and `clips`; send it changed to `check` and `design`, with that `asset_id`. Poses a person has set by hand are laid on the new design again; `poseKeysLeftOut` names those whose frame it no longer has.

## When it does not work

- A refused preset (`AUTH_REQUIRED`, `NOT_ENTITLED`, `PRESET_WITHDRAWN`, `ONLINE_REQUIRED`, `OFFLINE_NOT_CACHED`, `LICENCE_EXPIRED`) stays refused. Stop and tell the user what is missing. Design the motion instead only if they ask for it.
- Only humanoid bodies are covered. For any other skeleton say what is missing.
