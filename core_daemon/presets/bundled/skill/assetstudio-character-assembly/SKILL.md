---
name: assetstudio-character-assembly
description: Use when a rigged character and its motion clips have to become one game character, with states that an engine can play.
---

# A character with its motions

An assembly is a character with a list of clips. Baking it writes one file with all of them. The clips must be on the skeleton of the character: put them there first with `motion(action="retarget")`.

```json
character_assembly(action="save", name="Scout", rig_asset_id="<character>", clips=[
  {"assetId": "<clip>", "role": "idle"},
  {"assetId": "<clip>", "role": "run", "speed": 4.2},
  {"assetId": "<clip>", "role": "action", "name": "wave"}])
character_assembly(action="bake", assembly_id="<id>")
```

- `role` says what the game plays the clip for: `idle`, `walk`, `run`, `jump`, `attack`, `hit`, `death`, each at most once, or `action` for any other. As soon as one clip has a role, one has to be `idle`. Decide it from what the clip shows or what the user said, not from its name, and ask when it is unclear.
- `name` belongs to `action` clips only: game code triggers them by it. The others are called after their role, so that replacing one keeps the engine project working.
- `speed` in metres per second belongs to `walk` and `run`. It is measured from the feet; give it only when the user names one or baking reports `CLIP_SPEED_UNKNOWN`.
- A clip with a `name` and no `role` is packed and takes no part in the states.

Pass `assembly_id` to `save` to change an assembly. `bake` replaces the baked file before it; `replace_previous_bake=false` keeps that one too. Tell the user every entry of `warnings`.

`assets(action="publish")` of the baked character into Godot or Unity also creates a state machine, a character with collision, a control script and a scene to try it in. Publishing the next bake with `replaces` adds new clips and leaves transitions the user edited alone. Unreal gets the clips without a state machine.
