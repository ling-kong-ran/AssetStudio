# Sweep Diagnostics & Collision Fixes (`sweep-and-fix`)

## Reading `check.joints`
`check.joints` sweeps every moving joint through its declared range (5-degree steps for hinges/spins, 24 steps for slides):
- **`hits`**: lists every part struck during the sweep and the angle/distance where collision begins.
- **`range`**: the clear sub-range that moved without striking another solid.
- **`posesPath`**: contact sheet showing each joint at the extremes of its range — always open and inspect it.
- **`grazes` vs `hits`**: tiny contact growth below 50% of the smaller solid's baseline overlap is treated as a graze, not a hard collision; true collisions block `asset_deliver`.

## Fixing collisions cleanly
1. **Check the axis and sign first**: if `hits` starts immediately at `±5°` or `±1 cm`, the hinge/slide sign is usually reversed (swinging *into* the body instead of away). Flip the sign of `range` and re-check with a zero-cost `model_3d(action="asset_preview", job_id="<id>", params={"joints": {...}})` call.
2. **Check `origin` / `pivot`**: if a lid clips the rear wall as it opens, move the pivot/origin cleanly to the outer rear knuckle rather than the center of the lid.
3. **Chain dependent hardware**: if a handle, latch, or knob hits its own lid/door, bind it with `{"type": "fixed", "parent": "Lid"}` so it moves with the parent instead of staying stationary.
4. **Adjust `range` or add geometry clearance**: if the motion direction and pivot are right, either tighten `range` to the clear span reported in `check.joints` (if physically accurate) or trim 2–4 mm of interference clearance in the Blender script and re-preview.
5. **Unverified status (`time_budget` or `invalid_mesh`)**: reduce degenerate triangles or excessive polygon count on the moving parts so the boolean sweep finishes within its 10 s budget.
