---
name: assetstudio-joints
description: Use when declaring, testing, or fixing rigid mechanical joints (hinge, spin, slide, fixed) on a multi-part 3D model.
---

# Joints & Rigid Articulation

## When to use
- For repeated mechanisms, specify the first placement's world pivot and its local parent. Pair each child with its matching parent instance. Check mirrored axes, motion direction and the rest pose before accepting the sweep.
- A 3D prop has moving rigid parts that must swing, rotate, or slide cleanly without colliding.
- During a single-concept job (`model_3d(action="asset_preview", params={"joints": {...}})`), or on any archived multi-part GLB (`model_3d(action="joints", asset_id="...", params={"joints": {...}})`).
- Do **not** use for organic skinned characters — use `assetstudio-motion` for humanoid skeletons.

## Coordinate frames (critical!)
- **Inside `asset_preview`**: joints use your **script's modeling frame** (`X` right, `Y` rear, `Z` up, metres).
- **On archived GLBs via `model_3d(action="joints")`**: joints use **glTF world frame** (`X` right, `+Y` up, `+Z` front, metres).
- Angles are **degrees**, right-hand rule around `axis`. Slides are **metres** along `axis`. The modeled pose is always `0`.

## Joint types & schema (max 40 parts)
| `type` | Required / optional fields | Meaning |
|---|---|---|
| `hinge` | `axis` (`"X"\|"Y"\|"Z"` or `[x,y,z]`), `range` (`[minDeg, maxDeg]` containing `0`), optional `origin`, `parent` | Limited rotation around pivot or `origin` |
| `spin` | `axis`, optional `origin`, `parent` | Continuous 360-degree rotation (wheels, fans, dials) |
| `slide` | `axis`, `range` (`[minM, maxM]` containing `0`), optional `origin`, `parent` | Linear translation (drawers, pistons, bolts) |
| `fixed` | `parent` ONLY (no `axis`/`range`/`origin`) | Rigidly follows its `parent` part's motion |

Pass `params={"joints": {}}` to `model_3d(action="joints")` to clear all declared joints.

## Steps
1. **Give each moving piece its own `Part`** with `pivot=(x, y, z)` placed directly on its hinge line or spin center (or override with `origin=[x, y, z]`).
2. **Declare joints on `asset_preview`** (or call `model_3d(action="asset_preview", job_id="<id>", params={"joints": {...}})` alone to re-check joints on the current model without rebuilding or consuming a preview!):
   ```json
   model_3d(action="asset_preview", job_id="<sa_id>", params={
     "joints": {
       "Lid": {"type": "hinge", "axis": "X", "range": [-100, 0]},
       "Latch": {"type": "fixed", "parent": "Lid"},
       "WheelL": {"type": "spin", "axis": "X"},
       "Drawer": {"type": "slide", "axis": "Y", "range": [-0.25, 0]}
     }
   })
   ```
3. **Inspect `check.joints` and `posesPath`**: verify `hits` is empty for every joint and open `posesPath` to confirm end-of-range poses look right.
4. **On an existing GLB**: call `model_3d(action="joints", asset_id="<glb_id>", params={"joints": {...}})` in glTF +Y-up coordinates.

## Complete worked example
```json
// Archived chest GLB with nodes Body, Lid, Latch (glTF +Y up; front is +Z, rear hinge at y=0.42, z=-0.22)
model_3d(action="joints", asset_id="glb-chest01", params={
  "joints": {
    "Lid": {"type": "hinge", "axis": "X", "origin": [0, 0.42, -0.22], "range": [-105, 0]},
    "Latch": {"type": "fixed", "parent": "Lid"}
  }
})
// -> status: "clear", warnings: [], posesPath: ".../poses.png"
```

## Decisions that go wrong most often
- **Wrong sign on hinge/slide range**: a rear-hinged lid opening upward rotates negative around `+X` in Z-up (`[-100, 0]`); a front-pulling drawer moves toward `-Y` in Z-up (`[-0.3, 0]`) or `+Z` in glTF (`[0, 0.3]`). Always inspect `posesPath`.
- **Mixing modeling Z-up with glTF +Y-up**: use script Z-up in `asset_preview`, and glTF +Y-up in `model_3d(action="joints")`.
- **Re-building geometry just to tweak a joint**: calling `asset_preview` with `params={"joints": {...}}` alone skips Blender rebuild and spends zero previews.
- **Forgetting a moving joint on an articulated job**: `asset_deliver` rejects articulated jobs with zero moving joints or any colliding joint.

## Stop conditions
- **Done**: every declared joint sweeps cleanly with zero `hits` (status clear), `posesPath` visually verified, and articulated jobs have >= 1 moving joint.
- **Hand back to user**: the sweep reports `time_budget` (unverified on a very heavy mesh) or physical clearance conflicts with the user's requested motion range.
