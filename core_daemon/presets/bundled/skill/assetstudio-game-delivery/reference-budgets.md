# Reference: Game Budgets (`core_daemon/data/game_budgets.json`)

Default platform: `pc`. Default category: `medium_prop`.

## Per-category LOD0 triangle caps, texture caps & LOD levels
| Category | PC max tris | Mobile max tris | PC `texMax` | Mobile `texMax` | LOD ratios |
|---|---:|---:|---:|---:|---|
| `small_prop` | `2,000` | `800` | `1024` | `512` | `[1.0, 0.5]` |
| `medium_prop` | `8,000` | `3,000` | `2048` | `1024` | `[1.0, 0.5, 0.25, 0.1]` |
| `large_prop` | `25,000` | `8,000` | `2048` | `1024` | `[1.0, 0.5, 0.25, 0.1]` |
| `weapon` | `10,000` | `4,000` | `2048` | `1024` | `[1.0, 0.5, 0.25, 0.1]` |
| `vehicle` | `60,000` | `15,000` | `4096` | `2048` | `[1.0, 0.5, 0.25, 0.1]` |
| `character` | `50,000` | `12,000` | `4096` | `2048` | `[1.0, 0.5, 0.25, 0.1]` |
| `architecture` | `5,000` | `2,000` | `2048` | `1024` | `[1.0, 0.5, 0.25, 0.1]` |

## Global delivery constraints
- **Quad ratio**: `quadRatioMin = 0.99` on LOD0 (`blender_session(op="deliver")`).
- **Auto-retopo guard**: up to `3` retries (`retopoBudgetBumpFactor = 1.25` per retry) if `iso` score drops more than `1.0` point.
- **Texel density**: `1024 px/m` on `pc`, `512 px/m` on `mobile` (rounded to nearest power of two, capped at `texMax`).
- **Colliders**: convex hull collider `colliderMaxFaces = 64`.
- **Single-concept quality modes (`single_asset.MODES`)**:
  - `quick`: soft target `300s`, `1` turnaround draw, `4` previews, `24,000` max triangles.
  - `balanced`: soft target `600s`, `2` turnaround draws, `8` previews, `80,000` max triangles.
  - `premium`: soft target `1200s`, `3` turnaround draws, `14` previews, `140,000` max triangles.
