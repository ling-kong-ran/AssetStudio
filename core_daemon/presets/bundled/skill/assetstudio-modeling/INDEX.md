# AssetStudio Modeling Skill Index

Use `model_3d(action="create_asset", params={"reference": "/abs/path/concept.png", "quality": "balanced"})` for one concept image, then follow `nextHint` and the inline stage chapters.

## Core single-concept steps
1. `model_3d(action="asset_views", job_id="<id>", params={"generate": True})` (or pass `sheet_path` / `images`). Open `turnaround.rulersPath` and check `turnaround.consistency.trusted`, `repairs`, and `conflicts`.
2. Split into functional `Part`s where independent motion, interchangeability or construction requires it. Model in metres (`Z=0` ground, `finish()` with `scale=1`). Prefer `Part.form`, `Part.trace(round=..., edge=...)`, and `Part.tubes` over guessed boxes/pipes.
3. Run `model_3d(action="asset_preview", job_id="<id>", params={"script_path": "...", "inventory": {...}})`. Open `check.turnaround.sheetPath` (`check.jpg`), fix the largest red/cyan `hints`, resolve `check.warnings`, and fix `check.review.defects` while previews remain.
4. Run `model_3d(action="asset_deliver", job_id="<id>", params={"review": {...}})` once every trusted view matches >= 90 and the independent review passes. Without a review there is no delivery: the call runs a missing one again. Never report inferred drawings as independent ground truth.

Model silhouette, thickness, openings, and moving parts as real geometry; leave flat graphics, panel lines, and wear to texture projection.

## Chapters (via `studio_info(action="skill", params={"name": "..."})` or `assetstudio://skills/<name>`)
- `views-and-rulers`: turnaround grid, `trusted` views, `side_mirrored` check, redraws, and what to do when nobody can draw.
- `geometry-and-forms`: selecting `form`, `trace`, `tubes`, `turn`, and primitives without flat-slab or overlap errors.
- `review-and-iterate`: inspecting `check.jpg`, oblique defects, warnings, and iteration discipline.
- `read-and-split`: 4-view task intake (`task_get`, `reference_check`, `reference_parts`, `reference_outline`).
- `blockout-to-form`: `blender_session` carving, outlines, revolves, lofts, and envelope checks.
- `hard-surface-detail`: proportional bevels, support loops, boolean cleanup, weighted normals, `audit_interfaces`.
- `materials`: `Principled BSDF` texture inputs, `studio_forms.mat(name, color, metal, rough, ...)`, and per-part material checks.
- `score-and-iterate`: `fit_iso_camera` once, `audit_diff` + `task_update`, 90-point bar, 10-round cap, `constructionViews`.
- `game-delivery`: triangle budgets, quad retopo, LODs, colliders, `blender_session(op="deliver")`, `task_complete`.
- `reference-kernel` / `reference-materials` / `reference-errors`: API signatures, material parameters, and error recovery tables.
