---
name: assetstudio-modeling
description: Use when building a 3D game model from a single concept image or a 4-view reference sheet in AssetStudio.
---

# AssetStudio Single-Concept & 4-View Modeling

## Inside the application workflow
Follow the assigned section of `workflow-nodes.md` and the supplied component contract. Never start a second asset, call another provider or publish. For `module_shape`, supply declarative operations or local field patches. For a Blender script task at `shape`, pass the complete script inline. The application coordinates the high-poly assembly and independent review. The editable project and lossless exchange master precede game retopology, UV, projection baking and delivery.

## Standalone tools
- You have an approved single concept image and need a textured, budget-checked 3D model via `model_3d(action="create_asset")`.
- You are working a registered 4-view modeling task via `model_3d(action="task_get")` and `model_3d(action="blender_session")`.
- Do not start here if the user has no concept picture yet — use `assetstudio-concept-drafts` first.
- For multi-assembly props needing isolated 2x2 sheets per assembly, use `assetstudio-part-sheets` (complex splits automatically run each unique component in its own isolated agent context from a per-component contract; pass `parallel_mode: "parallel"|"off"|"auto"` on `task_start` to override for one job).

## Standalone single-concept job
1. **Start the job**: `model_3d(action="create_asset", params={"reference": "/abs/path/concept.png", "quality": "balanced"})`.
2. **Generate or supply 4 orthographic drawings**: `model_3d(action="asset_views", job_id="<id>", params={"generate": True, "size": 0.6})` (pass real longest dimension in metres; or supply `sheet_path` / `images`). Nothing is modelled without these drawings. If neither AssetStudio nor you can draw them, stop: tell the user to set up an image channel in AI Channels or to supply four drawings. The job stays at this step; call `asset_views` again with the same `job_id` once either exists.
3. **Measure off `turnaround.rulersPath`**: open the ruler image before writing any script. Read real metre coordinates; never guess depths drawn in `side` or `top`.
4. **Preview geometry & read measurements**: `model_3d(action="asset_preview", job_id="<id>", params={"script_path": "...", "inventory": {"Body": "visible; inferred"}})`. A geometry preview without `materials` runs UV ready check + Stage 2 bakes and returns `check.materialReport.partMeasurements` (shading-removed colours, size, AO/curvature/thickness stats, touching parts, and saved concept crop PNGs per part).
5. **Author explicit materials per part**: inspect each part's concept crop and measurements, then pass explicit typed layer stacks via `model_3d(action="asset_preview", job_id="<id>", params={"materials": {...}})` (see `materials` and `reference-materials`). There is **no** material library, no stack-by-name picking, and no grey fallback. The product checks every part under neutral light against its concept crop and sends failing parts back with both images and numbers; revise until every part passes (or record a per-part `intended_difference`).
6. **Inspect `check.turnaround.sheetPath` (`check.jpg`)**: inspect BOTH the red/cyan ortho diffs AND the two oblique renders, plus `check.review.defects`, `check.materialCheck`, and `check.warnings`. Iterate while previews remain until every trusted view matches >= 90, `check.review.shape >= 6`, and `check.materialCheck.passed` is true. A review with `available: false` did not run and is not a pass.
7. **Deliver**: `model_3d(action="asset_deliver", job_id="<id>", params={"review": {"Body": "verified; inferred"}})`. If the independent review could not run, this runs it again for the same revision without a preview. If it still cannot run, stop and tell the user the reason.

## Decisions that go wrong most often
- **Cross sections**: Choose construction from the observed profile. Flat `trace()` keeps parallel sides, `round` or `edge` changes the section, `Part.form()` combines two profiles and `turn()` revolves a profile.
- **Paths**: Use `Part.tubes()` for a reliable traced path or `pipe()` for explicit spatial control. Verify depth and continuity across views.
- **Floating or interpenetrating parts**: read `check.warnings` every preview. Seat every joined part with deliberate contact (not >10% buried inside another solid and no unintended gap).
- **Wrong scale or ungrounded Z**: always model in the turnaround's metres with `finish()` (`scale=1.0`, ground at `Z=0`). Set real size via `asset_views(params={"size": ...})`, never `finish(scale=...)` when turnaround views are active.
- **Modeling vs. authored materials**: model geometry that defines the silhouette, physical thickness/openings, bevels, and moving parts. Author each required surface property from evidence in the current request. Keep reference images separate from the material maps.
- **Copying one stack onto different parts**: two parts that look different in the concept cannot share identical stacks (rejected outright).
- **Skipping `rulers.png` or `check.jpg`**: open both images directly. Passing 90% ortho match with a blocky box still fails oblique review.
- **Stale revisions after redrawing views**: calling `asset_views` again marks prior revisions stale; always run `asset_preview` before `asset_deliver`.
- **Invalid part names**: `Part(name)` must match `[A-Za-z_][A-Za-z0-9_]*` and be unique case-insensitively (no hyphens or spaces).

## Stop conditions
- **Done**: `asset_deliver` succeeds with `ready=true`, `check.materialCheck.passed=true`, `check.review.shape >= 6`, zero unresolved `check.warnings`, and every `inventory` key reviewed honestly.
- **Hand back to user**: previews are exhausted without passing, no image channel and no agent image tool can draw the views, the independent review cannot run, or the user wants to accept an earlier revision in the desktop panel.

## Chapters & references
- `views-and-rulers`: reading `rulersPath`, `trusted` views, `side_mirrored` / `swap_front_rear`, redrawing bad sheets.
- `geometry-and-forms`: choosing `form`, `trace`, `tubes`, `turn`, primitives, and clean part splits.
- `review-and-iterate`: inspecting `check.jpg`, fixing `hints`, oblique defects, and warnings.
- `edit-model`: changing a finished model.
- `read-and-split`, `blockout-to-form`, `hard-surface-detail`, `materials`, `score-and-iterate`: 4-view `blender_session` tasks. Their delivery is in `assetstudio-game-delivery`.
- `reference-kernel`, `reference-materials`, `reference-errors`: lookup tables for `studio_forms`, material authoring vocabulary, and error recovery.
