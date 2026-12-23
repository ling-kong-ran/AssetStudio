# Review and Iterate (`asset_preview`)

## 1. Always open `check.turnaround.sheetPath` (`check.jpg`)
After every `model_3d(action="asset_preview")` call, inspect the generated `check.jpg` image directly — never rely on numeric scores alone.
- **Ortho diff panels**: **red** = drawing missing from the model; **cyan** = model protruding outside the drawing.
- **Oblique panels**: two 3/4 renders beside `conceptPath`. Check cross-section roundness, bevels, depth proportions, and unseen sides.

## 2. Fix in strict priority order
1. **`check.review.defects`** (the review runs once outlines reach `ready`): an independent visual review scores `shape`, `surface`, and `clean` from 1 to 10. `asset_deliver` refuses `shape < 6`. Fix slab/boxy stand-ins, wrong cross-sections, or missing features first.
2. **Largest `check.turnaround.hints` on trusted views**: each hint gives a box in that view's metres (`missing` or `excess`). Fix the biggest area first. Ignore views not listed in `turnaround.consistency.trusted`.
3. **`check.warnings`**: eliminate unintended floating parts (add joining brackets or shift contact) and deep interpenetrations (trim overlap so parts meet cleanly).
4. **`check.joints`** (if articulated): resolve any `hits` before delivery. To test joint-only edits without rebuilding geometry, call `model_3d(action="asset_preview", job_id="<id>", params={"joints": {...}})`.

## 3. Iteration discipline
- **Do not stop with previews left** while `check.turnaround.ready` is false, `check.review.shape < 6`, or major warnings remain. A preview takes under a minute; use the budget to actually fix defects.
- **Fast parameter tweaks**: read numbers from `PARAMS["name"]` in your script and pass `params={"parameters": {"name": value}}` to `asset_preview`.
- **Two views disagreeing**: if fixing `front` breaks `side` on a feature, the drawing sheet itself is inconsistent — call `model_3d(action="asset_views", job_id="<id>", params={"generate": True, "notes": "..."})` to redraw, then run `asset_preview` again (prior revisions become `staleRevisions` and cannot be delivered).
- **When `check.review.available` is false**: the review could not run (`check.review.reason` says why), so the revision cannot be delivered yet. `asset_deliver` runs the review again for the same revision, without a preview. If it still cannot run, stop and tell the user the reason. Your own look at the renders does not replace it; only the user can deliver such a revision, in the desktop panel.
