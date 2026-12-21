# Review and Repair Component Sheets (`review-and-repair`)

## 1. Inspect every sheet at native resolution
Open `reviewPath` and each `sheetPath` (`iso, top / front, right`). Check:
- `check.projection.issues` and `check.requiresRegeneration` (if true, regeneration is mandatory).
- `check.radialCounts`: if a view is `uncertain`, count every repeated unit visually; never approve a mismatch.
- Missing details, flat fills, cropped edges, duplicate views, or leaked neighboring parts.

## 2. Repair in one batched pass per unit
- **Targeted fix (keep good angles)**: submit `params.components=[{"id": "<id>", "correction": "keep X; fix Y", "redraw_views": ["front", "right"], "seed": 42}]`. Do not combine `redraw_views` with `isolate_first: true`.
- **Localized patch**: add `redraw_boxes: {"top": [[left, top, right, bottom]]}` in generated tile coordinates (`0..1`, with margin around joins). Inspect `check.repairEdges` for hard mask seams afterward.
- **Full reset**: when a sheet is fundamentally wrong or repeats the same error, change strategy — rewrite `description` / `details` and submit a new `seed` without `correction`.
- Check `generationUsage` before spending extra passes.

## 3. Resolve scope & submit reviews
- Check `missingComponents` and `planChanges`. Restore dropped units/details, or supply a revised full `inventory` with `replan_reason` (and `remove: [...]` if removing a previously submitted unit).
- Record reviews bound to the current `sheetSha256`:
  ```json
  model_3d(action="component_views", job_id="<latest_cs_id>", params={
    "components": [{
      "id": "<id>",
      "review": {
        "accept": true,
        "sheet_sha256": "<sheetSha256>",
        "views": {"iso": "...", "top": "...", "front": "...", "right": "..."},
        "details": ["one finding per detail in original order"]
      }
    }]
  })
  ```
- Rejected sheets (`accept: false`) stay blocked until regenerated and re-reviewed. Proceed to `assemble-and-audit` only when `pendingReview`, `errors`, `missingComponents`, and `planChanges` are all empty.
