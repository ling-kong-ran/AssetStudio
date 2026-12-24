# Score and Iterate (`score-and-iterate`)

## 1. Align the oblique camera once and lock it
Before round 1 scoring, run `fit_iso_camera` once:
```json
model_3d(action="blender_session", params={"session_id": "<task_id>", "op": "fit_iso_camera", "ref_4view_path": "<4view.png>"})
```
The solved camera is persisted in `iso_camera.json` for all subsequent rounds. Do not re-run it to cherry-pick a higher score.

## 2. Render, score, and report each round
```json
model_3d(action="blender_session", params={"session_id": "<task_id>", "op": "audit_diff", "ref_4view_path": "<4view.png>"})
```
Immediately register the round with `model_3d(action="task_update")` (the server reads authoritative scores from `score_id`, never agent-supplied scores):
```json
model_3d(action="task_update", params={
  "task_id": "<task_id>", "stage": "modeling", "progress": 50,
  "message": "Round 2 scored",
  "round": {"round": 2, "score_id": "<fidelity.scoreId>", "renders": "<captures>", "note": "summary of edits"}
})
```
- `stage` must be an active stage; finish with `model_3d(action="task_complete")` or abort with `model_3d(action="task_fail")`.

## 3. Scoring rules and pass bar (strict)
- **Held-out scoring**: views used by `voxel_carve`, `intersect_outlines`, `extrude_outline`, `silhouette_fit`, or projection are recorded in `constructionViews`. `overallScore` evaluates only `heldOutViews` (`iso`); orthographic views serve as geometry consistency (`orthoGeometryScore`).
- **Pass criteria**: `perView.iso.overall >= 90.0` (with `isoScored == true`) AND `orthoGeometryScore >= min(90.0, geometryCeiling - 2.0)`.
- **Round cap**: at most **10** rounds. Stop immediately upon passing and move to `assetstudio-game-delivery`; if round 10 does not pass, stop and deliver the best revision honestly.
- **No score padding or gaming**: never add invented props, backdrops, or hidden blocks to inflate coverage; never try to clear `constructionViews`. `task_complete` rejects unscored `iso` submissions.

## 4. Prioritizing edits from `hints`
`fidelity.hints` is sorted by `areaPct` descending (`view`, `kind` = `missing`/`excess`, `u`, `v`, `bboxUV`):
1. Fix the largest `areaPct` structural errors visible in `iso` first (`top`: u=+Y, v=+X; `side`: u=+Y, v=-Z; `front`: u=+X, v=-Z).
2. Tune `appearanceScore` (hue and value contrast) after geometry passes.
3. Revert any edit that drops `perView.iso.overall` by more than `0.5` points.
