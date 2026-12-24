# Views and Rulers (`asset_views`)

## 1. Obtain the 4-view turnaround sheet
- **Server image channel available**: call `model_3d(action="asset_views", job_id="<id>", params={"generate": True, "size": 0.6})`. Pass real longest dimension in metres (`size`) whenever you know it — leaving `size` unset defaults to 1.0 m.
- **Your own image tool**: draw a 2x2 sheet from `turnaround.prompt` with `conceptPath` attached, save locally, and call `model_3d(action="asset_views", job_id="<id>", params={"sheet_path": "/abs/path/sheet.png", "size": 0.6})` (or `params={"images": {"front": ..., "side": ..., "back": ..., "top": ...}}`: all four, each its own drawing. A missing view, the concept picture itself or the same picture twice is refused).
- **Nobody can draw (no image channel and no image tool of your own)**: stop. Tell the user to set up an image channel in AI Channels or to supply four drawings. The job stays at this step; once either exists, call `asset_views` again with the same `job_id`.

## 2. Open `turnaround.rulersPath` before scripting
Open `rulers.png` directly with your file/image viewer. All four views share one metric coordinate frame:
- **Axes**: `X` right, `Y` rear, `Z` up, ground at `Z = 0`.
- **`front` / `back`**: `(x, z)` coordinates.
- **`side`**: `(y, z)` with the object's front at the **left** (`-Y`).
- **`top`**: `(x, y)` with the object's front at the **bottom** (`-Y`).

## 3. Check `turnaround.consistency` before trusting a drawing
- **`trusted`**: only views listed in `turnaround.consistency.trusted` are modeling targets. A `back` or `top` view that contradicts `front` and `side` is excluded; do not distort the model to chase an untrusted view.
- **`repairs` contains `"side_mirrored"`**: the product mirrored `side` to agree with `top`. Compare `rulersPath` against `conceptPath`: confirm the object's front sits at the **left** of `side` and the **bottom** of `top`. If BOTH are backwards, call `model_3d(action="asset_views", job_id="<id>", params={"swap_front_rear": True})`.
- **`conflicts` with `leftOut: null`**: `front` and `side` contradict each other. Redraw before modeling via `model_3d(action="asset_views", job_id="<id>", params={"generate": True, "notes": "state exact fix"})`.
- **Concept wins over drawings**: drawings are an image model's inference; whenever a drawing contradicts `conceptPath`, follow `conceptPath` or redraw the sheet.

## 4. Redrawing after a preview
You may call `asset_views` again with `params.notes` or a new `sheet_path` at any point. Note that replacing the drawings marks all prior revisions in `staleRevisions` — you MUST run `model_3d(action="asset_preview")` again on the new drawings before `asset_deliver`.
