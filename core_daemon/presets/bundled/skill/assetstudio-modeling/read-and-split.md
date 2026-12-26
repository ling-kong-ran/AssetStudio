# Read and Split (`read-and-split`)

Use this chapter as step 1 of modeling from a 4-view sheet with `model_3d(action="blender_session")`. When the parts need sheets of their own, switch to `assetstudio-part-sheets` instead.

## 1. Run the reference gate first
```json
model_3d(action="reference_check", params={"ref_image_path": "<4view.png>"})
```
- Read `verdict`, `geometryCeiling`, `dimensionsRatio`, and `worstView`.
- If `verdict == "consistent"` (`geometryCeiling >= 95`), target `>= 90` on all views.
- Otherwise set the orthographic target to `min(90, geometryCeiling - 2)`. Resolve any view conflict using the two consistent views and name it in your answer.

## 2. Convert pixels into 3D part bounds
```json
model_3d(action="reference_parts", params={"ref_image_path": "<4view.png>", "target_length": 1.2, "max_parts": 24})
```
- Pass real-world `target_length` in metres when known (defaults to `2.0` longest side).
- Frame: X centered (width), Y centered (length), Z grounded at `0` (`[0, H]`).
- View axes: `top` is `[x, y]`, `side` is `[y, z]`, `front` is `[x, z]`.

## 3. Build the part plan
For each part record:
1. `id` and 3D `bbox` (`x/y/z` ranges).
2. `visibleIn` (which views show it; infer occluded depth from the oblique view).
3. `symmetricX`: when `true`, build one side and mirror (keep symmetry error under `0.5%` of longest side).
4. Geometry method:
   - Uniform-thickness plate / holed panel -> `extrude_outline`
   - Axisymmetric solid -> `revolve_outline`
   - Tapered multi-section shell -> `loft_sections`
   - Multi-view faceted solid -> `intersect_outlines(mode="boolean")`
   - Smooth freeform block -> `intersect_outlines(mode="voxel")`

## 4. Manual box extraction for monochrome parts
When color clustering merges separate blocks, extract outlines explicitly:
```json
model_3d(action="reference_outline", params={
  "ref_image_path": "<4view.png>",
  "view": "side",
  "bbox": {"y": [-0.6, 0.2], "z": [0.0, 0.5]},
  "target_length": 1.2
})
```

## 5. Lock the budget category
When game delivery is requested, choose the `category` of the delivery (`assetstudio-game-delivery`) now: it decides the limit for triangles. Proceed to `blockout-to-form`.
