# Hard-Surface Detail (`hard-surface-detail`)

## 1. Bevels
- An edge without a bevel has no width, so it shows no highlight of its own. How wide and how round each edge is follows from the reference.
- `bevel` of `extrude_outline` is a width in metres. It applies to every edge of the part, with two segments. `0` leaves the edges sharp.
- In `model_3d(action="blender_session", params={"op": "exec"})` a `BEVEL` modifier has a `width` in metres. One segment is a flat chamfer; more segments round it and add triangles. With `limit_method='ANGLE'` it takes only edges whose faces meet at more than `angle_limit` (radians). `clamp_overlap=True` stops neighbouring bevels before they run into each other.

## 2. Support loops and smooth transitions
- Smooth shading averages the normals of the faces at a vertex. Where a flat cap shares its rim with a curved wall, a gradient runs over the cap. A chamfer or a second ring next to the rim keeps the gradient between the two rings; an edge marked sharp has none.
- Between two sections of a loft the wall is straight. The whole change of radius happens there, and a further section between them is where the slope can change.

## 3. Clean boolean cutouts
When cutting holes, slots, or bevels via boolean difference in `op="exec"`:
1. Configure `mod.solver = 'EXACT'`, `mod.use_self = True`, `mod.use_hole_tolerant = True`.
2. Apply the modifier and delete the cutter object.
3. Clean up in `bmesh`:
   - `bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)`
   - `bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=list(bm.edges))`
   - `bmesh.ops.join_triangles(bm, faces=list(bm.faces), angle_face_threshold=0.05, angle_shape_threshold=1.57)`
   - `bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))`
4. Verify `nonManifoldEdges == 0` and remove any loose vertices or zero-area faces.

## 4. Weighted normals and modifier freeze
- A `WEIGHTED_NORMAL` modifier lets large faces decide the normals at their corners, so flat panels stay evenly lit under smooth shading. `keep_sharp = True` leaves the edges marked sharp as they are.
- Apply `MIRROR`, `ARRAY`, and `BOOLEAN` modifiers before running `silhouette_fit` or scoring.

## 5. Interface contact self-check
```json
model_3d(action="blender_session", params={"session_id": "<session>", "op": "audit_interfaces"})
```
- It measures the parts that say what they are attached to, as custom properties set in `op="exec"`. A part without them is not measured, so an empty list says nothing about its gaps.
  - `as_interface_type`: `surface_panel` or `host_mount` for a part on the surface of another, `flush_joint` for one beside another whose faces have to be level.
  - `as_host_name`: the object it sits on, several separated by commas. Each is measured.
  - `as_face_normal`: only for `flush_joint`, the direction `[x, y, z]` in the world that the level face looks in.
  - `as_max_gap_mm`: how far the part may be from each host. `as_max_proud_mm`: how far it may stand out of the surface, or for `flush_joint` how far its face may be above or below. In millimetres of the session.
- `measurements` holds `gapMm` for each host and `proudMm` or `stepMm` (negative is deeper). A limit that is not set gives the number and no defect. A part that names no host, an object that does not exist or an unknown type is listed as a defect, because nothing was measured.
- It also lists closed meshes that are inside out, faces folded back onto themselves, and large parts whose surfaces lie in one another and flicker.
- The materials come next: `materials`.
