# Hard-Surface Detail (`hard-surface-detail`)

## 1. Proportional bevel widths
Let `L` be the asset's longest dimension (metres):
- Primary structural hard edges: bevel width `0.005 * L` to `0.010 * L` (0.5%–1.0%), `segments = 2`.
- Secondary panel seams and small chamfers: `0.002 * L` to `0.004 * L`, `segments = 1` or `2`.
- Pass `bevel` directly to `extrude_outline`; for complex meshes in `model_3d(action="blender_session", params={"op": "exec"})`, apply a `BEVEL` modifier (`limit_method='ANGLE'`, `angle_limit=math.radians(35)`, `clamp_overlap=True`).

## 2. Support loops and smooth transitions
- Add a `0.005 * L` chamfer or double support ring at cylinder/revolve end caps to prevent shading gradients on flat faces.
- Keep lofted section radius jumps within `30%` of the adjacent average radius; insert a transition ring at sharp bends.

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
- Enable smooth shading with a `WEIGHTED_NORMAL` modifier (`keep_sharp = True`) or mark sharp edges above 40 degrees so large flat panels stay artifact-free.
- Apply `MIRROR`, `ARRAY`, and `BOOLEAN` modifiers before running `silhouette_fit` or scoring.

## 5. Interface contact self-check
```json
model_3d(action="blender_session", params={"session_id": "<task_id>", "op": "audit_interfaces"})
```
- Eliminate unintended floating gaps larger than `0.005 * L` between adjacent parts, then proceed to `materials`.
