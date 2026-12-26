# Blockout to Form (`blockout-to-form`)

## 1. Carve an overall voxel envelope first (4-view `blender_session`)
```json
model_3d(action="blender_session", params={
  "session_id": "<session>", "op": "voxel_carve", "ref_4view_path": "<4view.png>",
  "resolution": 96, "sdf_smooth_sigma": 0.0, "target_length": 1.2,
  "object_name": "Carved_BaseMesh", "run_topo_audit": false
})
```
- Keep `sdf_smooth_sigma: 0.0` on hard surfaces to preserve crisp edges.
- Voxel carving fills concavities hidden from all three ortho views; cut them open or replace with clean parts. Never hand-push dense voxel vertices.

## 2. Build clean parts by geometry type
- **Flat plate / holed panel**: `model_3d(action="blender_session", params={"session_id": "<session>", "op": "extrude_outline", "part_id": "p01", "view": "top", "outline": [...], "depth": [0.0, 0.12], "holes": [...], "bevel": 0.008})`.
- **Revolved cylinder / collar / cone**: `model_3d(action="blender_session", params={"session_id": "<session>", "op": "revolve_outline", "part_id": "p02", "axis": "z", "center": [0.0, 0.3], "profile": [[0.0, 0.0], [0.22, 0.0], [0.22, 0.4], [0.0, 0.45]], "segments": 32})`.
- **Tapered hull**: sample sections via `op="hull_section"` (`axis`, `at`, `object="Carved_BaseMesh"`), then skin via `op="loft_sections"` (`sections`, `closed_ends=true`).
- **Multi-view intersection**: `op="intersect_outlines"` with `mode="boolean"` for sharp edges or `mode="voxel"` (`resolution=64, smooth=0.0`) for smooth solids.
- **Curved pipes / wires**: use `op="exec"` with Blender `CURVE` + `bevel_depth`, converted to capped mesh.

## 3. Verify against the envelope
```json
model_3d(action="blender_session", params={"session_id": "<session>", "op": "envelope_check", "hull_object": "Carved_BaseMesh"})
```
- Pull back any part with `excessRatio > 0.05` using its `excessBbox`.
- Once all primary parts are built, delete or hide `Carved_BaseMesh` in `op="exec"` and proceed to `hard-surface-detail`.
