# Geometry and Forms (`studio_forms`)

`studio_forms` can be imported by the scripts of `asset_preview`, `blender_build` and `blender_session`. Every signature is in `assetstudio-modeling/reference-kernel`: `studio_info(action="skill", params={"name": "assetstudio-modeling/reference-kernel"})`.

## 1. Plan functional parts
Use independent nodes for movement or replacement. Group static detail where useful. Use `part.mirror("RightName")` only for verified mirrored geometry.
- **Naming rule**: `Part(name, pivot=(x, y, z))` requires a unique ASCII identifier `[A-Za-z_][A-Za-z0-9_]*` (case-insensitive). No hyphens, spaces, or duplicate names.
- **Coordinate rule**: metres, `Z=0` at ground, `X` centered, front toward `-Y`. The parts exist in the scene only after `finish()`, called once at the end. A single-concept job is measured against its drawings, so there `scale` stays `1.0`.

## 2. Choose by geometry
Select or combine builders to match the reference. Check the generated sections against all available views.
`form`, `trace`, `tubes` and `VIEWS` read the drawings of a single-concept job (`asset_views`) and are refused in any other script. The other builders take coordinates and work everywhere.

| Geometric control | Available method |
|---|---|
| Two profiles (drawings) | `part.form(m, Z, front=box, side=box, power=2)`. Higher powers produce squarer sections. Split disjoint runs if a scanline would bridge a gap. |
| Extruded outline (drawings) | `part.trace(m, view, depth=(a,b), box=...)`. Use `round` for curvature or `edge` for a taper in the observed direction. |
| Traced centreline with depth samples (drawings) | `part.tubes(m, view, depth=[(z,y),...], box=...)` |
| Explicit spatial path | `part.pipe(points, radius, m)` |
| Rotational profile | `part.turn(center, axis, profile, m, n=segments)` |
| Hollow rotational profile | `part.shell(center, axis, profile, wall, m)` |
| Sections or a surface given as points | `part.loft(rings, m)`, `part.patch(grid, thickness, m)` |
| Boxes, cylinders, balls | `part.box(center, size, m)`, `part.cylinder(center, axis, radius, length, m)`, `part.ball(center, radius, m)` |
| Holes | `part.bore(center, axis, radius, length)`, `part.slot(center, axis, along, length, width, depth)` |

Choose bevel width from observed edge shape and scale. Keep sharp edges where the design requires them.

## 3. Avoid floating and interpenetrating parts
- Read coordinates from `rulers.png` so attached parts meet as designed at their seam — never leave unintended air gaps (triggers floating-part warning).
- `check.warnings` names two parts when their overlap is more than 20% of the smaller one's volume, when one lies inside the other, or when their surfaces cross and the volume cannot be measured. Below that an overlap is not reported.

## 4. Geometry vs texture projection
- **Geometry** changes the silhouette, has thickness, can be open (`bore`/`slot`) and can move. It is there in a clay render, from every side.
- **A texture** changes colour, gloss and, as a normal map, the shading of a surface. It changes no silhouette, and what exists only in the colour is gone in a clay render.
- The same feature can be either. What the reference or the component's `details` show as raised, recessed or open needs geometry; what they show as painted or printed on a surface does not.
- Use `mat(name, color, metal=..., rough=..., glow=..., transmission=..., ior=...)` for working slots. Supply numeric factors from the reference and brief. Slot names are identifiers only.

## 5. What a script may use

Import only bpy, bmesh, mathutils, math, random, numpy and studio_forms. No open/eval/exec/getattr, no dunder attributes, no os/sys, no bpy.ops.wm/script/import_*/export_*, no handlers, drivers or text blocks. A script that breaks this is not run, and the error names the line and what to use instead.
