# Geometry and Forms (`studio_forms`)

## 1. Plan functional parts
Use independent nodes for movement or replacement. Group static detail where useful. Use `part.mirror("RightName")` only for verified mirrored geometry.
- **Naming rule**: `Part(name, pivot=(x, y, z))` requires a unique ASCII identifier `[A-Za-z_][A-Za-z0-9_]*` (case-insensitive). No hyphens, spaces, or duplicate names.
- **Coordinate rule**: model in the turnaround's metres (`Z=0` at ground, `X` centered, front toward `-Y`). Always call `finish()` once at the end with `scale=1.0` when turnaround views are active.

## 2. Choose by geometry
Select or combine builders to match the reference. Check the generated sections against all available views.

| Geometric control | Available method |
|---|---|
| Two profiles | `part.form(m, Z, front=box, side=box, power=2)`. Higher powers produce squarer sections. Split disjoint runs if a scanline would bridge a gap. |
| Extruded outline | `part.trace(m, view, depth=(a,b), box=...)`. Use `round` for curvature or `edge` for a taper in the observed direction. |
| Traced centreline with depth samples | `part.tubes(m, view, depth=[(z,y),...], box=...)` |
| Explicit spatial path | `part.pipe(points, radius, m)` |
| Rotational profile | `part.turn(center, axis, profile, m, n=segments)` |

Choose bevel width from observed edge shape and scale. Keep sharp edges where the design requires them.

## 3. Avoid floating and interpenetrating parts
- Read coordinates from `rulers.png` so attached parts meet as designed at their seam — never leave unintended air gaps (triggers floating-part warning).
- Do not bury one part deeply inside another (exceeding ~10% of the smaller part's volume triggers interpenetration warnings). Terminate connected parts cleanly at the mating surface.

## 4. Geometry vs texture projection
- **Model as geometry**: anything that changes the silhouette, has physical thickness, an opening/hole (`bore`/`slot`), or articulates.
- **Leave to texture**: painted faces, eyes, labels, decals, panel lines, gauges, stripes, wear. `finish()` projects all four turnaround drawings into one base-color atlas.
- Use `mat(name, color, metal=..., rough=..., glow=..., transmission=..., ior=...)` for working slots. Supply numeric factors from the reference and brief. Slot names are identifiers only.

## 5. What a script may use

Import only bpy, bmesh, mathutils, math, random, numpy and studio_forms. No open/eval/exec/getattr, no dunder attributes, no os/sys, no bpy.ops.wm/script/import_*/export_*, no handlers, drivers or text blocks. A script that breaks this is not run, and the error names the line and what to use instead.
