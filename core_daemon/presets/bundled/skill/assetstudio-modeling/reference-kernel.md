# Reference: `studio_forms` Modeling Kernel

Import: `from studio_forms import Part, mat, finish, ring, fair, unit, frame, X, Y, Z, PARAMS, VIEWS`
Available in the scripts of `asset_preview`, `blender_build` and `blender_session`. `VIEWS`, `form`, `trace` and `tubes` need the drawings of a single-concept job, `PARAMS` holds the `parameters` of its `asset_preview` and is empty elsewhere.
Frame: world metres, `X` right, `Y` rear, `Z` up, front faces `-Y`, ground at `Z = 0`.

## Top-level functions
| Function & signature | Purpose |
|---|---|
| `unit(value)` | Normalize `"X"`, `"-Y"`, or `(x,y,z)` to unit `Vector` |
| `frame(axis)` | Orthonormal basis `(u, v, w)` around `axis` |
| `mat(name, color, metal=0.0, rough=0.4, *, glow=0.0, transmission=0.0, ior=None)` | Declare a working slot with an explicit sRGB hex colour and physical inputs |
| `ring(center, axis, radius, n=24, phase=0)` | Closed circular/elliptical point loop (`radius` or `(rx,ry)`) |
| `fair(rows, steps=3)` | Shape-preserving smooth interpolation of path or section loops |
| `finish(scale=1.0, uv_scale=.45, crease=43, separate_caps=True, texture=True, texture_size=None, materials=None)` | Emit all parts once and apply the supplied layers (`scale=1.0` with views). Outside a single-concept job parts without layers keep the factors of `mat()` |

## `Part(name, pivot=(0, 0, 0))` methods
`name` must match `[A-Za-z_][A-Za-z0-9_]*` and be unique case-insensitively.

| Method & signature | Purpose |
|---|---|
| `form(material, axis=Z, front=None, side=None, top=None, back=None, power=2.0, steps=40, n=32, color=None, caps=True)` | Loft rounded/boxy solid measured from 1–2 drawings showing `axis` |
| `trace(material, view, depth, box=None, color=None, tol=60, detail=0.004, round=0, edge=None)` | Extrude drawing outline + holes along view depth (`round=0..1`, `edge="left"\|"right"\|"top"\|"bottom"`) |
| `tubes(material, view, depth, box=None, color=None, tol=60, radius=None, along="v", n=12)` | Sweep round tubes along centerlines of a drawn frame/rail/wire |
| `box(center, size, material, bevel=0, rotation=(0, 0, 0), segments=2)` | Oriented box (`bevel="auto"` or metres) |
| `cylinder(center, axis, radius, length, material, n=24, bevel=0)` | Cylinder along `axis` with optional end bevel |
| `turn(center, axis, profile, material, n=24, caps=True)` | Solid of revolution from `[(offset, radius), ...]` |
| `shell(center, axis, profile, wall, material, n=24, inside=None)` | Hollow watertight revolved wall of thickness `wall` |
| `pipe(points, radius, material, n=12, caps=True)` | Circular sweep along 3D `points` (`radius` scalar or list) |
| `loft(rings, material, caps=True)` | Skin matching closed section loops |
| `patch(grid, thickness, material, edge=None)` | Solidify a 2D grid of 3D points along surface normals |
| `ball(center, radius, material, n=16)` | UV sphere at `center` |
| `mesh(vertices, faces, material)` | Append raw vertices and polygon index tuples |
| `bore(center, axis, radius, length, n=24, *, material=None)` | Cylindrical cutout. `material` from `mat()` is applied to the new walls. A part with one material can omit it. Multiple source materials require an explicit choice. |
| `slot(center, axis, along, length, width, depth, segments=6, *, material=None)` | Capsule-shaped cutout. The new walls use the same material selection rules as `bore`. |
| `copy(name, matrix)` | Clone `Part` and its pivot through a 3x3/4x4 `Matrix` |
| `mirror(name, axis=0)` | Mirror `Part` and pivot across X=0 (`axis=0`), Y=0 (`1`), or Z=0 (`2`) |
| `array(count, axis=Z, center=(0, 0, 0))` | Radially repeat current geometry `count` times (1..512) |

## `VIEWS` helpers
| Helper & signature | Purpose |
|---|---|
| `VIEWS.size` | Turnaround bounding box `(W, D, H)` in metres |
| `VIEWS.spans(view, along, box=None, color=None, tol=60, steps=40)` | Sample `[(pos, low, high)]` foreground extents along `"u"` or `"v"` |
| `VIEWS.outline(view, box=None, color=None, tol=60, detail=0.004)` | Extract simplified 2D outline loops from one drawing |
