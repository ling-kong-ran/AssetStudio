# Changing a finished model

A change is saved as a new version of the model; the one before stays. Keep every part, size, colour and name the request does not mention. Take the smallest tool that does it.

## Ready-made operations

`model_3d(action="refine", asset_id="<id>", operation="<operation>", params={...})`. `part` limits an operation to one mesh of that name; without it the whole model is changed. A parameter an operation does not use is refused.

| `operation` | `params` | What it does |
|---|---|---|
| `normalize` | `height` | Scales the model to that height in metres and puts it on the ground. |
| `decimate` | `targetTriangles` or `ratio`, `preserveUv`, `sharpAngle` | Removes triangles. `bakeMaps` puts the lost relief into textures of `bakeResolution` (512 to 4096). |
| `quad_retopo` | `targetFaces`, `symmetry`, `preserveSharp`, `faceRetopo`, `transferWeights`, `bakeMaps`, `bakeResolution` | New even quads over the same shape. `transferWeights` keeps the skinning, `faceRetopo` gives a human face its loops. |
| `smooth` | `mode`, `levels`, `sharpAngle` | `mode` `geometry` moves the surface `levels` times, `shading` only the light on it. |
| `shade_smooth` | `sharpAngle` | Shades smooth; edges above `sharpAngle` degrees stay hard. |
| `subdivide` | `levels` | Divides every face, `levels` times. The first time six triangles come from each, every further time four times as many. |
| `merge_vertices` | `distance` | Joins vertices closer than that many metres. |
| `recalc_normals` | none | Turns faces that point inwards. |
| `smart_uv` | `angle`, `margin`, `sharpAngle`, `seamsFromSharp`, `averageScale` | Unwraps again. The textures of the model no longer fit afterwards. |
| `material_color` | `color`, `metallic`, `roughness` | `color` is `#RRGGBB`; the other two go from 0 to 1. |

## Changing the shape

What none of these can do is a Blender script on the model itself, in a session with a name of your own:

```json
model_3d(action="blender_session", asset_id="<id>", params={"session_id": "edit_1", "op": "init", "forward_axis": "-y", "base_auto_align": false, "base_hardsurface_refine": false})
model_3d(action="blender_session", params={"session_id": "edit_1", "op": "exec", "script": "..."})
model_3d(action="blender_session", asset_id="<id>", params={"session_id": "edit_1", "op": "bake_export", "category": "scene_prop", "name": "...", "preserve_parts": true})
```

- `init` opens the model in its own size, in metres, and the saved version keeps that size. A model under 5 cm is enlarged to 5 cm for the work: `baseGlbImport.exportScale` in the answer is what every length is multiplied by when the version is saved. `target_length` is only for changing it: the longest side the whole model is scaled to, in metres.
- `exec` runs Blender Python on what is there. Z is up and the front looks along -Y. List the objects first and work on the ones that are meant. The script does not open or save files. It can be sent again and again; the session keeps its state.
- Look at the pictures an answer names before the next step.
- `bake_export` saves the version. Pass `asset_id` again so that it belongs to the model, and the `category` the model has.
- Empties, lights, cameras and the hierarchy between objects are not kept. A model with a skeleton loses its animation this way: use the operations above for it, or say that it cannot be done.

- For new parts the script can import `studio_forms`; `assetstudio-modeling/geometry-and-forms` says which builders work without drawings. `finish()` adds the parts to what is in the session, with the colours and factors given to `mat()`, and changes no object that was there. Lengths are those of the session, see `init`.

`assetstudio-modeling/reference-kernel` has the signatures of the builders. Materials made of layers are in `assetstudio-modeling/materials`, moving parts in `assetstudio-joints`.
