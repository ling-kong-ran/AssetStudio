---
name: assetstudio-vfx
description: Design and edit layered real-time visual effects, assign textures, place selected assets and verify engine delivery inside AssetStudio.
---

# Real-time effects

Use the current brief, project art direction, selected object, layer locks, frame notes and reference material. Treat supplied media as visual evidence. The designer owns the visual idea, timing, physical sources, material choices and all inter-layer relationships.

## Choose the operation

- For a new effect or a written revision, use vfx(action="plan") and include the current graph for a revision. Read direction.md for design requirements, layers.md for direct layers, and spatial.md for spatial material operators.
- If you already designed the layers, supply complete structured params as defined in layers-and-textures.md. The compiler validates the design and does not infer missing choices. Do not turn a failed call into a preset search.
- Use vfx(action="list_presets") when asked to browse existing assets. Only place an explicitly selected preset. If it is unavailable, surface the reason. Use vfx(action="unlock_preset") only with permission to unlock the selected item.
- To place the plan, use vfx(action="add_to_scene") with the complete returned spec and the intended target. Use the returned ID for vfx(action="update_item"). For a character attachment use scene(action="bind_vfx_socket") with the actual actor and socket.
- Use the existing workflow for previsualization, feedback and texture production. A revision should touch only the requested layers and dependencies. Preserve confirmed artifacts. Honor the configured global image provider. Do not ask the user to generate or download a texture.

## Verify the result

Inspect the requested camera and time range with scene(action="capture_viewport"). Check the event frame, motion, contact, layer visibility, silhouette, clipping and loop seam as applicable. Handle frame_notes for the selected item only. Save the exact confirmed graph before vfx(action="bake_glb"). Report any missing dependencies or unsupported export features. Distinguish a saved design, a baked file and an engine-verified delivery.
