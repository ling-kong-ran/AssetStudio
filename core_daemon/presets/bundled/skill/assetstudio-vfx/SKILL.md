---
name: assetstudio-vfx
description: Design and edit real-time visual effects, place them in a scene and export them to game engines inside AssetStudio.
---

# Real-time effects

An effect is a list of layers in one or more phases, named by how they are drawn and moved. The workshop and the game engines replay the same compiled result.

## Choose the operation

- For a new effect or a written change use vfx(action="plan"). Pass the current graph for a change, and pictures when there are references. A reference video goes in as video_path: the server splits it into its telling moments.
- To design it yourself read design.md and get the format with vfx(action="contract"). Check your graph with vfx(action="check"); it returns every problem with its place. Do not turn a failed call into a preset search.
- Use vfx(action="list_presets") when asked to browse existing assets. Only place an explicitly selected preset. If it is unavailable, say why. Use vfx(action="unlock_preset") only with permission to unlock the selected item.
- To place an effect use vfx(action="add_to_scene") with the complete returned spec and the intended target. Use the returned ID for vfx(action="update_item"). For a character attachment use scene(action="bind_vfx_socket") with the actual actor and socket.
- Use the workflow for previews, feedback and drawn textures. A change should touch only the requested layers and what depends on them. Honour the configured image provider. Do not ask the user to generate or download a texture. When a texture cannot be drawn or a gas cannot be simulated, say what is missing and keep the design as it is; do not swap in a simpler layer.

## Verify the result

Look at the requested camera and time range with scene(action="capture_viewport"). Check the beats, contact, silhouette, brightness order, clipping and the seam of a loop. Handle frame_notes for the selected item only. Report missing dependencies and engines that have no player for effects. Say apart what was designed, what was exported and what was seen running in an engine.
