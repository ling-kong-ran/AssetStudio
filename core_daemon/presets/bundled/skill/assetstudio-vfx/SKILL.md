---
name: assetstudio-vfx
description: Use when designing, changing or placing real-time visual effects, or drawing their textures, for a scene or a game engine.
---

# Real-time effects

An effect is a list of layers in one or more phases, named by how they are drawn and moved. The workshop and the game engines replay the same compiled result.

## Choose the operation

- For a new effect or a written change use vfx(action="plan"). Pass the current graph for a change, and pictures when there are references. The server photographs the current graph for the designer; pictures you pass with shows="current" take the place of those. A reference video goes in as video_path: the server splits it into its telling moments.
- To design it yourself read `assetstudio-vfx/design` with studio_info(action="skill", params={"name": "assetstudio-vfx/design"}) and get the format with vfx(action="contract"). Check your graph with vfx(action="check"); it returns every problem with its place. Do not turn a failed call into a preset search.
- Use vfx(action="list_presets") when asked to browse existing assets. Only place an explicitly selected preset. If it is unavailable, say why. Use vfx(action="unlock_preset") only with permission to unlock the selected item.
- To place an effect use vfx(action="add_to_scene") with the complete returned spec and the intended target. Use the returned ID for vfx(action="update_item").
- Use the workflow for previews, feedback and drawn textures. A change should touch only the requested layers and what depends on them. Honour the configured image provider. Do not ask the user to generate or download a texture. A single texture is drawn by vfx(action="generate_texture"); hand it the pictures that show what is wanted, and the texture it replaces. `params.on` is a list of what it is laid on, so that whoever paints it knows: card (sprites and surfaces, and what holds without it), streak, ribbon, solid, body. When a texture cannot be drawn or a gas cannot be simulated, say what is missing and keep the design as it is; do not swap in a simpler layer.

## Verify the result

Check a design with vfx(action="check") before it is placed and work through what it reports. Look at the pictures that come back and hold them against the request. Report missing dependencies and engines that have no player for effects. Say apart what was designed, what was exported and what was seen running in an engine.
