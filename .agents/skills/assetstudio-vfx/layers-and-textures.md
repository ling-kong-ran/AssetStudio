# Editing layers and textures

## Structured plan

vfx(action="plan") accepts an explicit design with params.title, kind, category, color, design and parts. Supply the supported kind and category, hex base color and a design with version 1, frames, radius, seed and loop. Declare event only for a timed event. Declare surface, spatial, roof and excludeParticles as appropriate. Use layers.md for required part fields, units and optional operators. Every artistic decision belongs in the submitted data. Bring validation errors back to the author. A complete graph for revision goes in params.graph with the requested change in prompt. Keep structured parts separate from graph revisions.

## Review and targeting

Check the selected item, current frame, visibility and locked layer IDs before changing anything. Read frame_notes in the VFX scope. Honor protected layers and their sources. Keep manual edits and existing media that are outside the request. Refer to exact IDs. Recheck all references after deletion. Use the original timeline as the coordinate system when comparing successive revisions.

## Material changes

Use vfx(action="generate_texture") for a requested layer texture through the global provider. Specify the layer ID and describe the actual texture the design needs. Use vfx(action="set_texture") for an explicitly supplied texture or to clear one. Preserve alpha, scale and tiling intentionally. Inspect how the layer reads over time and how it interacts with neighboring layers. If a source is unavailable or a request is uncertain, preserve the current design and report the issue. Do not submit a second request on an uncertain result.

## Delivery

Verify that the current graph, approved revision and exported asset correspond. Keep a failed export recoverable without redoing material generation. Document any unsupported operators in the target engine. Provide a concrete failure location and action for unresolved feedback.
