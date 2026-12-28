# Materials (`materials`)

Materials are **authored explicitly per part**. Every layer type and mask with its required parameters is in `assetstudio-modeling/reference-materials`: `studio_info(action="skill", params={"name": "assetstudio-modeling/reference-materials"})`. There is **no** library of ready-made materials to pick by name, no silent defaults, no grey fallback, and no concept projection.

## Author the current surface

Use the brief, the measured crop and the part's physical dimensions to determine the required surface properties.
Select only the operations and masks that account for visible evidence. A uniform surface may use a single base layer.
Set roughness, metallic response, coverage, emission and transmission independently. Keep scene lighting out of base colour.
For Blender’s Principled BSDF, read base colour as sRGB. Load roughness, metallic and normal maps as Non-Color data and connect tangent normals through a Normal Map node.

Supply directions in the part's coordinate frame and convert observed periods to metres using the measured size.
An optional integer seed in [0, 1000000] controls stochastic layers. Reuse it when changing colours.
Proximity masks use explicitly supplied part identifiers or tags. Tags alone have no visual effect.
A painted_surface layer needs a flat, evenly lit, front-facing sample, image_path and real_world_size_m.
Keep the reference separate from the output texture.

## Check and send-back loop

Pass every part's stack in `model_3d(action="asset_preview", job_id="<id>", params={"materials": {"PartName": {"layers": [...], "tags": [...]}}})`. Missing any part or any required parameter stops immediately. After map generation, each part is rendered under neutral light from the concept's direction and compared with its masked concept crop: lit shadow-free colour CIE ΔE (emissive parts are measured from emission colour + unlit base so strong glow does not clip to white), long-axis direction only (never period) for single elongated features such as light strips/pipes/trim lines, directional alignment where the crop has direction above budget thresholds or the stack declares a directional pattern layer (grid-like and isotropic surfaces compare colour and structure presence only; no brightness-range check). Failing parts return both images and exact numbers in `check.materialCheck.failedParts` — revise parameters until passing, or state a per-part `intended_difference` recorded for the user. Identical stacks across visibly different parts are rejected outright.
