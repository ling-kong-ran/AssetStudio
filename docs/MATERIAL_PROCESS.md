# Standard Material Process

**Principle:** The concept drawing is a reference — it tells what material, structure, and colours each part has. It is never projected onto the mesh as a texture. There is no library of ready-made materials to pick by name: the product ships **layer types** and **mask sources** (`core_daemon/data/materials.json`), gives the agent per-part **measurements** from the mesh and concept, lets the agent author every part's stack explicitly (using procedural rule layers and/or agent-painted flat surface samples), and checks every part against its concept crop before accepting it.

---

## 0. Audit of the Previous Pipeline (Removed & Replaced)

Previously, textures travelled from concept drawing to delivered GLB through four tightly coupled modules (all removed and replaced by the six-stage process below):

1. **Flow (`core_daemon/single_asset.py`)**: `asset_views` created `views.npz`; `asset_preview` ran `studio_forms.py`, whose `finish()` called `studio_views.bake(..., preview=True)` to project the four drawings into one `Turnaround_BaseColor` atlas; `asset_deliver` called `turnaround_hires.repaint_glb_for_delivery` (removed) to redraw/upscale into `views_paint.npz`, re-project at delivery size, and launch `blender_pbr_bake.py` (removed) before `build_game_asset`.
2. **Projection (`core_daemon/scripts/studio_views.py`)**: `bake()` and `project()` (removed; `studio_views.py` now keeps only orthographic geometry measurement helpers `Sheet`, `form_rings`, `prism`, `tubes` for modelling and per-part concept measurement) projected 2D concept pixels onto UV texels, causing smears, cross-part bleed, and baked-in painted lighting whenever 3D geometry did not match the 2D drawing 1:1.
3. **PBR Bakes (`core_daemon/scripts/blender_pbr_bake.py` & `core_daemon/scripts/studio_pbr.py`, both removed)**: Re-imported the GLB to bake AO/bevel normals and mapped Roughness/Metallic from a flat 13-entry `KIND_SPECS` table.
4. **Packing & Delivery (`core_daemon/deliver.py` & `bridges/blender_deliver.py`)**: Packed only `albedo`, `normal`, `roughness`, `metallic`, and `ao` without glTF emission strength, transmission, volume thickness, or engine capability reporting.

---

## 1. The Six-Stage Standard Process

Every model goes through six fixed stages. A stage that fails stops the pipeline with exact diagnostics rather than papering over faults downstream.

| Stage | Inputs | Outputs | Gate / Check |
|---|---|---|---|
| **1. Ready check** | Named-part mesh (`.blend`/`.glb`) + delivery budget (`game_budgets.json`) | Verified UV layout (1–4 texture sets if needed) and `ready_report` | Non-empty named parts; non-overlapping UVs in `[0, 1]` (except intentional shared/mirrored/array islands); zero degenerate UV triangles; metric scale `0.01 m`–`100 m`; budgeted texel density. Failure returns to modelling. |
| **2. Measure the shape (bakes & part measurements)** | Ready mesh (+ optional high-detail mesh) + turnaround/concept views | Dilated UV-space geometry bakes (`ao`, signed `curvature`, `thickness`, `normal_ws`, `position_ws`, `part_id`, `tangent_normal`, `near_part`/`near_material` proximity) + per-part **measurements** (`partMeasurements`: shading-removed lit colours, dominant palette, structure `dominantDirectionDeg`/`periodPx`/`confidence` from line edges, metric size, AO/curvature/thickness stats, touching parts, and masked RGBA concept crop PNG per part with surroundings excluded) | Every covered UV texel is finite and bounded; padding >= `max(8, size // 128)` px. Stage 2 bakes are the **only** geometric inputs masks may read. Measurements give facts from the part's own masked region, never material answers. |
| **3. Author materials per part** | Per-part measurements + masked concept crops + vocabulary schema (`core_daemon/data/materials.json`) | Explicit per-part authored stack (`materials` via `asset_preview`): ordered list of typed layers (`type`, explicit numeric/hex parameters, explicit `direction` in the part's own frame on every directional layer, `opacity`, `blend`, explicit `mask`), optional `tags`, optional per-part `intended_difference` | **No library, no stack-by-name, no silent defaults, no auto-assignment.** Any missing required parameter (including `direction` on directional layers) errors naming the parameter; any unauthored part stops texturing naming the missing part(s) (no grey fallback). |
| **4. Generate maps & check per part against concept** | Stage 2 bakes + validated Stage 3 stacks + masked concept crops | Full-resolution UV maps (`base_color` sRGB, `normal` OpenGL `+Y`, `roughness`, `metallic`, `ao`, plus `emission` + `emissiveStrength`, `transmission`, `thickness` when used) + per-part check (`authoring_check.json`) | Layers evaluate in **linear** colour space; directional & `painted_surface` layers evaluate in 3D triplanar space along the explicit `direction` in the part's canonical frame (never arbitrary PCA on near-square parts) so UV seams never break; 100% covered texels written; deterministic. Each part is rendered under calibrated neutral light from the concept direction (on an elongated bar for single elongated features such as light strips, pipes, and trim lines, determined by mask coverage and shape) and compared against its masked concept crop: lit shadow-free colour CIE ΔE (for emissive parts, measured from emission colour and unlit base rather than a clipped-white lit render); for single elongated features, colour and long-axis direction only (never period); direction is checked only when the crop's confidence/anisotropy exceed `game_budgets.json` thresholds (`>= 0.45` / `>= 0.25`) or the stack declares a directional pattern layer (planks/stripes at 90° wrong never pass), while grid-like and isotropic surfaces compare colour and structure presence only (no brightness-range check). Failing parts return to the agent with both images and exact numbers until every part passes or carries a user-visible `intended_difference`. Identical stacks on visibly different parts are rejected outright. |
| **5. Pack and export** | Stage 4 UV maps + ready mesh + target engines | Self-contained GLB (`KHR_materials_emissive_strength`, `KHR_materials_transmission`, `KHR_materials_volume`, `KHR_materials_ior` where used) + engine packs (`generic`, `unreal`, `unity`, `godot`, `blender`) + `material_capabilities.json` | Passes `delivery_audit` and Blender re-import; power-of-two maps at budgeted texel density; DirectX `-Y` normal flip for Unreal's textures and FBX, OpenGL `+Y` for Unity/Godot/Generic and in every GLB (Unreal's glTF importer flips it itself); ORM / MetallicSmoothness packing; each engine states clearly what channels it lacks. |
| **6. Check under light** | Delivered GLB + authored material plan | Dual-light Cycles verification renders (neutral studio + warm low sun) and `light_check.json` | Fails if any part is untextured or near-black, if a pattern breaks across a UV seam, or if any opaque part drifts from its authored colours by CIE ΔE >= 10 under neutral studio light. |

### Vocabulary: Layer Types, Mask Sources & Painted Surface

- **17 layer types (`core_daemon/data/materials.json`, `studio_materials.py`)**: `base`, `noise`, `brush`, `grain`, `planks`, `weave`, `stripes`, `panels` (multi-scale armour seams, rivets, vents), `trim`, `wear`, `dirt`, `cracks` (`cracks`/`facets`/`veins`), `masonry`, `pebble`, `emission` (`solid`/`screen_grid`/`bezel`), `transmission` (refractive + volumetric), and `painted_surface`.
- **14 mask sources & 6 combinators**: `all`, `curvature_convex`, `curvature_concave`, `ao`, `thickness`, `normal_up`, `normal_dir`, `height_gradient`, `noise_3d`, `cells_3d`, `part_id`, `edge_band`, `near_part` (distance to named part(s)), and `near_material` (distance to tagged parts such as `"ice"`), combined via `and`, `or`, `invert`, `subtract`, `remap`, and `smoothstep`.
- **`painted_surface` layer (`studio_painted_surface.py`)**: Takes a flat, front-on, evenly-lit material swatch generated by the agent's own image tool or the user's configured image generator (product code names no specific image model/server). The product does **not** trust the raw image:
  1. **Rejects** samples with borders/frames, isolated objects on a background, localized cast shadows, or perspective distortion.
  2. **Delights** residual large-scale brightness and colour-temperature gradients in linear space.
  3. **Makes tileable** via minimum-error boundary quilting (Efros-Freeman DP cuts across low-gradient wrap columns) and **verifies** wrap-seam continuity against interior texture steps.
  4. **Derives** periodic height (denoised to prevent micro-speckle on smooth metal) and micro-roughness maps in `[roughness_min, roughness_max]`.
  5. **Applies** in object space along the part's axis scaled by explicit `real_world_size_m`, combining cleanly with explicitly authored wear, dirt, and emission layers on top.

### Stage-by-Stage Verification Suite (`tests/backend/materials/`)

- Stage 1 & 2 (Ready Check & Geometry Bakes): `test_material_bakes.py`
- Stage 3 Masks (`near_part`, `near_material`, combinators): `test_material_masks.py`
- Stage 3 & 4 Vocabulary, Strict Validation & Test Fixtures: `test_material_library.py`
- Stage 3 & 4 Painted Surface Prep & Rejection Checks: `test_material_painted_surface.py`
- Stage 3 & 4 Per-Part Concept Check & Duplicate Rejection: `test_material_authoring_check.py`
- Stage 4 UV Seam Continuity (90° UV split): `test_material_seams.py`
- Stage 4 Linear Authorship & Quantization: `test_material_maps.py`
- Stage 5 glTF Extensions, Packing & Engine Export: `test_material_export.py`

---

## 2. Second Phase — Unique Marks & Lightmap UVs (Design Only)

Details no procedural layer or tiling swatch can express (specific runes, logos, dial typography, narrative emblems) and baked-lighting engine UVs belong to Phase 2 (design only, no code in this branch):

1. **Mesh-aligned unique marks (overpaint / decal pass)**: Render flat-lit orthographic or part-targeted views directly from the finished material-textured mesh (with depth, normal, and part-ID buffers), send those rendered views + mark brief to the user's image model in an edit pass locked to the mesh silhouette, extract only the painted mark delta, and project that decal layer back into UV space (with occlusion & grazing rejection) on top of `base_color`, `roughness`, `height`/normal, and optional `emission`.
2. **Lightmap UVs (`UV1` / `TEXCOORD_1`)**: Generate a strictly non-overlapping second UV channel (`UVMap_Lightmap`) with zero shared/mirrored islands, uniform texel area, and >= 4 px padding at 512×512 so Unreal Lightmass, Unity Progressive Lightmapper, and Godot LightmapGI bake indirect lighting without bleeding.
