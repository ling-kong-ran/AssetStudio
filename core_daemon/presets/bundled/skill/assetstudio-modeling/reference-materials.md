# Reference: Material Authoring Vocabulary (`core_daemon/data/materials.json`)

Product code ships **zero** ready-made material stacks. Every part's entry in `params.materials` must be:
```json
{
  "PartName": {
    "layers": [ { "type": "...", "mask": {...}, "opacity": 1.0, "blend": "normal", ... } ],
    "tags": ["optional_proximity_tag"],
    "intended_difference": "optional user-visible explanation if intentionally differing from crop"
  }
}
```
An optional per-part `seed` controls the procedural field. Passing `stack`, `material`, `preset`, or wildcard `"*"` is rejected. Omitting any required parameter raises a `ValueError` naming that parameter.

## Layer types — every parameter is required

Common required fields on **every** layer: `type`, `mask`, `opacity` (`0..1`), `blend` (`normal|multiply|screen|add|overlay`).

| `type` | Required type-specific parameters |
|---|---|
| `base` | `color`, `roughness`, `metallic`, `height_strength` |
| `noise` | `color`, `secondary_color`, `variation`, `scale`, `octaves`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `brush` | `color`, `secondary_color`, `variation`, `scale`, `direction`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `grain` | `color`, `secondary_color`, `variation`, `scale`, `ring_freq` (`0`=brushed, `>0`=wood), `anisotropy`, `direction`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `planks` | `color`, `secondary_color`, `variation`, `plank_width`, `plank_length`, `grain_scale`, `seam_width`, `direction`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `weave` | `color`, `secondary_color`, `variation`, `thread_freq`, `direction`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `stripes` | `color`, `secondary_color`, `variation`, `stripe_width`, `duty`, `direction` (named frame direction or angle in degrees), `weave_freq`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `panels` | `color`, `secondary_color`, `variation`, `panel_size`, `seam_width`, `rivet_spacing`, `rivet_radius`, `sub_split`, `vent_chance`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `trim` | `color`, `variation`, `direction`, `band` (`[lo, hi]`), `border_dark`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `wear` | `color`, `variation`, `scale`, `scratch_anisotropy`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `dirt` | `color`, `variation`, `scale`, `octaves`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `cracks` | `color`, `secondary_color`, `variation`, `scale`, `crack_width`, `warp`, `mode` (`cracks|facets|veins`), `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `masonry` | `color`, `secondary_color`, `variation`, `brick_width`, `brick_height`, `mortar_width`, `direction`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `pebble` | `color`, `secondary_color`, `variation`, `scale`, `roughness`, `roughness_variation`, `metallic`, `height_strength` |
| `emission` | `color`, `strength`, `pattern_mode` (`solid|screen_grid|bezel`), `grid_scale`, `scanlines`, `roughness`, `metallic`, `height_strength` |
| `transmission` | `color`, `transmission`, `ior`, `thickness_scale`, `attenuation_color`, `attenuation_distance`, `roughness`, `metallic`, `height_strength` |
| `painted_surface` | `image_path`, `real_world_size_m`, `direction`, `height_strength`, `roughness_min`, `roughness_max`, `metallic` |

**`direction` syntax** (required on every directional layer, in the part's own frame — never arbitrary PCA): `"along_up"` (`"along up"` / `"vertical"`), `"along_horizontal"` (`"horizontal"`), `"along_depth"`, `"along_long_axis"` (`"along the long axis"`), `"along_short_axis"`, a numeric angle in degrees (`0` = horizontal, `90` = vertical, matching `structure.dominantDirectionDeg`), or a non-zero 3D vector `[dx, dy, dz]`.

## Mask sources (14) & combinators (6)

- **Sources**: `all`, `curvature_convex` (`low`, `high`), `curvature_concave` (`low`, `high`), `ao` (`low`, `high`, opt `raw`), `thickness` (`low`, `high`), `normal_up` (`low`, `high`), `normal_dir` (`dir`, `low`, `high`), `height_gradient` (`low`, `high`, opt `space`, `axis`), `noise_3d` (`scale`, `octaves`, `low`, `high`), `cells_3d` (`scale`, `mode`, `low`, `high`), `part_id` (`parts` or `id`), `edge_band` (`axis`, `feather`, `band` or `from_edge`), `near_part` (`parts`, `low`, `high`), `near_material` (`tag`, `low`, `high`). Any source accepts optional `"invert": true`.
- **Combinators**: `{"op": "and"|"or", "masks": [...]}`, `{"op": "invert", "mask": {...}}`, `{"op": "subtract", "a": {...}, "b": {...}}`, `{"op": "remap", "mask": {...}, "in_low": 0, "in_high": 1, "out_low": 0.2, "out_high": 0.8}`, `{"op": "smoothstep", "mask": {...}, "low": 0.2, "high": 0.8}`.
