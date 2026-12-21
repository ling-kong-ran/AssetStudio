# Director stage assets

Assets of the director's stage presets (`src/stageEnvironments.ts`, `src/stage/`). Each folder is loaded only
when its stage is picked.

| Folder | Contents | Source |
|---|---|---|
| `studio/` | `thumb.jpg` | render of the neutral studio (no external source) |
| `saltlake/` | `sky.jpg`, `lighting.json`, `thumb.jpg` | sky: Poly Haven HDRI, see below |
| `aurora/` | `thumb.jpg` | procedural (shaders in `src/stage/aurora.ts`) |
| `lava/` | `thumb.jpg` | procedural (`src/stage/lava.ts`) |
| `starport/` | `thumb.jpg` | procedural (`src/stage/starport.ts`) |
| `sanctum/` | `thumb.jpg` | procedural (`src/stage/sanctum.ts`) |

## Third-party source

**镜面盐湖 sky** (`saltlake/sky.jpg`, `saltlake/lighting.json`): *Drackenstein Quarry (Pure Sky)*,
https://polyhaven.com/a/drackenstein_quarry_puresky, by Andreas Mischok (original) and Jarod Guest (sky edits),
Poly Haven, CC0 1.0. Used from the 8K HDR.

Poly Haven assets are released under CC0 1.0 (public domain, no attribution required; credited here anyway):
https://polyhaven.com/license

## Reproducing

`sky.jpg` and `lighting.json` are produced from the Poly Haven original by

```
.venv/bin/python bridges/fetch_stage_environments.py saltlake
```

which downloads the HDRI (cached in `.cache/polyhaven_hdri/`), turns it so the sun sits where the director
cameras look, measures the sun (direction, colour, irradiance) and packs the upper hemisphere into an 8-bit JPEG
whose channels store the radiance logarithmically (`ln(1 + x) / ln(1 + 4096)`, x relative to the sky median), so
the stage decodes it back to HDR with even precision over 12 stops.

`thumb.jpg` files are 320x180 renders of each stage without assets, from the director camera presets.
