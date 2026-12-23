# Reference: Sound Classes (`core_daemon/sfx_classes.py`)

Weights accepted by all classes: `"light"`, `"medium"` (default), `"heavy"`.
Mastered true-peak ceiling: `<= -0.9 dBTP`. Loudness targets are max momentary LUFS for one-shots and integrated LUFS for loops.

| `sound_class` | Length (s) | Loudness (LUFS) | Mono | Reverb | Loop | Valid `material` values |
|---|---:|---:|:---:|:---:|:---:|---|
| `footstep` | `0.03–0.30` | `-24.0` | Yes | No | No | `stone`, `grass`, `wood`, `metal`, `snow`, `carpet`, `water`, `dirt` |
| `swing` | `0.08–1.00` | `-17.0` | No | No | No | `blade`, `blunt`, `cloth` |
| `impact` | `0.05–1.50` | `-16.0` | Yes | No | No | `flesh`, `metal`, `wood`, `stone`, `soft` |
| `shot` | `0.15–2.50` | `-19.0` | No | Yes | No | `pistol`, `rifle`, `shotgun`, `laser` |
| `explosion` | `0.20–4.00` | `-14.0` | No | Yes | No | *(none)* |
| `cast` | `0.25–3.00` | `-15.0` | No | Yes | No | `fire`, `ice`, `lightning`, `arcane`, `holy` |
| `charge` | `0.30–3.00` | `-13.0` | No | Yes | No | `energy`, `arcane` |
| `land` | `0.05–0.80` | `-18.0` | Yes | No | No | `stone`, `grass`, `wood`, `metal`, `dirt` |
| `roll` | `0.15–1.20` | `-22.0` | Yes | No | No | `cloth`, `leather`, `stone`, `grass` |
| `shatter` | `0.10–2.00` | `-18.0` | No | No | No | `glass`, `ice`, `wood`, `stone` |
| `mechanism` | `0.03–1.20` | `-21.0` | Yes | No | No | `metal`, `wood` |
| `ui_click` | `0.01–0.15` | `-24.0` | Yes | No | No | *(none)* |
| `pickup` | `0.08–1.00` | `-21.0` | No | Yes | No | `coin`, `gem`, `item` |
| `ambience` | `2.0–60.0` | `-25.0` | No | Yes | Yes | `dungeon`, `fire`, `wind`, `rain` |

## Categories for `import_audio` / `list_library`
- `sfx` (default), `ambient`, `voice`.
- One-shots marked `Mono: Yes` fold to mono by default so game engines can spatialize them cleanly in 3D.
