"""What can be counted on a picture. A model that looks at pictures judges poorly how large, how bright and where
something is; these numbers say it. They hold for any picture: nothing here knows what it shows."""

from __future__ import annotations

import numpy as np
from PIL import Image

LEVELS = {"white": 0.8, "bright": 0.45}  # brightness on the screen, 1 is white
EDGE = 2  # percent of the pixels on every side that do not count for the extent: single sparks reach far
WIDE = 320
LUMA = np.array((0.2126, 0.7152, 0.0722))

HELP = (
    "`measured` was counted on the pictures; for size, place, brightness and colour trust it more than your eye. With a `view` it is of `view.part`, without one of the whole picture. `mean` is the "
    "brightness of the whole picture from 0 to 1 and `colour` its mean colour. `white` are the pixels brighter than 0.8, `bright` "
    "those brighter than 0.45: `share` of the picture, mean `colour`, and where they lie as [from, to] from the middle of the picture, "
    "`across` to the right and `up` upwards, in widths of the picture. Times `view.width` that "
    "is metres at the effect; what stands upright looks shorter by the cosine of the angle the camera looks down.")


def hex_of(colour) -> str:
    return "#" + "".join(f"{round(float(c)):02x}" for c in colour)


def picture(image: Image.Image) -> dict:
    small = image.convert("RGB")
    small.thumbnail((WIDE, WIDE))
    pixels = np.asarray(small, float)
    high, wide = pixels.shape[:2]
    luma = pixels @ LUMA / 255
    out = {"mean": round(float(luma.mean()), 3), "colour": hex_of(pixels.mean((0, 1)))}
    for name, level in LEVELS.items():
        y, x = np.nonzero(luma > level)
        if len(x) < 4:
            out[name] = None
            continue
        across, up = ((x + 0.5) / wide - 0.5), (high / 2 - y - 0.5) / wide
        out[name] = {"share": round(len(x) / luma.size, 3), "colour": hex_of(pixels[y, x].mean(0)),
                     **{key: [round(float(v), 2) for v in np.percentile(at, (EDGE, 100 - EDGE))] for key, at in (("across", across), ("up", up))}}
    return out
