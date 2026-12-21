"""Contract shared by the renderer and baked engine exports."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest


FLOW = Path(__file__).resolve().parents[2] / "public/vfx/flow"


@pytest.mark.parametrize(
    "shape",
    "flame coil bolt mist beam comet wave ice blade flare crack streak".split(),
)
def test_flow_flipbook(shape):
    with Image.open(FLOW / f"{shape}.png") as atlas:
        assert atlas.mode == "LA"
        assert atlas.size == (1024, 1024)
        field = np.asarray(atlas, dtype=np.float32) / 255

    tiles = (
        field.reshape(4, 256, 4, 256, 2)
        .swapaxes(1, 2)
        .reshape(16, 256, 256, 2)
    )
    heat, alpha = tiles[..., 0], tiles[..., 1]
    # Sampling a corner with bilinear filtering may touch the adjacent cell.
    assert not alpha[:, [0, -1], :].any()
    assert not alpha[:, :, [0, -1]].any()
    assert (alpha.max(axis=(1, 2)) > 0.5).all()
    assert heat[alpha > 0.3].std() > 0.07

    # Check visible motion, including the 15 -> 0 seam, independently of RGB
    # data in transparent texels. A reordered or duplicated tile breaks this.
    energy = alpha * (0.5 + heat * 0.5)
    delta = np.abs(energy - np.roll(energy, 1, axis=0)).mean(axis=(1, 2))
    assert delta.min() > 0.003
    assert delta[0] < 1.8 * np.median(delta)
