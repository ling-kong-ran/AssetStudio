"""Scalar-grid contract between the offline solver and the volume renderer."""

import numpy as np
import pytest
from PIL import Image

from scripts import build_vfx_volume as bake


def test_pressure_projection():
    velocity = np.random.default_rng(326).standard_normal((3, 24, 26, 24), dtype="f")
    expansion = np.zeros_like(velocity[0])
    expansion[9:13, 12:16, 8:11] = 0.5
    bake.project(velocity, expansion, bake.pressure_kernel(expansion.shape))
    div = sum(v - np.roll(v, 1, i) for i, v in enumerate(velocity))
    interior = np.s_[1:-1, 1:-1, 1:-1]
    np.testing.assert_allclose(div[interior], expansion[interior], atol=1e-5)


@pytest.mark.parametrize("kind, height", [("rise", 96), ("blast", 64)])
def test_volume_grid(kind, height):
    with Image.open(bake.OUT / f"{kind}.png") as image:
        assert image.mode == "RGB"
        assert image.size == (4096, 32 * height)
        volume = np.asarray(image).reshape(32, height, 64, 64, 3)
    # All six faces must fade to zero. Hardware clamping cannot supply a
    # transparent border for detail samples displaced outside the domain.
    for axis in (1, 2, 3):
        assert not volume.take([0, -1], axis=axis).any()
    heat, soot, light = np.moveaxis(volume, -1, 0)
    assert light[soot > 50].std() > 25
    assert np.all(np.count_nonzero(soot.sum(axis=(1, 3)), axis=1) > 16)
    assert np.all(np.count_nonzero(soot.sum(axis=(1, 2)), axis=1) > 16)

    def vertical_center(field):
        rows = field.sum(axis=(2, 3))
        return (rows @ np.arange(height)) / rows.sum(axis=1)

    if kind == "rise":
        # Heat is consumed as the products of combustion rise. The final
        # frame to first frame interval should look like any other interval.
        assert np.all(vertical_center(soot) > vertical_center(heat) + 8)
        for channel in (heat, soot):
            field = channel.astype(np.int16)
            step = np.abs(field - np.roll(field, 1, axis=0)).mean(axis=(1, 2, 3))
            assert step.min() > 0.5
            assert step[0] < np.median(step) * 1.4
    else:
        assert heat[7].sum() > heat[0].sum() * 2
        assert heat[-1].sum() < heat[7].sum() * 0.05
        assert soot[-1].sum() > soot[0].sum()
        assert vertical_center(soot)[-1] > vertical_center(soot)[0] + 10
