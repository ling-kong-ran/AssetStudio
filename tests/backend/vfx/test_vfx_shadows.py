"""The lamp of an effect throws the shadows of the effect's own bodies. Needs Playwright Chromium and Node."""

import io

import numpy as np
from PIL import Image

from core_daemon.vfx import stage
from core_daemon.vfx.compile import compile_design

EYE, SIZE = np.array([0, 9, 1.0]), (480, 270)


def pixel(place):
    """Where a point of the ground is in the picture from EYE to the middle, column and row."""
    ahead = -EYE / np.linalg.norm(EYE)
    right = np.cross(ahead, [0, 1, 0])
    right /= np.linalg.norm(right)
    way = np.array([place[0], 0, place[1]]) - EYE
    half = np.tan(np.radians(stage.FOV / 2)) * (way @ ahead)
    return round(SIZE[0] / 2 + SIZE[1] / 2 * (way @ right) / half), round(SIZE[1] / 2 - SIZE[1] / 2 * (way @ np.cross(right, ahead)) / half)


def test_a_body_on_any_side_of_a_lamp_throws_one_shadow_behind_itself(page_browser):
    sides = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    common = dict(phase="on", marker=None, start=0, length=30)
    look = dict(blend="lit", color=[[0, "#808080"], [1, "#808080"]], colorBy="life", glow=0, opacity=1, mask=dict(type="full"), roughness=1, metallic=0)
    # A metre beside the lamp and half as high: the shadow falls two metres beside it.
    bodies = [dict(common, id=f"body{i}", name="body", kind="mesh", position=[x, 0.7, z], scale=0.5, look=look,
                   shape=dict(type="chunk", detail=1, rough=0, stretch=[1, 1, 1], taper=0)) for i, (x, z) in enumerate(sides)]
    lamp = dict(common, id="lamp", name="lamp", kind="light", position=[0, 1.4, 0], color=[[0, "#ffffff"], [1, "#ffffff"]], intensity=12, range=14,
                flicker=0, flickerRate=0, shadows=True)
    phase = dict(id="on", frames=30, loop=False, repeats=1, fade=0, travel=[0, 0, 0])
    design = dict(version=2, design=dict(radius=2, color="#ffffff", seed=1, phases=[phase], markers={}), layers=[*bodies, lamp])
    with stage.stage(effects=[stage.Effect(compile_design(design).pack())], eye=tuple(EYE), target=(0, 0, 0)) as shot:
        seen = np.asarray(Image.open(io.BytesIO(shot(10, *SIZE))).convert("L"), float)

    def ground(x, z):
        column, row = pixel((x, z))
        return seen[row - 2 : row + 3, column - 2 : column + 3].mean()

    def open_ground(away):
        return np.mean([ground(x * away / 2 ** 0.5, z * away / 2 ** 0.5) for x in (1, -1) for z in (1, -1)])

    behind = [ground(2 * x, 2 * z) / open_ground(2) for x, z in sides]
    # On the ground beside where the body itself is seen.
    under = [ground(1.05 * x + side * z, 1.05 * z + side * x) / open_ground(1.1) for x, z in sides for side in (0.33, -0.33)]
    assert max(behind) < 0.7 and min(under) > 0.85, (behind, under)


def test_a_body_around_a_lamp_keeps_its_light_in_however_large_the_effect_stands_there(page_browser):
    common = dict(phase="on", marker=None, start=0, length=30)
    look = dict(blend="lit", color=[[0, "#808080"], [1, "#808080"]], colorBy="life", glow=0, opacity=1, mask=dict(type="full"), roughness=1, metallic=0)
    lamp = dict(common, id="lamp", name="lamp", kind="light", position=[0, 1, 0], color=[[0, "#ffffff"], [1, "#ffffff"]], intensity=12, range=14,
                flicker=0, flickerRate=0, shadows=True)
    body = dict(common, id="body", name="body", kind="mesh", position=[0, 1, 0], scale=0.2, look=look, shape=dict(type="chunk", detail=1, rough=0, stretch=[1, 1, 1], taper=0))
    phase = dict(id="on", frames=30, loop=False, repeats=1, fade=0, travel=[0, 0, 0])

    def ground(layers, scale, intensity=1.0):
        """How bright the ground beside the lamp is, where the light of the smaller one is as strong."""
        design = dict(version=2, design=dict(radius=2, color="#ffffff", seed=1, phases=[phase], markers={}), layers=layers)
        with stage.stage(effects=[stage.Effect(compile_design(design).pack(), {"scale": scale, "intensity": intensity * scale ** 2})], eye=tuple(EYE), target=(0, 0, 0)) as shot:
            seen = np.asarray(Image.open(io.BytesIO(shot(10, *SIZE))).convert("L"), float)
        column, row = pixel((1.5 * scale, 0))
        return seen[row - 1 : row + 2, column - 1 : column + 2].mean()

    for scale in (1, 0.2):
        dark, free, kept = ground([lamp], scale, 0), ground([lamp], scale), ground([body, lamp], scale)
        assert free - dark > 20 and kept - dark < 0.15 * (free - dark), (scale, dark, free, kept)
