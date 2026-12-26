"""Front-most surface observations in a calibrated camera, including reflected placements."""

import json

import numpy as np
from PIL import Image

from core_daemon.workflow.model3d.surface_evidence import observe

CAMERA = {"target": [0, 0, 0], "azimuthDeg": 0., "elevationDeg": 0., "distance": 6.,
          "image": {"aspect": [256, 256], "scale": .3, "offset": [.5, .5]}}
PLATE = {"id": "panel", "sizeYUp": [2., 2., .25], "centerYUp": [0., 0., 0.], "imageBox": [.1,.1,.9,.9]}


def sample(placements, camera=CAMERA, hidden=False):
    rgb = np.full((256, 256, 3), 115, np.uint8)
    rgb[97:107, 141:185] = [234, 139, 19]
    foreground = np.ones((256, 256), bool)
    if hidden:
        foreground[97:107, 141:185] = False
    return observe(Image.fromarray(rgb), foreground, camera, placements, lambda: None)


def test_reference_accents_follow_the_visible_placement_and_its_local_mirror():
    rear = {**PLATE, "id": "back", "centerYUp": [0., 0., -.5]}
    for sign in (-1, 1):
        result = sample([rear, {**PLATE, "mirrorX": sign == -1}])
        assert set(result) == {"panel"}
        face = result["panel"]["+Z"]
        assert face[:3] == ["737373", 115, 115]
        color, x, y, z, sx, sy, sz = face[3]
        assert color == "ea8b13" and x * sign > 10 and y > 5 and z == 50
        assert sx > sy > 0 and sz == 0
        json.dumps(result, allow_nan=False)


def test_unreliable_views_masked_pixels_and_hidden_placements_are_not_assigned():
    assert len(sample([PLATE], hidden=True)["panel"]["+Z"]) == 3
    assert not sample([{**PLATE, "imageBox": None}])
    assert not sample([PLATE], {**CAMERA, "ambiguous": True})
    reverse = {**CAMERA, "azimuthDeg": 180.}
    assert not sample([PLATE], {**CAMERA, "ambiguous": True, "candidates": [CAMERA, reverse]})
    same = {**CAMERA, "azimuthDeg": .5}
    assert sample([PLATE], {**CAMERA, "ambiguous": True, "candidates": [CAMERA, same]})
