"""Directional preview estimation must be independent of colour and acceptance."""

from types import SimpleNamespace

import numpy as np
import pytest

from core_daemon.workflow.model3d import studio_light as sl


def _hemisphere():
    az, el = np.radians(np.meshgrid(np.arange(-65, 75, 15), [-20, 5, 25, 45, 65])).reshape(2, -1)
    normals = np.stack((np.sin(az)*np.cos(el), np.sin(el), np.cos(az)*np.cos(el)), axis=1)
    return np.repeat(normals, 25, axis=0)


def test_held_out_materials_recover_the_same_direction_under_different_albedos():
    normal = _hemisphere()
    target = np.array([-.55, .62, .56])
    target /= np.linalg.norm(target)
    direction = np.maximum(0, normal @ target)
    rgb = np.concatenate([np.exp(direction[:, None] * strength) * color for color, strength in
                         [([73, 70, 75], .5), ([35, 51, 84], .4), ([112, 94, 74], .35)]])
    hint = sl.fit(np.tile(normal, (3, 1)), rgb, np.repeat(np.arange(3), len(normal)))
    assert hint and hint["support"] == 3 and hint["heldOut"] > .6
    assert target @ hint["directionYUp"] > .97


def test_differing_paints_and_one_specular_material_cannot_pick_a_key():
    normal = _hemisphere()
    light = np.maximum(0, normal[:, 0])
    a = np.full(normal.shape, 48)
    b = np.full(normal.shape, 157)
    assert sl.fit(np.vstack([normal, normal]), np.vstack([a, b]), np.repeat([0, 1], len(a))) is None
    b = np.exp(light[:, None] * .45) * [85, 100, 64]
    assert sl.fit(np.vstack([normal, normal]), np.vstack([a, b]), np.repeat([0, 1], len(a))) is None
    assert sl.fit(normal[:500], b[:500], np.zeros(500, int)) is None


@pytest.mark.parametrize("flags", [{"ambiguous": True}, {"roll": 6}, {"image": None}])
def test_uncertain_projection_returns_original_rig(flags):
    camera = {"image": {"scale": 1}, "target": [0, 0, 0], **flags}
    assert sl.estimate(SimpleNamespace(), None, camera) is None


def test_emissive_and_transmitting_surfaces_do_not_vote(monkeypatch):
    size = 32, 32
    count = 256
    ref = SimpleNamespace(size=size, mask=np.ones(size, bool), rgb=np.full((*size, 3), 90))
    hit = {"primID": np.repeat(np.arange(4), count), "Ng": np.tile([0., 0., 1.], (count * 4, 1))}
    tree = SimpleNamespace(hit=lambda origin, directions: hit)
    materials = [(0, {"emissiveFactor": [1, 0, 0]}), (1, {"extensions": {"KHR_materials_transmission": {}}}),
                 (2, {"alphaMode": "BLEND"}), (3, {"pbrMetallicRoughness": {"metallicFactor": 0.1}})]
    inspector = SimpleNamespace(_tree=tree, anchor=np.zeros(3), offsets=np.arange(5), materials=materials)
    monkeypatch.setattr(sl.rf.Reference, "load", lambda *a: ref)
    monkeypatch.setattr(sl.rf, "camera_values", lambda c: [0, 0, 1, 1, .5, .5])
    monkeypatch.setattr(sl, "fit", lambda n, rgb, label: len(n))
    assert sl.estimate(inspector, None, {"target": [0, 0, 0], "image": {"scale": 1}}) == count
