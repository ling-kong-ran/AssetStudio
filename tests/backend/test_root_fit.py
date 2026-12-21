"""Local alignment preserves the free tip and never repurposes a joint as a static insert."""

from types import SimpleNamespace

import numpy as np
import pytest

from core_daemon.component_assembly import placement_rotation
from core_daemon.workflow.model3d import root_fit

POSE = {
    "id": "stem",
    "sizeYUp": [.18, 1.25, .19],
    "centerYUp": [.5, .86, .2],
    "rotationYDeg": 33.,
    "rotationXDeg": -8.,
    "rotationZDeg": 13.,
    "imageBox": [10, 10, 40, 80],
}


@pytest.mark.parametrize("mirror", [False, True])
def test_pose_is_a_rigid_reorientation_with_one_length_change(mirror):
    p = {**POSE, "mirrorX": mirror}

    def landmarks(row):
        scale = np.asarray(row["sizeYUp"]) * [-1 if row["mirrorX"] else 1, 1, 1]
        xyz = np.asarray([[0., .5, 0.], [0., -.5, 0.], [.5, 0., .5], [-.5, .5, 0.]])
        return row["centerYUp"] + (xyz * scale) @ placement_rotation(row).T

    before = landmarks(p)
    candidates = list(root_fit.variants(p))
    assert candidates
    for revised, affine in candidates[::34]:
        after = landmarks(revised)
        np.testing.assert_allclose(after, before @ affine[:, :3].T + affine[:, 3], atol=1.e-9)
        np.testing.assert_allclose(after[0], before[0], atol=1.e-9)
        assert abs(after[1, 1] - before[1, 1]) < 1.e-9
        assert 0. < np.linalg.norm(after[1] - before[1]) <= .19 * p["sizeYUp"][1] + 1.e-9
        assert np.linalg.det(affine[:, :3]) > 0
        assert revised["imageBox"] == p["imageBox"]


@pytest.mark.parametrize("overrides", [
    {"sizeYUp": [.4, .5, .6]},
    {"rotationXDeg": 0., "rotationZDeg": 0.},
    {"rotationXDeg": -81.},
])
def test_short_upright_or_horizontal_members_are_ineligible(overrides):
    assert not list(root_fit.variants({**POSE, **overrides}))


@pytest.mark.parametrize("role", ["bearing", "pivot", "joint", "host", "explicit_mount", "unseen", "span"])
def test_locked_members_never_enter_the_solver(role):
    p = dict(POSE)
    bodies = {key: SimpleNamespace(lo=np.zeros(3), hi=np.ones(3)) for key in ("stem", "floor", "other")}
    components = {k: {"placements": [{"id": k}]} for k in bodies}
    components["stem"] = {"placements": [p], "embedIn": ["floor"]}
    pair = ["stem", "other"]
    report = {
        "interfaceChecks": [{"contactRequired": role == "bearing", "nodes": pair}],
        "sendBacks": [{"nodes": pair, "measured": {"penetrationPct": 25.}}],
        "joints": {"joints": [{"name": "stem", "parent": "floor"}] if role == "joint" else []},
    }
    if role == "host":
        components["other"]["embedIn"] = ["stem"]
    elif role == "explicit_mount":
        components["stem"]["mountOn"] = ["floor"]
    elif role == "pivot":
        p["pivotYUp"] = [0., 0., 0.]
    elif role == "span":
        p["spanSeat"] = "floor"
    elif role == "unseen":
        del p["imageBox"]
    assert root_fit.propose({"components": components}, report, bodies, lambda: None) == {}


def test_a_missing_calibrated_camera_cannot_authorize_an_edit():
    report = {"sendBacks": [{"measured": {"penetrationPct": 25.}}]}
    camera = {"target": [0, 0, 0], "ambiguous": True}
    assert root_fit.repair({"camera": camera}, report, None) == {}
