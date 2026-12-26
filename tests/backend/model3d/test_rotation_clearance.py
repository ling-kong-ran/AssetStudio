from types import SimpleNamespace

import manifold3d as md
import numpy as np
import pytest

from core_daemon.mesh_clearance import _Part, measure
from core_daemon.rotation_clearance import axes_for, regression, sample
from core_daemon.store import Problem


def _block(shape):
    mesh = shape.to_mesh64()
    return SimpleNamespace(points=mesh.vert_properties[:, :3], indices=mesh.tri_verts)


def _setup(z=0.0):
    pivot = [3.0, -2.0, 4.0]
    bar = md.Manifold.cube((4, 0.25, 0.2), True).translate(pivot)
    bearing = md.Manifold.cylinder(
        0.8, 0.08, circular_segments=36, center=True
    ).translate(pivot)
    post = md.Manifold.cube((0.2, 0.3, 0.2), True).translate((3.0, -0.5, 4.0 + z))
    scene = [(_block(s), None) for s in (bar, bearing, post)]
    return scene, ["Bar", "Center", "Stop"], {"Bar": pivot}


def test_rotation_uses_world_pivot_and_checks_rest_clear_neighbors():
    scene, names, pivots = _setup()
    args = (scene, names)
    out = measure(*args, spin_axes={"Bar": "Z"}, pivots=pivots)
    check = out["rotation"]
    assert check["status"] == "ready" and check["tested"] == check["total"] == 2
    assert not any(set(link) == {"Bar", "Stop"} for link in out["contacts"])
    motion = {p["nodes"][1]: p for p in check["pairs"]}
    assert motion["Center"]["kind"] == "persistent"
    assert motion["Stop"]["kind"] == "new"
    assert motion["Stop"]["restPct"] == 0 and motion["Stop"]["peakDegrees"] == 90
    safe = measure(_setup(2.0)[0], names, spin_axes={"Bar": "Z"}, pivots=pivots)[
        "rotation"
    ]
    assert regression(safe, check) == "new_rotation_intersection"
    assert regression(check, safe) is None
    assert "rotation" not in measure(*args)


def test_rotation_open_solid_timeout_and_invalid_axes_never_pass():
    scene, names, pivots = _setup()
    scene[0][0].indices = np.asarray(scene[0][0].indices)[:-1]
    parts = {n: _Part([p]) for n, (p, _) in zip(names, scene, strict=True)}
    axes = axes_for({"Bar": "Z"}, names)
    result = sample(parts, pivots, axes)
    assert result["status"] == "partial" and result["unknown"] == [["Bar"]]
    assert sample(parts, pivots, axes, seconds=0)["reason"] == "TimeoutError"
    assert regression(result, result) == "rotation_check_incomplete"
    for bad in [[], None, {"Missing": "X"}, {"Bar": "A"}, {"Bar": True}]:
        with pytest.raises(Problem):
            axes_for(bad, names)
