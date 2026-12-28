"""A new viewpoint needs evidence from the same immutable mesh and the full reference."""
from copy import deepcopy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from core_daemon.workflow.model3d import assemble, blockout, mesh_camera as mc, reference_fit as rf
from core_daemon.workflow.types import Cancelled


def _model(tmp_path):
    pytest.importorskip("embreex")
    path = blockout.boxes_glb([
        dict(id="base", centerYUp=[0, .25, 0], sizeYUp=[2.4, .5, 1.]),
        dict(id="panel", centerYUp=[.5, 1.1, .2], sizeYUp=[.8, 1.2, .38]),
        dict(id="arm", centerYUp=[-.26, .95, .2], sizeYUp=[1., .2, .3]),
    ], tmp_path / "mesh.glb")
    camera = dict(target=[0, .8, 0], azimuthDeg=27., elevationDeg=21., distance=8.,
                  image=dict(scale=.267, offset=[.49, .48], aspect=[320, 234]))
    geo = rf.Triangles.load(path)
    geo.materials = [{"extras": {"studioTile": {"parameters": [s, .3, 0., {}, 0., 1., .5]}}}
                     for s in ("355677", "ffdf98", "66b1d2")]
    geo.slots = geo.nodes.copy()
    ids, _ = geo.trace(camera["target"], rf.camera_values(camera), (320, 234))
    swatches = np.array([[53, 86, 119], [255, 223, 152], [102, 177, 210]], np.uint8)
    rgb = swatches[geo.slots[ids]]
    rgb[ids < 0] = 255
    ref = rf.Reference(rgb, ids >= 0, 320)
    return path, geo, ref, camera


def test_texture_structure_and_full_mesh_verify_a_better_pose(tmp_path):
    _, geo, ref, truth = _model(tmp_path)
    camera = deepcopy(truth)
    camera["image"]["offset"] = np.add(truth["image"]["offset"], (.052, -.04)).tolist()
    camera["azimuthDeg"] += 4.
    initial = deepcopy(camera)
    vertices = geo.triangles.copy()
    pose, evidence = mc.refine(geo, camera, ref, lambda: None)
    assert pose["meshIoU"] > .93 and pose["target"] == camera["target"]
    assert evidence["after"]["clipped"] == 0 and evidence["before"]["iou"] < evidence["after"]["iou"]
    assert evidence["colorAfter"] >= evidence["colorBefore"]
    assert evidence["interiorAfter"] >= evidence["interiorBefore"]
    assert camera == initial and np.array_equal(geo.triangles, vertices)
    assert mc.refine(geo, truth, ref, lambda: None) is None


def test_missing_swatches_and_solid_drawings_fall_back_to_shape(tmp_path):
    _, geo, ref, camera = _model(tmp_path)
    ref.rgb[:] = 0
    camera["image"]["offset"] = [.44, .47]
    assert mc.Search(geo, camera, ref, lambda: None).reference is None
    geo.materials[0]["extras"]["studioTile"]["parameters"][0] = "cc"
    assert mc._palette(geo) is None
    geo.slots[0] = -1
    assert mc._palette(geo) is None
    geo.materials = None
    pose, evidence = mc.refine(geo, camera, ref, lambda: None)
    assert evidence["colorAfter"] is None and pose["meshIoU"] > .96


def test_ambiguous_input_with_incompatible_axes_and_cancel(tmp_path):
    _, geo, ref, camera = _model(tmp_path)
    view = dict(camera, ambiguous=True, candidates=[camera, dict(camera, azimuthDeg=208)])
    assert mc.refine(geo, view, ref, lambda: None) is None
    assert mc.refine(geo, dict(camera, distance=0.), ref, lambda: None) is None
    assert mc.refine(geo, dict(camera, elevationDeg=float("nan")), ref, lambda: None) is None

    def cancel():
        raise Cancelled()

    with pytest.raises(Cancelled):
        mc.refine(geo, camera, ref, cancel)


@pytest.mark.parametrize("source", ["concept", "text"])
def test_camera_after_verified_mesh_keeps_prior_edits_and_history(tmp_path, monkeypatch, source):
    path, _, ref, camera = _model(tmp_path)
    ctx = SimpleNamespace(unattended=lambda: True, check_cancelled=lambda: None)
    state = dict(modulePlan={"id": "m"}, inputKind=source, conceptPath="dummy.png",
                 blockout={"layout": {"selected": "solver"}}, assembly={"procedural": True, "glbPath": "old"})
    camera["image"]["offset"] = [.44, .47]
    delta = dict(interfaces={"ok": True, "clearanceStatus": "ready", "alignment": {"verified": True}},
                 assembly={"procedural": True, "glbPath": str(path)}, history=[{"node": "iface", "moves": {}}],
                 camera=camera, components={"changed": {}})
    monkeypatch.setattr(rf.Reference, "load", lambda *a: ref)
    monkeypatch.setattr(assemble, "run_edits", lambda c: [])
    out = assemble._refine_camera(state, delta, ctx)
    assert out["history"][0] == delta["history"][0] and "meshCamera" in out["history"][1]
    assert out["assembly"] == delta["assembly"] and out["components"] == delta["components"]
    assert out["interfaces"]["alignment"] == delta["interfaces"]["alignment"]
    assert out["camera"]["meshIoU"] > .96
    with monkeypatch.context() as gone:
        gone.setitem(sys.modules, "embreex.mesh_construction", None)
        with pytest.raises(ImportError, match="embreex"):
            assemble._refine_camera(state, delta, ctx)
    assert assemble._refine_camera(dict(state, reviewRound=1), delta, ctx) is delta
    assert assemble._refine_camera(dict(state, blockout={}), delta, ctx) is delta
    monkeypatch.setattr(assemble, "run_edits", lambda c: [{"tool": "place"}])
    assert assemble._refine_camera(state, delta, ctx) is delta
