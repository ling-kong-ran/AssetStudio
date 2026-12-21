"""Original placement recovery requires both mesh evidence and a fresh physical check."""
from copy import deepcopy

import numpy as np
import pytest

from core_daemon import component_assembly
from core_daemon.store import Store
from core_daemon.workflow.model3d import assemble, blockout, layout_fit, layout_recheck as lr, reference_fit as rf
from _workflow_model3d_helpers import FakeCtx


def _layout(tmp_path):
    pytest.importorskip("embreex")
    original, built = {}, {}
    for key, center, size in [
        ("support", [0., .20, 0.], [2., .40, .75]),
        ("stem", [.29, 1., 0.], [.48, 1.2, .48]),
    ]:
        pose = dict(id=key, centerYUp=center, sizeYUp=size)
        original[key] = dict(id=key, placements=[pose], embedIn=[])
        prototype = blockout.boxes_glb([pose], tmp_path / (key + ".glb"))
        built[key] = {"glbPath": str(prototype)}
    original["stem"]["mountOn"] = ["support"]
    fitted = deepcopy(original)
    fitted["stem"]["placements"][0]["centerYUp"][0] = .52
    camera = dict(azimuthDeg=20., elevationDeg=21., target=[0., .8, 0.], distance=7.,
                  image={"scale": .32, "offset": [.5, .5], "aspect": [256, 256]})
    alt = dict(original=layout_fit.snapshot(deepcopy(original)),
               expected=layout_fit.snapshot(deepcopy(fitted)), camera=camera)
    state = dict(components=fitted, order=list(fitted), targetLength=2., built=built,
                 modulePlan={"titles": {"rig": "test"}}, camera=camera,
                 blockout={"layout": {"alternative": alt}})
    items, owners, _ = assemble.assembly_items(state)
    out = tmp_path / "initial.glb"
    component_assembly.assemble_components(items, out, authoring=True)
    g = rf.Triangles.load(out)
    state["assembly"] = dict(glbPath=str(out), owners=owners, procedural=True)
    trial = lr._pose(g, fitted, original)
    ids, _ = trial.trace(camera["target"], rf.camera_values(camera), (256, 256))
    ref = rf.Reference(np.zeros((256, 256, 3), np.uint8), ids >= 0, 256)
    return state, g, ref, original


def test_verify_original_layout_against_real_surfaces(tmp_path):
    state, g, ref, original = _layout(tmp_path)
    x = state["camera"]
    result = lr.choose(g, state["components"], x, original, x, ref, lambda: None)
    assert result is not None
    trial, pose, before, inside = result
    metrics = lr._acceptable(before, inside, trial, pose, ref)
    assert metrics["iou"] > .995 and not metrics["clipped"]
    assert lr.choose(trial, original, x, state["components"], x, ref, lambda: None) is None
    assert lr.choose(g, state["components"], x, original, dict(x, azimuthDeg=200), ref, lambda: None) is None


def test_recheck_rebuilds_and_keeps_state_immutable(tmp_path):
    state, g, ref, original = _layout(tmp_path)
    ctx = FakeCtx(Store(tmp_path / "archive"))
    ctx.node_id = "iface"
    delta = {"interfaces": {"ok": True, "joints": {"joints": []}, "clearanceStatus": "ready"}}
    updated = lr.recover(state, delta, g, ref, ctx)
    assert updated["interfaces"]["ok"] and updated["interfaces"]["clearanceStatus"] == "ready"
    assert updated["interfaces"]["layoutComparison"]["after"]["iou"] > .995
    assert updated["assembly"]["glbPath"] != state["assembly"]["glbPath"]
    assert updated["components"]["stem"]["placements"][0]["centerYUp"][0] == pytest.approx(.29)
    assert state["components"]["stem"]["placements"][0]["centerYUp"][0] == .52
    assert lr.recover({**state, "reviewRound": 1}, delta, g, ref, ctx) is None
    assert lr.recover({**state, "planFeedback": "corrected"}, delta, g, ref, ctx) is None
    state["components"]["stem"]["placements"][0]["rotationYDeg"] = -5.
    assert lr.recover(state, delta, g, ref, ctx) is None


def test_layout_cannot_move_a_bearing_or_its_support(tmp_path):
    state, _, _, _ = _layout(tmp_path)
    state["components"]["stem"]["joint"] = {"parent": "support", "type": "hinge"}
    alt = state["blockout"]["layout"]["alternative"]
    alt["expected"] = layout_fit.snapshot(state["components"])
    assert lr._parts(state, alt) is None
