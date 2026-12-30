"""Reprojection, support constraints and camera consistency of automatic concept alignment."""

import copy

import numpy as np
import pytest

from core_daemon.workflow.model3d import assemble, blockout
from core_daemon.workflow.model3d import contour_fit as cf
from core_daemon.workflow.model3d import reference_fit as rf


def _camera():
    return {
        "target": [0, 0.75, 0],
        "azimuthDeg": 27.0,
        "elevationDeg": 24.0,
        "distance": 8.0,
        "image": {"scale": 0.19, "offset": [0.45, 0.44], "aspect": [320, 234]},
    }


@pytest.mark.parametrize("distance", [8.0, 0.15])
def test_projected_bounds_with_partial_or_complete_hulls(distance):
    camera = {**_camera(), "distance": distance}
    x = rf.camera_values(camera)
    rng = np.random.default_rng(73)
    points = rng.uniform(-1, 1, (60, 3, 3))
    geo = rf.Triangles(points, np.arange(60) % 2, ["a", "b"], np.zeros(60))
    target = np.asarray(camera["target"])
    aspect = 234 / 320
    view = rf.project(geo.triangles.reshape(-1, 3), target, x, aspect)
    for step in [0, 1, 2]:
        if step:
            geo.support(step - 1)
        bounds = geo.projected_bounds(target, x, aspect)
        np.testing.assert_allclose(bounds, [view.min(0), view.max(0)], rtol=1.0e-11, atol=1.0e-12)


def _seen(geo, camera):
    """The camera values, the ids and hits a render of `geo` gives, and that render as the reference picture."""
    x = rf.camera_values(camera)
    ids, trace = geo.trace(camera["target"], x, (320, 234))
    return x, ids, trace, rf.Reference(np.zeros((234, 320, 3)), ids >= 0, 320)


def _body(tmp_path):
    pytest.importorskip("embreex")
    p1 = {"id": "base", "centerYUp": [0, 0.25, 0], "sizeYUp": [2, 0.5, 1]}
    p2 = {"id": "leaf", "centerYUp": [0.2, 1.0, 0], "sizeYUp": [0.3, 1.0, 0.3]}
    path = blockout.boxes_glb([p1, p2], tmp_path / "body.glb")
    geo = rf.Triangles.load(path)
    parts = {p["id"]: {"id": p["id"], "placements": [p]} for p in [p1, p2]}
    parts["leaf"]["joint"] = {
        "parent": "base",
        "origin": [0.2, 0.5, 0],
        "type": "hinge",
        "range": [-20, 20],
        "axis": "X",
    }
    return geo, parts


def test_internal_footprint_uses_only_visible_and_undersized_ends():
    ids = np.full((100, 120), -1)
    ids[30:68, 40:60] = 0
    ids[10:50, 70:90] = 1
    projected = np.array([[40, 30, 60, 95], [70, 10, 90, 50], [20, 30, 35, 60]], float)
    boxes = np.array([[40, 15, 59, 99], [10, 5, 25, 35], [18, 25, 36, 60]], float)
    result = rf.visible_extents(np.arange(3), ids, projected, boxes, np.ones_like(boxes))
    # The bottom is behind another part, the second box belongs elsewhere,
    # and the third part is entirely hidden.
    np.testing.assert_array_equal(result, [[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])


def test_contact_adjusted_lens_recovers_principal_point_without_cropping(tmp_path):
    geo, _ = _body(tmp_path)
    cam = _camera()
    x, _, _, ref = _seen(geo, cam)
    start = x.copy()
    start[4:] += [4 / 320, -3 / 234]
    pts = geo.triangles.reshape(-1, 3)
    options = rf.frame_candidates(geo, cam["target"], start, pts, ref, lambda: None)
    np.testing.assert_allclose(options[0], x, atol=1e-7)
    for candidate in options:
        assert rf.as_camera(cam, candidate)["distance"] == pytest.approx(cam["distance"])
        px = rf.project(pts, cam["target"], candidate, ref.aspect)
        assert (px >= 0).all() and (px < [1, ref.aspect]).all()


def test_pixels_and_overscan_round_trip(tmp_path):
    geo, _ = _body(tmp_path)
    camera = _camera()
    x, frame, trace, target = _seen(geo, camera)
    np.testing.assert_allclose(rf.camera_values(rf.as_camera(camera, x)), x)
    samples = np.flatnonzero(frame >= 0)[::29]
    assert len(samples) > 65
    xy = rf.project(geo.points(trace, samples), camera["target"], x, 234 / 320) * 320
    np.testing.assert_allclose(xy, rf._coords(samples, 320), atol=2.0e-4)
    padded, adjusted, ratio, shift, undo = cf._padding(target, x)
    np.testing.assert_allclose(undo(adjusted), x)
    big, _ = geo.trace(camera["target"], adjusted, padded.size)
    assert 0 < ratio < 1 and (shift > 0).all()
    assert padded.match(big)[1] > 0.999


def test_ground_normalization_keeps_the_same_view_and_joint(tmp_path):
    geo, parts = _body(tmp_path)
    original = copy.deepcopy(parts)
    camera = _camera()
    camera["candidates"] = [_camera(), {**_camera(), "distance": 12.0, "target": [0.3, 0.6, 0.2]}]
    pose = rf.camera_values(camera)
    new, ratio = cf._fit_world(parts, camera, geo, 2.5)
    assert ratio == pytest.approx(1.25)
    assert parts["leaf"]["joint"]["range"] == [-20, 20]
    np.testing.assert_allclose(parts["leaf"]["joint"]["origin"], [0.25, 0.625, 0])
    for cid, c in parts.items():

        def xy(b, cam):
            return rf.project(
                np.array(b["placements"][0]["centerYUp"]), cam["target"], rf.camera_values(cam), 234 / 320
            )

        np.testing.assert_allclose(xy(c, new), xy(original[cid], camera))
        for candidate, initial in zip(new["candidates"], camera["candidates"], strict=True):
            np.testing.assert_allclose(xy(c, candidate), xy(original[cid], initial))
            assert candidate["distance"] == pytest.approx(initial["distance"] * ratio)
    assert camera["candidates"][1]["target"] == [0.3, 0.6, 0.2]
    np.testing.assert_allclose(rf.camera_values(camera), pose)
    with pytest.raises(ValueError):
        cf._fit_world(parts, camera, geo, 999)


def test_camera_tie_needs_real_mesh_landmarks_lines_and_a_unique_winner(tmp_path):
    pytest.importorskip("embreex")
    camera = _camera()
    placements = [
        {
            "id": f"p{i}",
            "centerYUp": [0.8 * (i % 3 - 1), 0.4 * (i // 3) + 0.3, (i % 4 - 1.5) * 0.3],
            "sizeYUp": [0.4, 0.32, 0.28],
        }
        for i in range(9)
    ]
    geo = rf.Triangles.load(blockout.boxes_glb(placements, tmp_path / "layout.glb"))
    parts = {"part": {"placements": placements}}
    x, _, _, ref = _seen(geo, camera)
    for i, p in enumerate(placements):
        xyz = geo.triangles[geo.nodes == geo.owners.index(p["id"])].reshape(-1, 3)
        projected = rf.project(xyz, camera["target"], x, ref.aspect) / [1, ref.aspect]
        p["imageBox"] = np.r_[projected.min(0), projected.max(0)].tolist()
    lines = {"azimuthMod90": x[0], "elevationDeg": x[1], "inverseFocalWidths": x[2], "principal": x[4:]}
    other = {**camera, "elevationDeg": 38.0}
    ambiguous = {**camera, "ambiguous": True, "candidates": [other, camera]}

    def choose(cam=ambiguous, prior=lines):
        return cf._resolve_camera(geo, parts, cam, ref, prior, lambda: None)

    choice = choose()
    assert not choice["ambiguous"] and choice["meshCameraEvidence"][0]["index"] == 1
    assert ambiguous["ambiguous"]
    assert choose(prior=None) is None
    assert choose({**ambiguous, "candidates": [camera, copy.deepcopy(camera)]}) is None
    assert choose({**ambiguous, "candidates": [camera, {**other, "azimuthDeg": -27.0}]}) is None
    for p in placements[:2]:
        del p["imageBox"]
    assert choose() is None


def test_first_valid_layout_gets_one_attempt_and_never_displaces_user_placements():
    state = {"reviewRound": 1, "bestAssembly": {"interfaces": {"ok": False}}}
    assert assemble._initial_alignment(state)
    assert not assemble._initial_alignment({"reviewRound": 1})
    for event in [
        {"node": "iface", "alignmentAttempted": True},
        {"node": "iface", "alignment": {}},
        {"node": "highpoly", "moved": ["a"]},
        {"node": "highpoly", "decision": "reposition"},
    ]:
        assert not assemble._initial_alignment({**state, "history": [event]})
    state["bestAssembly"]["interfaces"]["ok"] = True
    assert not assemble._initial_alignment(state)


def test_no_projection_accepted_if_it_clips_or_trades_boundary_for_area():
    before = {"error": 10.0, "iou": 0.84, "silhouette": 78.0, "boundaryF": 74.0, "clipped": 0.0}
    after = {**before, "error": 8.0, "iou": 0.87, "silhouette": 84.0}
    assert cf._improved(before, after)
    assert not cf._improved(before, {**after, "clipped": 0.002})
    assert not cf._improved(before, {**after, "boundaryF": 69.0})


def test_embedded_repeats_require_a_measured_seat_and_keep_the_foot(tmp_path):
    pytest.importorskip("embreex")
    base = {"id": "base", "centerYUp": [0, 0.25, 0], "sizeYUp": [2, 0.5, 1]}
    posts = [
        {"id": "p" + str(i), "centerYUp": [x, 0.81, 0], "sizeYUp": [0.2, 1.3, 0.17], "rotationZDeg": 13}
        for i, x in enumerate([-0.68, 0.00, 0.68])
    ]
    for p in posts[:2]:
        p["imageBox"] = [0.3, 0.2, 0.4, 0.8]
    geo = rf.Triangles.load(blockout.boxes_glb([base, *posts], tmp_path / "support.glb"))
    parts = {
        "base": {"id": "base", "placements": [base]},
        "posts": {"id": "posts", "embedIn": ["base"], "placements": posts},
    }
    camera = _camera()
    x, _, _, ref = _seen(geo, camera)
    evidence = {"interfaceChecks": [], "joints": {"joints": []}, "seats": [["p0", "base"], ["p2", "base"]]}
    fit = cf.SceneFit(geo, parts, camera["target"], x, ref)
    fit.bind(parts, evidence)
    i, j, k = map(geo.owners.index, ("p0", "p1", "p2"))
    assert 0.025 < fit.limit[i, 0] < 0.17 / 1.3
    assert fit.limit[i, 8] < np.radians(13)
    assert fit.limit[j, 0] <= 0.025 and fit.limit[k, 0] <= 0.025
    z = np.zeros_like(fit.limit)
    z[i] = fit.limit[i]
    moved = fit.transformed(fit._rest_on_ground(z))
    assert np.min(moved.support(i)[:, 1]) == pytest.approx(np.min(geo.support(i)[:, 1]), abs=1e-5)
    parts["posts"]["joint"] = {"type": "hinge", "axis": "Y", "parent": "base"}
    locked = cf.SceneFit(geo, parts, camera["target"], x, ref)
    locked.bind(parts, {**evidence, "joints": {"joints": [{"name": "p0", "parent": "base"}]}})
    assert not locked.limit[i].any()


def test_static_mount_does_not_gain_rotation_from_a_contour(tmp_path):
    geo, parts = _body(tmp_path)
    camera = _camera()
    x, _, _, ref = _seen(geo, camera)
    del parts["leaf"]["joint"]
    parts["leaf"]["mountOn"] = ["base"]
    report = {"interfaceChecks": [{"nodes": ["leaf", "base"], "contactRequired": True}],
              "joints": {"joints": []}}
    fit = cf.SceneFit(geo, parts, camera["target"], x, ref)
    fit.bind(parts, report)
    i = geo.owners.index("leaf")
    assert not fit.limit[i, 6:].any()
    assert fit.limit[i, 3:6].all()


def test_registration_cancellation_is_not_treated_as_an_alignment(tmp_path):
    geo, parts = _body(tmp_path)
    camera = _camera()
    x, _, _, ref = _seen(geo, camera)
    solver = cf.SceneFit(geo, parts, camera["target"], x, ref)

    class Aborted(Exception):
        pass

    def stop():
        raise Aborted

    with pytest.raises(Aborted):
        solver.solve(stop)


def test_local_fit_keeps_the_camera_and_every_unrequested_instance(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image

    from core_daemon import assembly_interfaces, component_assembly
    from core_daemon.store import Problem, file_digest
    from core_daemon.workflow.model3d import assembly_review

    _, parts = _body(tmp_path)
    parts["leaf"].pop("joint")
    parts["leaf"]["mountOn"] = ["base"]
    camera = _camera()
    built = {cid: {"glbPath": str(blockout.boxes_glb(c["placements"], tmp_path / f"{cid}.glb"))}
             for cid, c in parts.items()}
    state = {"inputKind": "concept", "targetLength": 2., "camera": camera, "built": built,
             "components": parts, "modulePlan": {"reviewMode": assembly_review.MODE}}
    model = tmp_path / "assembled.glb"
    items, owners, missing = assemble.assembly_items(state)
    assert not missing
    component_assembly.assemble_components(items, model)
    report = assembly_interfaces.check_assembly_interfaces(model, assemble.interface_manifest(state), owners)
    assert report["ok"]
    desired = copy.deepcopy(parts)
    top = desired["leaf"]["placements"][0]
    top["sizeYUp"][1] += .16
    top["centerYUp"][1] += .08
    expected = blockout.boxes_glb([c["placements"][0] for c in desired.values()], tmp_path / "expected.glb")
    ref = _seen(rf.Triangles.load(expected), camera)[-1]
    lit = tmp_path / "concept_lit.png"
    Image.fromarray(ref.mask).save(lit)
    monkeypatch.setattr(rf.Reference, "load", staticmethod(lambda *args: ref))
    state.update(assembly={"glbPath": str(model)}, interfaces=report,
                 conceptPath=str(lit), renders={"conceptCamera": str(lit)})
    verdict = {"issues": [{"from": "placement", "componentId": "leaf"}],
               "evidence": {"modelSha256": file_digest(model), "imageSha256": file_digest(lit),
                            "referenceSha256": file_digest(lit)}}
    ctx = SimpleNamespace(check_cancelled=lambda: None)
    original = copy.deepcopy(state)
    monkeypatch.setattr(cf.SceneFit, "pose_refine", lambda *args: pytest.fail("camera moved"))
    verified = cf.local_placement(state, verdict, ctx)
    assert state == original
    assert list(verified["placementUpdates"]) == ["leaf"]
    pose, = verified["placementUpdates"]["leaf"]["placements"]
    assert pose["sizeYUp"][1] > 1.
    assert pose["centerYUp"][2] == 0. and pose["sizeYUp"][2] == .3
    check = verified["localFit"]
    assert cf._improved(check["before"], check["after"])
    assert not cf.local_placement({**state, "personRound": 1}, verdict, ctx)
    assert not cf.local_placement(state, {**verdict, "issues": []}, ctx)
    monkeypatch.setattr(assembly_interfaces, "check_assembly_interfaces", lambda *_: {"ok": False})
    assert not cf.local_placement(state, verdict, ctx)
    with pytest.raises(Problem):
        cf.local_placement(state, {**verdict, "evidence": {}}, ctx)


def test_local_mounts_require_explicit_unique_rigid_ownership(tmp_path):
    _, parts = _body(tmp_path)
    report = {"interfaceChecks": [{"nodes": ["leaf", "base"], "contactRequired": True}]}
    verdict = {"issues": [{"from": "placement", "componentId": "leaf"}]}
    parts["leaf"]["mountOn"] = ["base"]
    assert not cf._local_mounts(parts, report, verdict)
    parts["leaf"].pop("joint")
    assert cf._local_mounts(parts, report, verdict) == {"leaf": "leaf"}
    assert not cf._local_mounts(parts, {"interfaceChecks": []}, verdict)
    assert not cf._local_mounts(parts, report, {**verdict, "missing": ["leaf"]})
    parts["leaf"]["placements"].append({**parts["leaf"]["placements"][0], "id": "another"})
    assert not cf._local_mounts(parts, report, verdict)


def test_moving_ray_queries_match_full_bvh_with_nonuniform_scale_and_occlusion(tmp_path):
    geo, parts = _body(tmp_path)
    camera = _camera()
    x, _, _, ref = _seen(geo, camera)
    fit = cf.SceneFit(geo, parts, camera["target"], x, ref)
    fit.bind(parts, {"interfaceChecks": [], "joints": {"joints": []}})
    config = np.array(
        [
            [0.02, 0, 0.02, 0.12, -0.16, 0.08, 0.18, 0.0, 0.04],
            [-0.09, -0.12, 0.08, 0.04, 0.03, -0.09, 0.2, -0.02, 0.05],
        ]
    )
    moved = rf.MovingView(geo, fit.hulls).pose(cf._matrices(config, fit.centres, fit.angles, fit.spans))
    actual = fit.transformed(config)
    a, left = moved.trace(camera["target"], x, ref.size)
    b, right = actual.trace(camera["target"], x, ref.size)
    assert (a != b).sum() <= 3
    px = np.flatnonzero((a >= 0) & (a == b))[::17]
    assert len(px) > 200
    np.testing.assert_allclose(moved.points(left, px), actual.points(right, px), atol=3.0e-5)
