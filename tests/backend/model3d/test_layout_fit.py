"""Camera, shape and contact must agree before sending a plan to modelling."""

from copy import deepcopy

import cv2
import numpy as np
import pytest

from core_daemon import assembly_constraints as constraints
from core_daemon.store import Problem
from core_daemon.workflow.model3d import blockout as bo
from core_daemon.workflow.model3d import box_visibility, drawing_registration, layout_fit as fit


def test_registration_search_penalizes_only_the_worst_new_landmark_error():
    measure = drawing_registration._displacement
    rows = {"aligned": {"id": "aligned", "shift": 0., "ratio": 1.},
            "old": {"id": "old", "hidden": True}}
    assert measure(rows, {"old"}) == 0.
    rows["aligned"]["shift"] = bo.THRESHOLDS["PART_SHIFT"] + .01
    assert measure(rows, {"old"}) == pytest.approx(.01)
    rows["scaled"] = {"id": "scaled", "shift": 0., "ratio": 1 / (bo.THRESHOLDS["PART_SCALE"] * np.exp(.08))}
    assert measure(rows, {"old"}) == pytest.approx(.08)
    assert measure(rows, set()) == 1.


def _fixture():
    # A freestanding doorway, cross-beam, sign and a sliding panel.
    parts = {}
    for name, x, y, z, w, h, d in (
        ("left", -1.35, 1.5, 0., .3, 3., .55),
        ("right", 1.35, 1.5, 0., .3, 3., .55),
        ("bar", 0., 3.25, 0., 3., .5, .55),
        ("sign", -.7, 4., 0., 1., 1., .36),
        ("slider", 1., 2., .32, .4, 2., .18),
        ("sill", 0., .10, 0., 2.4, .20, .55),
    ):
        p = dict(id=name, centerYUp=[x, y, z], sizeYUp=[w, h, d])
        parts[name] = dict(id=name, placements=[p], embedIn=[])
    parts["slider"]["joint"] = {"parent": "bar", "type": "slide", "axis": "X", "range": [-.5, 0.]}
    camera = dict(azimuthDeg=24., elevationDeg=16., distance=13., fovDeg=26., target=[0, 2., 0],
                  image={"scale": .164, "offset": [.5, .5], "aspect": [160, 160]}, ambiguous=False, candidates=[])
    mask = np.zeros((384, 384), np.uint8)
    places = bo.placements_of({"components": parts})
    for p, px in zip(places, bo.project_boxes(camera, places), strict=True):
        parts[p["id"]]["placements"][0]["imageBox"] = [*px.min(0), *px.max(0)]
        hull = cv2.convexHull(np.round(px * 384 * 8).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1, shift=3)
    return parts, camera, mask.astype(bool)


@pytest.mark.parametrize("reverse", [False, True])
def test_joint_boundary_fit_uses_visible_geometry_and_preserves_the_sliding_panel(reverse):
    from types import SimpleNamespace
    from scipy.spatial import ConvexHull
    from core_daemon.workflow.model3d import drawing_registration as reg, drawing_hull, reference_fit as rf

    parts, camera, mask = _fixture()
    if reverse:
        parts = dict(reversed(parts.items()))
    parts["sign"]["placements"][0]["centerYUp"][0] += .18
    original = deepcopy(parts)
    places = bo.placements_of({"components": parts})
    rows = {r["id"]: r for r in bo.part_deviations(camera, places, visibility=True)}
    measured = [{**p, **rows[p["id"]]} for p in places]
    triangles = bo._BOX[ConvexHull(bo._BOX).simplices]
    labels = np.zeros(len(triangles), np.int32)
    model = rf.Projection(rf.Triangles(triangles, labels, {}, labels), [bo._BOX])
    models = [model]*len(places)
    ctx = SimpleNamespace(check_cancelled=lambda: None)
    transforms = [drawing_hull._transform(p) for p in places]
    def overlap(lens, matrices):
        owners, _, _ = reg._visible(ctx, models, matrices, lens, mask.shape[::-1])
        return np.count_nonzero(mask & (owners >= 0)) / np.count_nonzero(mask | (owners >= 0))
    before = overlap(camera, transforms)
    new, lens = next(reg.proposals(ctx, parts, 5., camera, mask, models, transforms, measured, scalable=set()))
    moved = bo.placements_of({"components": new})
    assert overlap(lens, list(map(drawing_hull._transform, moved))) > before
    assert new["slider"] == original["slider"] and parts == original
    assert all(a["sizeYUp"] == b["sizeYUp"] for a, b in zip(places, moved, strict=True))
    assert not {r["id"] for r in bo.part_deviations(lens, moved, visibility=True)
                if bo.deviation_issues([r]) and not bo.deviation_issues([rows[r["id"]]])}


def test_camera_fit_keeps_declared_mount_registration_without_centring_other_objects():
    from core_daemon.workflow.model3d import contour_fit

    parts = {
        key: {"id": key, "placements": [{"id": key, "centerYUp": [x, y, .25], "sizeYUp": [.2, .6, .3]}]}
        for key, x, y in (("support", .4, .5), ("end", .4, 1.1), ("side", .41, 1.1), ("other", .4, 1.1))
    }
    parts["end"]["mountOn"] = ["support"]
    parts["side"]["mountOn"] = ["support"]
    places = bo.placements_of({"components": parts})
    rig = fit.Rig(parts, places, 2.)
    assert constraints.mounted_planes(parts) == {"end": {0, 2}, "support": {0, 2}, "side": {2}}
    assert not rig.limit[1, 0] and rig.limit[2, 0] and rig.limit[3, 0]
    scene = object.__new__(contour_fit.SceneFit)
    scene.instance = rig.centres.copy()
    scene.centres = rig.centres + [.03, -.05, .04]  # Contact pivots differ from the placement centres.
    scene.angles = np.zeros((4, 3))
    scene.spans = rig.span[:, None]
    scene.registered = rig.limit[:, :3] == 0
    scene.fixed = np.array([p["id"] in rig.protected for p in places])
    trial = np.zeros((4, 9))
    trial[:, [0, 3]] = [.01, .1]
    fixed = scene.registered_pose(trial)
    matrices = contour_fit._matrices(fixed, scene.centres, scene.angles, scene.spans)
    moved = contour_fit._apply(scene.instance, matrices)
    assert np.allclose(moved[:2, 0], .4) and not np.allclose(moved[2:, 0], scene.instance[2:, 0])
    assert np.allclose(trial[:, 0], .01)
    scene.fixed[2] = True
    assert not scene.registered_pose(trial)[2].any() and trial[2].any()
    parts["support"]["placements"].append({**parts["support"]["placements"][0], "id": "copy"})
    assert not constraints.mounted_planes(parts)


def test_local_projection_solve_locks_lens_and_every_in_tolerance_frame():
    parts, camera, _ = _fixture()
    parts["sign"]["placements"][0]["centerYUp"][0] += .21
    prior = deepcopy(parts)
    rows = bo.part_deviations(camera, bo.placements_of({"components": parts}))
    before = next(row for row in rows if row["id"] == "sign")
    assert bo.deviation_issues([before])
    moved, lens = fit.fit_drawings(parts, 4.5, camera, rows, resize=False, local=True)
    assert lens == camera and parts == prior
    assert all(moved[k] == part for k, part in parts.items() if k != "sign")
    updated = bo.part_deviations(lens, bo.placements_of({"components": moved}))
    assert next(row for row in updated if row["id"] == "sign")["shift"] < before["shift"]


@pytest.mark.parametrize("reverse", [False, True])
def test_drawing_fit_changes_scale_uniformly_only_for_an_observed_unlocked_instance(reverse):
    parts, camera, _ = _fixture()
    if reverse:
        parts = dict(reversed(parts.items()))
    sign = parts["sign"]["placements"][0]
    sign["sizeYUp"] = [1.3, 1.3, .468]
    original = deepcopy(parts)
    rows = bo.part_deviations(camera, bo.placements_of({"components": parts}))
    rigid, _ = fit.fit_drawings(parts, 4.5, camera, rows, resize=False)
    assert rigid["sign"]["placements"][0]["sizeYUp"] == sign["sizeYUp"]
    trial, view = fit.fit_drawings(parts, 4.5, camera, list(reversed(rows)), resize=True)
    factor = np.divide(trial["sign"]["placements"][0]["sizeYUp"], sign["sizeYUp"])
    assert 0 < factor[0] < 1 and np.allclose(factor, factor[0])
    assert trial["slider"] == original["slider"] and parts == original
    assert not bo.deviation_issues(bo.part_deviations(view, bo.placements_of({"components": trial})))


@pytest.mark.parametrize("reason", ["hidden", "visibleOnly", "cropped", "pivot", "repeated", "unobserved"])
def test_drawing_fit_does_not_size_a_whole_prototype_from_partial_evidence(reason):
    parts, camera, _ = _fixture()
    sign = parts["sign"]["placements"][0]
    sign["sizeYUp"] = [.65, .65, .234]
    rows = bo.part_deviations(camera, bo.placements_of({"components": parts}))
    if reason == "cropped":
        sign["imageBox"][0] = 0.
    elif reason == "pivot":
        sign["pivotYUp"] = [0., 0., 0.]
    elif reason == "repeated":
        parts["sign"]["placements"].append({**sign, "id": "copy", "centerYUp": [1., 4., 0.]})
    elif reason == "unobserved":
        rows = [r for r in rows if r["id"] != sign["id"]]
    else:
        next(r for r in rows if r["id"] == sign["id"])[reason] = True
    assert fit.fit_drawings(parts, 4.5, camera, rows, resize=True) is None


def test_preserve_insert_depth_only_for_explicit_overlapping_mounts():
    for attach, overlap in [(True, True), (False, True), (True, False)]:
        parts, _, _ = _fixture()
        sign = parts["sign"]
        sign["mountOn"] = ["bar"] if attach else []
        sign["embedIn"] = ["bar"]
        point = sign["placements"][0]
        point["centerYUp"] = [.1, 3.8 if overlap else 4.1, .1]
        places = bo.placements_of({"components": parts})
        rig = fit.Rig(parts, places, 4.5)
        step = np.zeros(rig.width)
        dz = step[6:].reshape(-1, 6)
        idx = {p["id"]: i for i, p in enumerate(places)}
        i, j = idx["sign"], idx["bar"]
        dz[i] = [.03, .02, -.01, -.1, -.1, -.1]
        dz[j, 1] = -.005
        before = step.copy()
        assert fit._retain_insert_depth(rig, parts, step)
        if attach and overlap:
            offset = dz[i, :3] * rig.span[i] - dz[j, :3] * rig.span[j]
            assert abs(offset @ (rig.centres[i] - rig.centres[j])) < 1e-9
            assert not dz[i, 3:].any() and np.linalg.norm(offset) > 0
        else:
            np.testing.assert_array_equal(step, before)


def test_registered_views_allow_only_measured_translations_with_sizes_and_joint_unchanged():
    parts, camera, _ = _fixture()
    place = parts["sign"]["placements"][0]
    place["centerYUp"][0] += .14
    place["sizeYUp"][2] += .000000001
    before = deepcopy(parts)
    rows = bo.part_deviations(camera, bo.placements_of({"components": parts}))
    assert bo.deviation_issues(rows)
    corrected = fit.translate_outliers(parts, 4.5, camera, rows)
    assert corrected and parts == before
    for key in parts.keys() - {"sign"}:
        assert corrected[key] == parts[key]
    adjusted = corrected["sign"]["placements"][0]
    assert adjusted["sizeYUp"] == place["sizeYUp"]
    assert not bo.deviation_issues(bo.part_deviations(camera, [adjusted]))
    assert abs(constraints.signed_gap(adjusted, corrected["bar"]["placements"][0])) < .001
    for flag in ("hidden", "visibleOnly"):
        assert fit.translate_outliers(parts, 4.5, camera, [{**row, flag: True} for row in rows]) is None
    place["pivotYUp"] = [0, 0, 0]
    assert fit.translate_outliers(parts, 4.5, camera, rows) is None


@pytest.mark.parametrize("kind,direction", [("projection", [0, 1, 0]), ("plane", [0, 1, 0]), ("axis", [1, 0, 0])])
def test_programmatic_repair_follows_only_declared_slide_without_changing_the_mount(kind, direction):
    from core_daemon import assembly_alignment

    parts, camera, _ = _fixture()
    sign = parts["sign"]
    p = sign["placements"][0]
    p["centerYUp"][0] += .14
    mate = {"kind": kind, "target": "bar", "local": [0, 0, 0], "remote": [0, 0, 0],
            "offsetM": [0, .75, 0], "targetDirection": direction}
    if kind != "projection":
        mate["direction"] = direction
    sign["fitting"] = {"sign": {"free": ["x", "y"], "mates": [mate]}}
    before = deepcopy(parts)
    rows = bo.part_deviations(camera, bo.placements_of({"components": parts}))
    corrected = fit.translate_outliers(parts, 4.5, camera, rows)
    assert corrected and parts == before
    assembly_alignment.guard(parts, corrected, 4.5)
    updated = corrected["sign"]["placements"][0]
    assert updated["centerYUp"][1:] == pytest.approx(p["centerYUp"][1:], abs=1e-12)
    assert updated["sizeYUp"] == p["sizeYUp"]
    assert corrected["bar"] == parts["bar"]
    assert not bo.deviation_issues(bo.part_deviations(camera, [updated]))
    assert abs(constraints.signed_gap(updated, corrected["bar"]["placements"][0])) < 1e-8
    sign["fitting"]["sign"]["free"] = []
    assert fit.translate_outliers(parts, 4.5, camera, rows) is None


def test_detaching_step_is_resolved_without_losing_independent_motion():
    parts = {
        "A": dict(id="A", placements=[dict(id="a", centerYUp=[0, 2, 0], sizeYUp=[1, 1, 1])]),
        "B": dict(id="B", mountOn=["A"], placements=[dict(id="b", centerYUp=[.99, 2, 0], sizeYUp=[1, 1, 1])]),
        "C": dict(id="C", placements=[dict(id="c", centerYUp=[-2, 2, 0], sizeYUp=[1, 1, 1])]),
    }
    rig = fit.Rig(parts, bo.placements_of({"components": parts}), 6.)
    rig.limit[:] = 0.
    rig.limit[1:, 0] = .2
    jac = np.zeros((2, 12))
    jac[:, 6] = 100.
    z = fit._step(rig, np.zeros(rig.width), [(np.array([1, 2]), jac, np.array([12., 8.]))], uniform=True)
    assert rig.safe(z) and abs(z[12]) <= rig.tol and z[18] > .07


@pytest.mark.parametrize("side", [-1, 1])
def test_registered_translation_cannot_pull_a_mounted_box_off_a_support(side):
    # The small box is already embedded. Sliding past either edge would
    # break contact even though no original pair of faces was tangent.
    parts = {
        "holder": dict(id="holder", placements=[dict(id="base", centerYUp=[0, 1, 0], sizeYUp=[.1, 2, .5])]),
        "insert": dict(id="insert", mountOn=["holder"], embedIn=["holder"],
                       placements=[dict(id="pin", centerYUp=[.01, 2, 0], sizeYUp=[.06, .8, .3])]),
    }
    places = bo.placements_of({"components": parts})
    rig = fit.Rig(parts, places, 3.)
    z = np.zeros(rig.width)
    v = z[6:].reshape(-1, 6)
    v[1, 0] = side * .025 / rig.span[1]
    assert rig.safe(z)
    v[1, 0] = side * .12 / rig.span[1]
    revised = dict(places[1], centerYUp=[.01 + side * .12, 2, 0])
    assert rig.gaps(z).max() == pytest.approx(constraints.signed_gap(places[0], revised))
    assert not rig.safe(z)
    # Translating both boxes keeps the original mounting intact.
    v[0, 0] = side * .12 / rig.span[0]
    assert rig.safe(z)
    # Permission to intersect by itself does not require contact.
    del parts["insert"]["mountOn"]
    v[0, 0] = 0
    assert fit.Rig(parts, places, 3.).safe(z)


def test_rejected_image_shift_reports_the_detached_mount():
    parts, camera, _ = _fixture()
    bar, sign = parts["bar"]["placements"][0], parts["sign"]["placements"][0]
    bar.update(centerYUp=[0, 3.25, 0], sizeYUp=[.08, .6, .55])
    sign.update(centerYUp=[0, 4, 0], sizeYUp=[.06, 1., .36], imageBox=[.57, .06, .60, .25])
    parts["sign"]["mountOn"] = ["bar"]
    pair = {k:parts[k] for k in ("bar", "sign")}
    before = deepcopy(pair)
    rows = bo.part_deviations(camera, bo.placements_of({"components": pair}))
    with pytest.raises(ValueError, match="mountOn: bar / sign"):
        fit.translate_outliers(pair, 4.5, camera, rows)
    assert pair == before


def test_mounted_prototype_shares_scale_only_between_equal_copies():
    parts, camera, mask = _fixture()
    item = parts["left"]
    item["mountOn"] = ["bar"]
    item["placements"].extend(parts.pop("right")["placements"])
    item["placements"].append(dict(item["placements"][0], id="short", sizeYUp=[.3, 2., .55]))
    rig = fit.Rig(parts, bo.placements_of({"components": parts}), 4.5)
    assert len(rig.shared_scale) == 1
    a, b = rig.shared_scale[0]
    assert {rig.places[i]["id"] for i in (a, b)} == {"left", "right"}
    eq = rig.equations(np.zeros(len(rig.initial), bool))
    for axis in range(3):
        pair = eq[:, [9 + 6 * a + axis, 9 + 6 * b + axis]]
        assert np.any((pair[:, 0] > 0.) & (pair[:, 0] == -pair[:, 1]))


def test_calibrate_moved_sign_preserves_door_opening_and_attachment():
    parts, camera, mask = _fixture()
    parts["sign"]["placements"][0]["centerYUp"][0] += .38
    original, saved = deepcopy(parts), fit.snapshot(parts)
    result = fit.solve(parts, 4.5, camera, fit.Observation(mask), lambda: None)
    assert result is not None
    updated, view, report = result
    assert report["after"]["iou"] > report["before"]["iou"]
    assert report["after"]["voidCovered"] <= report["before"]["voidCovered"]
    assert report["after"]["landmarks"] < report["before"]["landmarks"]
    assert report["after"]["clipping"] == 0
    assert parts == original
    for key in parts:
        if key not in ("bar", "sill"):
            gap = constraints.signed_gap(updated[key]["placements"][0], updated["bar"]["placements"][0])
            assert abs(gap) < .001
    assert updated["slider"]["joint"] == original["slider"]["joint"]
    assert updated["slider"]["placements"][0]["sizeYUp"] == original["slider"]["placements"][0]["sizeYUp"]
    # The snapshot keeps every pose and joint through edits made in place.
    parts["sign"]["placements"][0]["centerYUp"][1] += 1
    parts["slider"]["joint"]["range"][0] -= 1
    assert saved == {key: {"placements": item["placements"], "joint": item.get("joint")} for key, item in original.items()}


def test_diagnostics_include_enclosed_negative_space_and_preserve_a_better_previous_plan():
    parts, camera, mask = _fixture()
    obs = fit.Observation(mask)
    assert obs.voids.sum() > 1000
    camera["iou"] = 1.
    worse = deepcopy(parts)
    worse["slider"]["placements"][0]["centerYUp"][1] -= .62
    state = dict(order=list(parts), components=worse, targetLength=4.5,
                 layoutPrior={"order": list(parts), "components": parts, "camera": camera, "length": 4.5})
    best, pose, report = fit.calibrate(state, mask, camera, lambda: None)
    assert report["selected"] == "previous"
    assert best == parts and pose == camera
    assert not report["blockers"]
    assert "bearing" in fit._blockers(worse, 4.5, camera, report["before"], obs)[0]


def test_a_revision_that_puts_the_parts_where_they_are_seen_replaces_the_plan():
    parts, camera, mask = _fixture()
    camera["iou"] = 1.
    places = {"order": list(parts), "components": deepcopy(parts), "camera": camera, "length": 4.5}
    places["components"]["slider"]["placements"][0]["centerYUp"][1] -= .62
    state = dict(order=list(parts), components=parts, targetLength=4.5, layoutPrior=places)
    best, _, report = fit.calibrate(state, mask, camera, lambda: None)
    assert report["selected"] != "previous" and best != places["components"]
    before = dict(loss=.389, iou=.82, voidCovered=0.)
    assert not fit._still_best(before, dict(loss=.287, iou=.80, voidCovered=0.))
    for worse in (dict(loss=.389, iou=.83, voidCovered=0.), dict(loss=.3, iou=.77, voidCovered=0.), dict(loss=.3, iou=.82, voidCovered=.05)):
        assert fit._still_best(before, worse)


def test_match_visibility_across_camera_candidates_only_when_they_agree():
    parts, camera, _ = _fixture()
    places = bo.placements_of({"components": parts})
    for p in places:
        p["centerYUp"] = list(p["centerYUp"])
    places[0].update(centerYUp=[-.8, 2., 0.], sizeYUp=[.5, .7, .4])
    places[1].update(centerYUp=[-.8, 2., 1.], sizeYUp=[.5, .7, .4])
    camera.update(azimuthDeg=0., elevationDeg=5.)
    px = bo.project_boxes(camera, places)
    a, b = dict(camera), dict(camera, azimuthDeg=1.)
    camera.update(ambiguous=True, candidates=[a, b])
    same = box_visibility.consensus(camera, places, px)
    assert "left" in same
    b["azimuthDeg"] = 180.
    assert "left" not in box_visibility.consensus(camera, places, px)
    camera["candidates"] = []
    assert not box_visibility.consensus(camera, places, px)


def test_emergency_replan_requires_a_real_blocker_and_has_a_bound():
    state = {"blockout": {"passed": False, "layout": {"blockers": []}},
             "history": [{"node": "blockout", "passed": False}]}
    assert bo.judge_blockout(state)["action"] == "replan"
    state["history"] *= 2
    assert bo.judge_blockout(state)["action"] == "fallback"
    state["blockout"]["layout"]["blockers"] = ["missing silhouette"]
    assert bo.judge_blockout(state)["action"] == "replan"
    state["history"].append({"node": "blockout", "passed": False})
    with pytest.raises(Problem, match="missing silhouette"):
        bo.judge_blockout(state)


def test_no_changes_after_cancel_or_for_an_unsupported_view():
    parts, camera, mask = _fixture()
    obs = fit.Observation(mask)
    assert fit.solve(parts, 4.5, camera, obs, lambda: None, seconds=0.) is None

    def cancel():
        raise InterruptedError("stop")

    with pytest.raises(InterruptedError, match="stop"):
        fit.solve(parts, 4.5, camera, obs, cancel)
    flipped = {**camera, "azimuthDeg": camera["azimuthDeg"] + 180}
    camera = dict(camera, ambiguous=True, iou=.98, candidates=[camera, flipped])
    state = dict(order=list(parts), components=parts, targetLength=4.5)
    _, _, fit_report = fit.calibrate(state, mask, camera, lambda: None)
    assert fit_report["selected"] == "plan"
