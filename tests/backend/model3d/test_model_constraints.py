"""Kinematics, clearance, repeat planning and bounded repairs."""

from types import SimpleNamespace

import numpy as np
import pytest
from _workflow_model3d_helpers import FakeStore, run_context

from core_daemon import assembly_constraints as ac
from core_daemon.workflow.model3d import assemble, module_plan, mount_fit, placement_fit, plan, span_fit


def _place(name, centre, dim, yaw=0.0, mirror=False):
    return {"id": name, "centerYUp": centre, "sizeYUp": dim, "rotationYDeg": yaw, "mirrorX": mirror}


def test_measured_crossing_partitions_only_one_stationary_copy():
    run = _place("bar_a", [1, 1, 0], [10, 1, 1], yaw=90, mirror=True)
    run["imageBox"] = [0.2, 0.3, 0.8, 0.9]
    other = _place("bar_b", [-4, 1, 0], [10, 1, 1])
    insert = _place("insert", [1, 1, 0.5], [1.1, 1.2, 3])
    parts = {
        "bars": {"assembly":"rails", "mountOn":["base"], "placements":[run,other]},
        "post": {"assembly":"rails", "mountOn":["base"], "placements":[insert]},
    }
    row = {"nodes":["bar_a","insert"],"ok":False,"clearanceState":"penetrating",
           "toleranceM":0.02,"contactRequired":False,"penetrationPct":34}
    report = {"clearanceStatus":"ready","ok":False,"interfaceChecks":[row],"joints":{"joints":[]}}
    edits = span_fit.candidates(parts, report)
    assert set(edits) == {"bar_a"}
    other_issue = {"nodes": ["bar_b", "support"], "ok": False, "clearanceState": "touching"}
    mixed = {**report, "interfaceChecks": [row, other_issue]}
    assert not span_fit.candidates(parts, mixed)
    assert span_fit.candidates(parts, mixed, moved={"support"}) == edits
    assert not span_fit.candidates(parts, mixed, moved={"insert", "support"})
    assert not span_fit.candidates(parts, report, moved={"bar_a"})
    first, last = edits["bar_a"]
    assert first["id"] == "bar_a" and last["id"] == "bar_a_end"
    assert first["centerYUp"][2] + first["sizeYUp"][0] / 2 == pytest.approx(5)
    assert last["centerYUp"][2] - last["sizeYUp"][0] / 2 == pytest.approx(-5)
    assert all(p["spanSeat"] == "insert" and p["mirrorX"] and "imageBox" not in p for p in (first,last))
    assert all(-0.02 < ac.signed_gap(p, insert) <= 0 for p in (first,last))
    assert run["sizeYUp"][0] == 10 and "imageBox" in run
    for change in [{"contactRequired":True},{"ok":True},{"clearanceState":"uncertain"},{"penetrationPct":None}]:
        assert not span_fit.candidates(parts, {**report, "interfaceChecks":[{**row, **change}]})
    for change in [{"placements":[run]}, {"embedIn":["post"]}, {"joint":{"parent":"base"}}, {"thin":True}]:
        assert not span_fit.candidates({**parts,"bars":{**parts["bars"],**change}}, report)
    assert not span_fit.divide(run, {**insert,"rotationYDeg":12}, "last")
    assert not span_fit.divide(run, {**insert,"centerYUp":[1,1,3.3]}, "last")
    assert not span_fit.divide(run, {**insert,"sizeYUp":[0.4,1.2,3]}, "last")


@pytest.mark.parametrize("yaw,side", [(0, 1), (54, -1), (-83, 1)])
def test_supported_filler_preserves_back_plane_and_uses_actual_inclined_gap(monkeypatch, yaw, side):
    filler = _place("strip", [0, 1, 0], [2, 0.3, 0.7], yaw, mirror=side < 0)
    centre, frame, _ = ac.frame(filler)
    direction = side * frame[:, 0]
    start, end = centre - direction, centre + direction
    host = _place("incline", (centre + 2 * direction).tolist(), [2, 2, 2], yaw)
    anchor = _place("opposite", (centre - 2 * direction).tolist(), [2, 2, 2], yaw)
    parts = {
        "trim": {"mountOn": ["rail"], "placements": [filler]},
        "rail": {"placements": [anchor]},
        "body": {"placements": [host]},
    }
    seat = {"nodes": ["strip", "opposite"], "contactRequired": True, "toleranceM": 0.01,
            "ok": True, "gapM": 0.001, "clearanceState": "clear"}
    gap = {**seat, "nodes": ["incline", "strip"], "ok": False, "gapM": 0.24}
    report = {"ok": False, "clearanceStatus": "ready", "interfaceChecks": [seat, gap], "joints": {"joints": []}}
    normal = 0.8 * direction + np.array([0, 0.6, 0])

    def distance(a, b, shift):
        d = 0.24 - shift @ normal
        return d, [end + shift, end + shift + normal * d]

    monkeypatch.setattr(placement_fit, "_distance", distance)
    bodies = dict.fromkeys(["strip", "incline", "opposite"])

    def solve(rows=parts, status=report, length=10, moved=()):
        return span_fit.extensions(rows, status, bodies, length, lambda: None, moved=moved)

    result = solve()
    assert list(result) == ["strip"]
    (adjusted,) = result["strip"]
    c, _, h = ac.frame(adjusted)
    np.testing.assert_allclose(c - h[0] * direction, start, atol=1e-8)
    assert 0 <= 0.24 - (c + h[0] * direction - end) @ normal < 0.0008
    assert adjusted["spanSeat"] == "incline" and adjusted["mirrorX"] == filler["mirrorX"]
    assert filler["sizeYUp"] == [2, 0.3, 0.7]
    assert not solve(length=7)
    assert not solve(moved=["opposite"])
    for name in ("strip", "incline"):
        assert not solve(moved=[name])
    for edit in [{"joint": {"type": "hinge"}}, {"thin": True}, {"embedIn": ["body"]}]:
        assert not solve({**parts, "trim": {**parts["trim"], **edit}})
    for rows in [[gap], [seat, {**gap, "contactRequired": False}], [seat, {**gap, "gapM": None}]]:
        assert not solve(status={**report, "interfaceChecks": rows})


def test_missing_contact_on_either_segment_fails_even_when_supported_from_below():
    p = {k: {"spanSeat":"post"} for k in ("left","right")}
    owners = {"left":"bars","right":"bars","post":"post"}
    checks = [{"nodes":["post","left"],"contactRequired":False,"ok":True}]
    pairs = {("left","post"):{"distance":0.005}, ("right","post"):{"distance":0.06}}
    failures = list(ac.span_seats(p, owners, pairs, checks, 0.01))
    assert checks[0]["contactRequired"]
    assert len(failures) == 1 and not failures[0]["ok"] and failures[0]["nodes"] == ["right","post"]
    assert all(not row["ok"] for row in ac.span_seats(p,owners,{},[],0.01))


def test_only_opposed_faces_create_inferred_seats():
    body = _place("chassis", [0, 0, 0], [2, 2, 2])
    # Skew edge, shared edge and a single corner can all have zero SAT gap.
    for peer in [
        _place("diagonal", [1 + 2**0.5, 0, 0], [2, 2, 2], 45),
        _place("edge", [2, 0, 2], [2, 2, 2]),
        _place("corner", [2, 2, 2], [2, 2, 2]),
    ]:
        assert ac.signed_gap(body, peer) == pytest.approx(0.0)
        assert not ac.face_seat(body, peer, 0.005)
        assert not ac.face_seat(peer, body, 0.005)
    for peer in [
        _place("pad", [0, 1.102, 0], [0.6, 0.2, 1.1], 47),
        _place("side", [1.5, 0, 0.6], [0.5, 0.1, 1], 90, True),
    ]:
        assert ac.face_seat(body, peer, 0.005)
        assert ac.face_seat(peer, body, 0.005)


@pytest.mark.parametrize(
    "gap, explicit, should_move", [(0.25, True, True), (0.25, False, False), (0.36, True, False)]
)
def test_only_a_declared_leaf_can_take_a_longer_seating_step(monkeypatch, gap, explicit, should_move):
    parts = {
        "base": {"placements": [_place("pad", [0, 0, 0], [10, 1, 10])]},
        "detail": {"placements": [_place("trim", [0, 1.5 + gap, 0], [0.3, 2, 0.3])]},
    }
    if explicit:
        parts["detail"]["mountOn"] = ["base"]
    bodies = {
        "pad": SimpleNamespace(lo=np.array([-5, -0.5, -5]), hi=np.array([5, 0.5, 5])),
        "trim": SimpleNamespace(lo=np.array([-0.15, 0.5 + gap, -0.15]), hi=np.array([0.15, 2.5 + gap, 0.15])),
    }
    row = {"nodes": ["pad", "trim"], "toleranceM": 0.01, "gapM": gap, "contactRequired": True, "ok": False}
    report = {"joints": {"joints": []}, "interfaceChecks": [row]}
    monkeypatch.setattr(placement_fit, "_distance", lambda *args: (gap, np.array([[0, gap, 0], [0, 0, 0]])))
    moves = mount_fit.propose({"components": parts}, report, bodies, {}, float("inf"), lambda: None)
    assert bool(moves) is should_move
    if moves:
        np.testing.assert_allclose(moves["trim"], [0.0, -gap, 0.0])


def test_short_snap_obeys_contact_and_exact_instance_even_when_reordered(monkeypatch):
    left = _place("a", [0, 0, 0], [10, 1, 10])
    right = _place("b", [12, 0, 0], [10, 1, 10])
    detail = _place("d", [0, 1.53, 0], [.3, 2, .3])
    child = {"placements": [detail], "mountOn": ["base"]}
    parts = {"base": {"placements": [left, right]}, "detail": child}
    bodies = {}
    for p in [left, right, detail]:
        c = np.asarray(p["centerYUp"])
        h = np.asarray(p["sizeYUp"]) / 2
        bodies[p["id"]] = SimpleNamespace(lo=c-h, hi=c+h)
    row = {"nodes": ["a", "d"], "toleranceM": .01, "gapM": .03, "contactRequired": True, "ok": False}
    report = {"joints": {"joints": []}, "interfaceChecks": [row]}
    monkeypatch.setattr(placement_fit, "_distance", lambda *args: (.03, np.array([[0, .03, 0], [0, 0, 0]])))

    def run():
        return mount_fit.propose({"components": parts}, report, bodies, {}, float("inf"), lambda: None)

    assert not run()
    child["fitting"] = {"d": {"free": ["y"], "mates": [{"target": "b", "surface": "touch"}]}}
    assert not run()
    row["nodes"] = ["b", "d"]
    np.testing.assert_allclose(run()["d"], [0., -.03, 0.])
    parts["base"]["placements"].reverse()
    np.testing.assert_allclose(run()["d"], [0., -.03, 0.])
    bodies.pop("b")
    row["nodes"] = ["d", "a"]
    assert not run()
    child.pop("fitting")
    assert not run()
    child.pop("mountOn")
    row.update(contactRequired=False, surface="gap", targetGapM=.04)
    assert not run()
    assert not placement_fit._seat_repair(row, bodies, set(), float("inf"), lambda: None)


def test_only_a_verified_single_mount_can_close_a_long_gap_along_the_measured_view(monkeypatch, tmp_path):
    from PIL import Image

    reference = tmp_path / "reference.png"
    Image.new("RGB", (40, 40)).save(reference)
    parts = {
        "base": {"placements": [_place("pad", [0, 0, 0], [10, 1, 10])]},
        "detail": {"placements": [_place("trim", [0, 2.4, 0], [1, 3, 1])], "mountOn": ["base"]},
    }
    bodies = {
        "pad": SimpleNamespace(lo=np.array([-5., -.5, -5]), hi=np.array([5., .5, 5])),
        "trim": SimpleNamespace(lo=np.array([-.5, .9, -.5]), hi=np.array([.5, 3.9, .5])),
    }
    camera = {"distance": 10., "target": [0, 2.4, 0], "image": {"scale": 1.},
              "azimuthDeg": 0., "elevationDeg": 60.}
    state = {"components": parts, "camera": camera, "conceptPath": str(reference),
             "assembly": {"owners": {"trim": "detail", "pad": "base"}}}
    row = {"nodes": ["pad", "trim"], "toleranceM": .01, "gapM": .4, "contactRequired": True, "ok": False}
    report = {"joints": {"joints": []}, "interfaceChecks": [row], "clearanceStatus": "ready"}

    def measure(a, b, shift):
        return abs(.4 + shift[1]), np.array([[0., .9, 0.], [0., .5, 0.]])

    def run(registration=None):
        return mount_fit.propose(state, report, bodies, {}, float("inf"), lambda: None, registration=registration)

    monkeypatch.setattr(placement_fit, "_distance", measure)
    move = run()["trim"]
    np.testing.assert_allclose(move, [0., -.4, -.4 / np.sqrt(3)])
    assert np.linalg.norm(move) <= mount_fit.travel_limit(10.)
    with monkeypatch.context() as change:
        mate = {**row, "nodes": ["trim", "pad"], "surface": "touch"}
        change.setitem(report, "interfaceChecks", [row, mate])
        np.testing.assert_allclose(run()["trim"], move)
    with monkeypatch.context() as change:
        change.setitem(state, "conceptPath", str(tmp_path / "missing.png"))
        assert not run()
    with monkeypatch.context() as change:
        change.setitem(camera, "ambiguous", True)
        candidates = {}
        assert not run(candidates) and not candidates
    with monkeypatch.context() as change:
        change.setitem(camera, "elevationDeg", 10.)
        assert not run()
        # The ordinary independent action stays unavailable. Only the
        # constrained contour solver can try this larger non-depth move.
        candidates = {}
        assert not run(candidates)
        np.testing.assert_allclose(candidates["trim"], [0., -.4, 0.])
        change.setitem(row, "contactRequired", False)
        candidates = {}
        assert not run(candidates) and not candidates
    with monkeypatch.context() as change:
        change.setitem(report, "clearanceStatus", "unavailable")
        assert not run()
    with monkeypatch.context() as change:
        change.setitem(parts["base"], "placements", [*parts["base"]["placements"], _place("other", [0, 0, 0], [1] * 3)])
        candidates = {}
        assert not run(candidates) and not candidates
    with monkeypatch.context() as change:
        change.setattr(placement_fit, "_distance", lambda *args: measure(None, None, np.zeros(3)))
        assert not run()
    parts["detail"].pop("mountOn")
    assert not run()


def _layout():
    return {
        "base": {"id": "base", "placements": [_place("base_1", [0, 0.25, 0], [1, 0.5, 1])]},
        "bearing": {
            "id": "bearing",
            "placements": [_place("rotor", [0, 0.6, 0], [0.5, 0.2, 0.5])],
            "joint": {"parent": "base", "type": "spin", "axis": "Y", "origin": [0, 0.5, 0]},
        },
        "tip": {
            "id": "tip",
            "placements": [_place("link", [0, 0.65, 1], [0.1, 0.1, 2])],
            "joint": {
                "parent": "bearing",
                "type": "hinge",
                "axis": "X",
                "origin": [0, 0.65, 0],
                "range": [-30, 30],
            },
        },
        "post": {"id": "post", "placements": [_place("post_1", [1.0, 0.5, 0], [0.2, 1, 0.2])]},
    }


def test_repeated_motion_uses_independent_supports_in_preview_and_delivery(tmp_path):
    from component_fixtures import make_box_glb

    from core_daemon import assembly_interfaces, component_assembly
    from core_daemon.workflow.model3d import deliver_steps

    def comp(name, coords, size, **options):
        return plan.normalise_part(
            {
                "id": name,
                "description": "fixture",
                "formType": "hard_surface",
                "drawingMethod": "picture",
                "details": ["body"],
                "placements": [_place(f"{name}_{i}", xyz, size) for i, xyz in enumerate(coords, 1)],
                **options,
            }
        )

    a = comp("left", [[0, 0.5, 0]], [2, 1, 2])
    b = comp("right", [[2, 0.5, 0]], [2, 1, 2])
    c = comp(
        "turn",
        [[0, 1.25, 0], [2, 1.25, 0]],
        [0.6, 0.5, 0.6],
        joint={"parent": "left", "type": "spin", "origin": [0, 1, 0], "axis": "Y", "parents": ["left", "right_1"]},
    )
    parts = {x["id"]: x for x in (a, b, c)}
    plan.check_parts([a, b, c], 4)
    assert ac.envelopes(parts)["turn_2"]["parent"] == "right_1"
    assert not ac.distant_bearings(parts, 4)
    src = make_box_glb(tmp_path / "block.glb", size=(1.0, 1.0, 1.0))
    state = {
        "components": parts,
        "order": list(parts),
        "targetLength": 4,
        "modulePlan": {"jointAxes": "local"},
        "built": {k: {"glbPath": str(src)} for k in parts},
    }
    items, owners, missing = assemble.assembly_items(state)
    assert not missing
    path = tmp_path / "pair.glb"
    component_assembly.assemble_components(items, path)
    state["assembly"] = {"owners": owners}
    fallback = deliver_steps._collect_declared_joints(state)
    assert fallback["turn_2"]["parent"] == "right_1"
    assert fallback["turn_2"]["origin"] == pytest.approx([2, 1, 0])
    report = assembly_interfaces.check_assembly_interfaces(
        path, assemble.interface_manifest(state), owners
    )
    assert report["ok"], report["sendBacks"]
    state["interfaces"] = report
    specs = deliver_steps._collect_declared_joints(state)
    assert specs["turn_2"]["parent"] == "right_1"
    assert specs["turn_2"]["origin"] == pytest.approx([2, 1, 0])
    c["placements"][1]["jointParent"] = "left"
    assert "turn_2" in ac.distant_bearings(parts, 4)[0]
    for invalid in ("unknown_parent", "turn_2", 42):
        c["placements"][1]["jointParent"] = invalid
        with pytest.raises(ValueError):
            plan.check_parts([a, b, c], 4)
    del c["placements"][1]["jointParent"]
    state["assembly"]["glbPath"] = str(path)
    report = assembly_interfaces.check_assembly_interfaces(
        path, assemble.interface_manifest(state), owners
    )
    assert not report["ok"]
    ctx = SimpleNamespace(check_cancelled=lambda: None)
    result = placement_fit.resolve_supports(state, report, ctx)
    assert result["interfaces"]["ok"]
    assert result["history"][0]["jointParents"] == {"turn_2": {"before": "left_1", "after": "right_1"}}
    assert result["components"]["turn"]["placements"][1]["jointParent"] == "right_1"
    assert "jointParent" not in c["placements"][1]
    c["placements"][1]["jointParent"] = "left"
    assert not placement_fit.resolve_supports(state, report, ctx)
    del c["placements"][1]["jointParent"]
    report["bearingContacts"].append({"nodes": ["turn_2", "another"], "state": "touching", "distance": 0})
    assert not placement_fit.resolve_supports(state, report, ctx)


def test_mount_moves_keep_complete_hierarchy_rigid_and_carry_pivots_once():
    rows = [
        {"name": "hinge", "parent": "base", "verified": True, "hits": [], "origin": [1, 2, 3]},
        {"name": "arm", "parent": "hinge", "verified": True, "hits": [], "origin": [2, 2, 3]},
    ]
    report = {
        "clearanceStatus": "ready",
        "seats": [["support", "base"]],
        "joints": {"joints": rows},
        "interfaceChecks": [{"nodes": ["support", "base"], "ok": False}],
    }
    step = [0, 0, 0.1]
    rigid = {k: step for k in ("base", "arm", "hinge")}
    assert placement_fit._draft_constraints(report, {"base": step, "hinge": step}, {}) is None
    assert placement_fit._draft_constraints(report, {**rigid, "arm": [0, 0, 0.09]}, {}) is None
    draft = placement_fit._draft_constraints(report, rigid, {})
    assert [r["origin"] for r in draft["joints"]["joints"]] == [[1, 2, 3.1], [2, 2, 3.1]]
    assert rows[0]["origin"] == [1, 2, 3]
    assert placement_fit._draft_constraints(report, rigid, {"hinge": {"after": "elsewhere"}}) is None


def test_joint_constraints_propose_only_a_measured_obstacle_and_verify_the_new_file():
    hit = {"with": "post"}
    moving = {
        "name": "hinge",
        "parent": "seat",
        "verified": True,
        "hits": [hit],
        "axis": [0, 1, 0],
        "type": "hinge",
        "declaredRange": [-5, 8],
        "origin": [2.0, 1.0, 0.5],
    }
    report = {
        "ok": False,
        "clearanceStatus": "ready",
        "seats": [["seat", "leg"]],
        "joints": {"joints": [moving]},
        "interfaceChecks": [{"nodes": ["hinge", "seat"], "jointCheck": moving, "ok": False}],
    }
    assert placement_fit._draft_constraints(report, {"leg": [0, 0, 0.01]}, {}) is None
    assert placement_fit._draft_constraints(report, {"post": [0, 0, 0.01], "seat": [0, 0, 0.01]}, {}) is None
    draft = placement_fit._draft_constraints(report, {"post": [0, 0, 0.01]}, {})
    assert draft is not None and not draft["ok"]
    origin = np.array([1.0, 0.0, 0.0])
    assert not placement_fit.verified_frame(draft, report, origin, 2.0)
    success = {**moving, "origin": [2.0, 2.0, 1.0], "hits": []}
    result = {"ok": True, "clearanceStatus": "ready", "joints": {"joints": [success]}}
    assert placement_fit.verified_frame(draft, result, origin, 2.0)
    for error in [
        {"hits": [hit]},
        {"parent": "leg"},
        {"axis": [0, 0, 1]},
        {"declaredRange": [-5, 2]},
        {"origin": [2, 2, 0.9]},
        {"verified": False},
    ]:
        assert not placement_fit.verified_frame(
            draft, {**result, "joints": {"joints": [{**success, **error}]}}, origin, 2.0
        )
    assert report["joints"]["joints"][0] == moving


def test_motion_margin_keeps_verified_ranges_and_moves_the_whole_branch(monkeypatch):
    from core_daemon import joints

    hinge = {
        "name": "arm",
        "type": "hinge",
        "origin": [2, 1, 0.5],
        "axis": [0.0, 1.0, 0.0],
        "declaredRange": [-10, 10],
        "range": [-10, 10],
        "parent": "base",
        "method": "solid",
        "verified": True,
        "hits": [],
    }
    follower = {**hinge, "name": "tip", "origin": [2, 2, 0.5], "parent": "arm"}

    def probe(t):
        return {"base": joints.GRAZE * 0.8 if t == -5 else 0, "neighbour": 0}

    peak = joints._margin(hinge, probe)
    assert peak == {"with": "base", "at": -5.0, "peakPct": round(0.8 * joints.GRAZE, 5)}
    assert joints._margin(hinge, lambda t: {"base": joints.GRAZE * 0.2}) is None
    assert joints._margin(hinge, lambda t: {"base": joints.GRAZE * 1.2}) is None
    assert joints._margin({**hinge, "type": "slide"}, probe) is None
    assert joints._scan(hinge, probe, joints.GRAZE) == ([-10, 10], [], set())
    block = {"joints": [hinge, follower], "motionMargins": {"arm": peak}}
    report = {"joints": block, "contacts": {"toleranceM": 0.01}}
    bodies = dict.fromkeys(("base", "arm", "tip", "neighbour"))
    change = np.array([0.03, 0, 0.01])
    monkeypatch.setattr(placement_fit, "_moving_repair", lambda *a, **kw: {"tip": change, "arm": change})
    adjusted, moves = placement_fit._reserve_motion(report, bodies, {}, lambda: None)
    assert moves.keys() == {"tip", "arm"}
    for before, after in zip(block["joints"], adjusted["joints"]["joints"]):
        assert after == {**before, "origin": np.add(before["origin"], change).tolist()}
    assert hinge["origin"] == [2, 1, 0.5] and follower["origin"] == [2, 2, 0.5]
    assert placement_fit._reserve_motion(report, bodies, {"base": change}, lambda: None)[0] is report
    follower["hits"] = [{"with": "neighbour"}]
    assert placement_fit._reserve_motion(report, bodies, {}, lambda: None)[0] is report
    follower["hits"] = []
    peak["with"] = "neighbour"
    assert placement_fit._reserve_motion(report, bodies, {}, lambda: None)[0] is report


def test_repair_distance_bound_is_stable_at_machine_precision():
    limit = 0.75
    moves = {
        "edge": [np.nextafter(limit, np.inf), 0, 0],
        "safe": [0, 0, -0.05],
        "long": [limit + 1.0e-10, 0, 0],
        "invalid": [np.nan, 0, 0],
    }
    out = placement_fit._bounded_changes(moves, limit)
    assert out.keys() == {"edge", "safe"}
    assert out["safe"] == moves["safe"]
    assert 0 < np.linalg.norm(out["edge"]) <= limit
    np.testing.assert_allclose(out["edge"], moves["edge"], rtol=1.0e-14)


def test_native_tree_reuse_requires_pure_translation_and_witnesses_in_world():
    import manifold3d as md

    from core_daemon import mesh_clearance as mc

    shape = md.Manifold.sphere(1, 48).to_mesh64()
    points = shape.vert_properties[:, :3].copy()

    def at(x, vertices=points):
        return mc._Part([SimpleNamespace(points=vertices + [x, 0, 0], indices=shape.tri_verts)])

    with mc.inspection() as cache:
        a, b, c = at(0), at(3), at(7)
        assert a.key != b.key and "translated" in cache["geometry"][b.key]
        result = mc._pair(b, c, 0.001)
        assert result["distance"] == pytest.approx(2)
        np.testing.assert_allclose(np.array(result["points"])[:, 0], [4, 6], atol=1e-6)
        assert mc._pair(a, c, 0.001)["distance"] == pytest.approx(5)
        assert mc._pair(a, at(1.5), 0.001)["state"] == "penetrating"
        changed = points.copy()
        changed[10, 1] += 0.00001
        d = at(3, changed)
        assert "translated" not in cache["geometry"][d.key]


def test_persistent_contact_contract_without_session_directory(tmp_path):
    import json

    from core_daemon.workflow.model3d import delivery_checks

    parts = _layout()
    parts["post"]["mountOn"] = ["base"]
    state = {
        "order": list(parts),
        "components": parts,
        "targetLength": 3,
        "modulePlan": {"jointAxes": "local"},
        "manifestPath": str(tmp_path / "gone.json"),
    }
    portable = delivery_checks.contract(state)
    objects = {c["id"]: c for c in portable["components"]}
    assert objects["post"]["interfaces"] == [{"neighbourId": "base", "source": "declared"}]
    assert objects["tip"]["interfaces"][0]["joint"]["range"] == [-30, 30]
    original = [_place("post_1", [0.4, 0.5, 0], [0.2, 1, 0.2])]
    (tmp_path / "gone.json").write_text(
        json.dumps(
            {
                "components": [
                    {
                        "id": "post",
                        "placements": original,
                        "interfaces": [{"source": "bounds", "neighbourId": "base"}],
                    }
                ]
            }
        )
    )
    post = delivery_checks.contract(state)["components"][0]
    assert post["plannedPlacements"] == original
    assert post["placements"][0]["centerYUp"] != original[0]["centerYUp"]
    assert post["interfaces"][-1]["source"] == "declared"


def test_local_axes_and_full_motion_reservations_include_child_and_opposite_poses():
    parts = _layout()
    sweep = ac.envelopes(parts)["rotor"]
    assert sweep["members"] == ["link", "rotor"]
    assert "post_1" in sweep["nearby"] and "base_1" not in sweep["nearby"]
    low, high = sweep["box"]
    assert low[0] <= -2 and high[0] >= 2 and high[2] >= 2 and low[2] <= -2

    # Host and child workers receive matching local mount coordinates.
    parts["bearing"]["placements"][0]["mirrorX"] = True
    sweeps = ac.envelopes(parts)
    base = module_plan._mount_frame(parts["base"], parts, sweeps)
    bearing = module_plan._mount_frame(parts["bearing"], parts, sweeps)
    assert base["bearingLocal"]["rotor"] == [[0, 50, 0], [0, -1, 0]]
    assert bearing["hostBoundsLocal"]["base_1"][1][1] == -50
    assert bearing["bearingLocal"]["link"] == [[0, 25, 0], [-1, 0, 0]]
    assert "post_1" not in bearing["hostBoundsLocal"]
    p = _place("other", [0, 0, 0], [1, 1, 1], 90)
    np.testing.assert_allclose(ac.joint_axis(parts["tip"], p), [0, 0, -1], atol=1.0e-8)
    np.testing.assert_allclose(ac.joint_axis(parts["bearing"], {**p, "mirrorX": True}), [0, -1, 0], atol=1.0e-8)


def test_oriented_contacts_distinguish_neighbour_envelopes_and_mounts():
    first = _place("left", [0, 0, 0], [3, 1, 0.2], 45)
    second = _place("right", [0.21, 0, 0.21], [3, 1, 0.2], 45)
    assert ac.signed_gap(first, second) > 0.09
    row = {"nodes": ["left", "right"], "state": "clear", "distance": 0.1}
    owners = {"left": "a", "right": "b"}
    checks = ac.extra_checks({"pairs": [row], "status": "ready"}, owners, set(), [], 0.01, 15)
    assert checks[0]["gapM"] == pytest.approx(0.1)
    row.update(state="penetrating", distance=0.0, smallerVolumePct=28)
    assert ac.extra_checks({"pairs": [row], "status": "ready"}, owners, set(), [], 0.01, 15)
    assert not ac.extra_checks({"pairs": [row], "status": "ready"}, owners, {frozenset(("a", "b"))}, [], 0.01, 15)


def test_instance_local_repair_preserves_pivot_motion_and_other_replicas():
    parts = _layout()
    parts["tip"]["placements"].append(_place("tip_2", [0, 0.65, -1], [0.1, 0.1, 2], 180))
    moved = placement_fit.moved_components(parts, {"link": [0.02, 0, 0.1]})["tip"]
    assert moved["joint"]["range"] == [-30, 30]
    np.testing.assert_allclose(moved["joint"]["origin"], [0.02, 0.65, 0.1])
    np.testing.assert_allclose(assemble._placement_pivot(moved, moved["placements"][1]), [0, 0.65, 0], atol=1.0e-7)
    assert parts["tip"]["joint"]["origin"] == [0, 0.65, 0]
    assert "pivotYUp" not in parts["tip"]["placements"][0]


def test_auto_review_budget_is_per_member_including_previous_module_repairs(tmp_path):
    verdict = {
        "accept": False,
        "issues": [{"componentId": i, "from": "shape", "what": "repair", "priority": "critical"} for i in ("base", "post")],
    }
    state = {
        "components": _layout(),
        "modulePlan": {"capacity": 6},
        "reviewRound": 1,
        "built": {"base": {"attempts": 3}, "post": {"attempts": 1}},
        "verdict": verdict,
    }
    with run_context(FakeStore(tmp_path), max_rework=2):
        assert assemble.judge_highpoly(state)["selectedParts"] == ["post"]
        # A run that counts its reworks goes by that count, whichever review sent the part back.
        assert assemble.judge_highpoly({**state, "reworks": {"post": 2}})["selectedParts"] == ["base"]
        state["built"]["post"]["attempts"] = 3
        assert assemble.judge_highpoly(state) == {"action": "approve"}
        assert not assemble.apply_highpoly(state, {"action": "approve"})["passed"]


def test_preserves_declared_task_boundaries_regardless_of_worker_count():
    parts = _layout()
    for key in ("one", "two", "three", "four", "five"):
        parts[key] = {**parts["post"], "id": key, "details": [f"trim{n}" for n in range(6)]}
    rows = {cid: {"component": c} for cid, c in parts.items()}
    groups = {"module": rows, **{k: {k: {"component": parts["post"]}} for k in ("x", "y", "z")}}
    jobs = module_plan._assignments(groups, {"titles": {k: k for k in groups}, "capacity": 6})
    assert jobs == module_plan._assignments(groups, {"titles": {k: k for k in groups}, "capacity": 1})
    assert [key for key, _, _ in jobs] == list(groups)
    assert set.union(*(set(row) for _, _, row in jobs)) == set(rows) | {"x", "y", "z"}
    assert any({"tip", "bearing", "base"} <= set(row) for _, _, row in jobs)
    assert sum(len(row) for _, _, row in jobs) == len(rows) + 3
    assert len(jobs[0][2]) > 1


def test_mount_on_becomes_a_real_interface_not_an_embed_exemption():
    parts = _layout()
    parts["post"]["mountOn"] = ["base"]
    for k, row in parts.items():
        row["label"] = k
    manifest = plan.component_set({"components": parts, "order": list(parts), "targetLength": 2.0})
    post = next(c for c in manifest["components"] if c["id"] == "post")
    assert len(post["interfaces"]) == 1
    iface = post["interfaces"][0]
    assert iface["neighbourId"] == "base" and iface["source"] == "declared"
    assert iface["attachPointYUp"] == [0.7, 0.25, 0.0]
    assert iface["attachNormalYUp"] == [-1.0, 0.0, 0.0]
    assert iface["matingShape"] == "flat_seam"
    assert iface["matingSizeM"] == [0.5, 0.2]
    assert post["embedIn"] == []


def test_tilt_works_across_pivots_blockout_local_axes_and_native_basis():
    from core_daemon.component_assembly import placement_rotation
    from core_daemon.workflow.model3d import blockout

    p = {**_place("tip", [4.0, 3.0, 2.0], [0.3, 0.25, 0.73], 63), "rotationXDeg": -24, "rotationZDeg": 11}
    axes = placement_rotation(p)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(np.sort(ac.corners(p), axis=0), np.sort(blockout.box_corners([p])[0], axis=0))
    np.testing.assert_allclose(ac.joint_axis(_layout()["tip"], p), axes[:, 0])
    a = _layout()["tip"]
    q = a["placements"][0]
    local = np.subtract(a["joint"]["origin"], q["centerYUp"]) / q["sizeYUp"]
    np.testing.assert_allclose(assemble._placement_pivot(a, p), p["centerYUp"] + axes @ (local * p["sizeYUp"]))


def test_nested_exchange_pivots_and_travel_are_parent_relative():
    from core_daemon import component_assembly as ca

    nodes = [
        {"name": name, "translation": list(p)}
        for name, p in zip(["base", "rotor", "arm"], [(4, 1, 1), (5, 2, 3), (6, 3, 5)])
    ]
    doc = {"nodes": nodes, "scenes": [{"nodes": [0, 1, 2]}]}
    specs = {
        "arm": {"parent": "rotor", "type": "slide", "axis": "Z", "range": [-0.15, 0.25]},
        "rotor": {"parent": "base", "type": "spin", "axis": "Y"},
    }
    ca.bind_assembly_joints(doc, specs)
    assert doc["scenes"][0]["nodes"] == [0] and nodes[0]["children"] == [1] and nodes[1]["children"] == [2]
    assert nodes[1]["translation"] == [1, 1, 2]
    assert nodes[2]["translation"] == [1, 1, 2]
    assert nodes[2]["extras"]["studioJoint"]["declaredRange"] == [-0.15, 0.25]
    with pytest.raises(ValueError):
        ca.bind_assembly_joints(doc, specs)


def test_support_hull_uses_tilted_faces_without_losing_extreme_vertices():
    from scipy.spatial import ConvexHull

    from core_daemon import collider_decomp as cd

    angle = np.arange(64) * np.pi / 32
    cloud = np.vstack(
        [
            np.column_stack((r * np.cos(angle), r * np.sin(angle), np.full_like(angle, h)))
            for r, h in ((1.0, 0.0), (0.77, 1.5), (0.06, 7.0))
        ]
    )
    p = {**_place("test", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 32), "rotationXDeg": 17.0}
    cloud = cloud @ ac.frame(p)[1].T
    vertices, volume = cd.bounded_convex_hull(cloud)
    hull = ConvexHull(vertices)
    assert len(vertices) <= 64 and cd._hull_face_count(hull) <= 64
    assert (cloud @ hull.equations[:, :3].T + hull.equations[:, 3]).max() < 1.0e-7
    assert volume < 1.1 * ConvexHull(cloud).volume
