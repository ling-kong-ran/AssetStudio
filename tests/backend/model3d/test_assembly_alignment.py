"""Explicit targets, free coordinates, pivots and independent placement evidence."""
from copy import deepcopy

import pytest

from core_daemon import assembly_alignment as aa
from core_daemon.workflow.model3d import placement_fit, plan


def placed(key, center):
    return {"id": key, "centerYUp": list(center), "sizeYUp": [.1, .1, .1]}


def layouts():
    return {"member": {"id": "member", "embedIn": [], "placements": [placed("a", (.8, .7, .1))]},
            "host": {"id": "host", "embedIn": [], "placements": [placed("b", (.1, .3, .2)),
                                                                  placed("c", (.4, .2, .3))]}}


def point(target):
    return dict(kind="point", target=target, local=[0, 0, 0], remote=[0, 0, 0], offsetM=[0, 0, 0])


def rule(free, *mates):
    return {"a": {"free": list(free), "mates": list(mates)}}


def test_point_locks_propagate_both_ways_but_do_not_fix_rotations_or_unanchored_cycles():
    spec = {**rule("yz", point("b")), "c": {"free": ["x"], "mates": [point("a")]}}
    assert aa.fixed_poses(spec) == {"a", "b", "c"}
    spec["b"] = {"free": ["y"], "mates": [point("c")]}
    assert not aa.fixed_poses(spec)
    spec["c"]["free"] = []
    assert aa.fixed_poses(spec) == {"a", "b", "c"}
    spec["a"]["free"].append("rotationXDeg")
    assert aa.fixed_poses(spec) == {"b", "c"}
    spec["b"]["mates"][0]["kind"] = "axis"
    assert aa.fixed_poses(spec) == {"c"}


def test_only_a_verified_locked_hull_can_defer_local_boxes_to_mesh_review():
    from core_daemon.store import Problem
    from core_daemon.workflow.model3d import blockout

    parts = layouts()
    parts["member"]["fitting"] = rule("xyz", point("b"))
    parts["host"]["placements"].pop()
    parts["member"]["placements"][0]["centerYUp"] = [.1, .3, .2]
    block = {"passed": False, "verifyGeometry": True, "hull": {"iou": .86},
             "layout": {"focus": ["a"], "blockers": []}}
    state = {"components": parts, "order": list(parts), "blockout": block,
             "history": [{"node": "blockout", "passed": False}]}
    assert blockout.judge_blockout(state) == {"action": "fallback"}
    block["layout"]["blockers"] = ["invalid opening"]
    with pytest.raises(Problem, match="invalid opening"):
        blockout.judge_blockout(state)
    block["layout"]["blockers"] = []
    block["hull"] = None
    assert blockout.judge_blockout(state) == {"action": "replan"}
    block["hull"] = {"iou": .86}
    parts["member"]["fitting"]["a"]["free"].append("rotationYDeg")
    assert blockout.judge_blockout(state) == {"action": "replan"}


def test_explicit_point_solver_preserves_offset_mirror_and_only_updates_correct_joint():
    parts = layouts()
    parts["host"]["placements"][1].update(mirrorX=True, rotationYDeg=90)
    parts["member"]["joint"] = {"type": "hinge", "origin": [.85, .7, .1]}
    parts["member"]["fitting"] = rule("xyz", dict(point("c"), remote=[.5, 0, 0], offsetM=[.02, .1, 0]))
    copy = deepcopy(parts)
    changed = placement_fit.constrain(parts, 2)
    assert list(changed) == ["member"] and copy == parts
    assert changed["member"]["placements"][0]["centerYUp"] == pytest.approx([.4, .3, .37])
    assert changed["member"]["joint"]["origin"] == pytest.approx([.45, .3, .37])
    parts["host"]["placements"].reverse()
    assert placement_fit.constrain(parts, 2) == changed
    assert placement_fit.constrain({**parts, **changed}, 2) == {}


def test_coupled_plane_and_axis_preserve_unconstrained_coordinates():
    parts = layouts()
    plane = dict(point("b"), kind="plane", direction=[1, 0, 0], targetDirection=[0, 0, 1])
    axis = dict(point("c"), kind="axis", direction=[0, 0, -1], targetDirection=[1, 0, 0])
    parts["member"]["fitting"] = rule(["y", "z", "rotationYDeg"], plane, axis)
    parts["host"]["fitting"] = {"c": {"free": ["z"], "mates": []}}
    out = aa.solve(parts, 2.)
    assert out["a"]["centerYUp"] == pytest.approx([.8, .2, .2])
    assert out["a"]["rotationYDeg"] == pytest.approx(-90)
    assert out["c"]["centerYUp"] == pytest.approx([.4, .2, .2])
    assert "b" not in out


def test_unspecified_and_locked_parts_never_snap():
    parts = layouts()
    assert not aa.solve(parts, 2)
    parts["member"]["fitting"] = rule([], point("b"))
    with pytest.raises(ValueError, match="locked"):
        aa.solve(parts, 2)
    parts["member"]["fitting"] = rule("xyz", point("b"), point("c"))
    with pytest.raises(ValueError, match="Conflicting"):
        aa.solve(parts, 2)
    parts["member"]["fitting"] = rule("xyz", point("b"))
    del parts["host"]["placements"][0]
    with pytest.raises(ValueError, match="target"):
        aa.solve(parts, 2)


def test_projection_preserves_free_tangents_and_user_offset_through_plan():
    parts = layouts()
    parts["member"]["fitting"] = rule("x", dict(point("b"), kind="projection", targetDirection=[1, 0, 0],
                                                 offsetM=[.17, 0, 0]))
    rows = list(parts.values())
    plan.check_parts(rows, 2)
    assert rows[0]["placements"][0]["centerYUp"] == pytest.approx([.27, .7, .1])


def test_fitted_coordinates_are_validated_as_submitted():
    parts = layouts()
    parts["member"]["fitting"] = rule("x", dict(point("b"), kind="projection", targetDirection=[1, 0, 0]))
    solved = {**parts, **placement_fit.constrain(parts, 2)}
    plan.check_fit(solved, deepcopy(solved), 2)
    with pytest.raises(ValueError, match="locked"):
        plan.check_fit(solved, parts, 2)
    change = deepcopy(solved)
    change["member"]["placements"][0]["centerYUp"][1] += .01
    with pytest.raises(ValueError, match="locked y"):
        plan.check_fit(solved, change, 2)


@pytest.mark.parametrize(("mode", "shift", "expected"), [
    ("gap", .14, True), ("gap", .15, False), ("gap", .1, False),
    ("touch", .1, True), ("touch", .13, False), ("touch", .07, False),
    ("embed", .08, True), ("embed", .14, False),
])
def test_surface_relation_requires_both_the_datum_and_actual_mesh(tmp_path, mode, shift, expected):
    from component_fixtures import make_box_glb
    from core_daemon import component_assembly, assembly_interfaces, assembly_constraints, mesh_clearance

    asset = make_box_glb(tmp_path / "cube.glb", size=(1., 1., 1.))
    path = tmp_path / "scene.glb"
    a, b = placed("a", (shift, 0., 0.)), placed("b", (0., 0., 0.))
    mate = dict(point("b"), offsetM=[shift, 0, 0], surface=mode)
    if mode == "gap":
        mate["gapM"] = .04
    parts = {"owner": {"id": "owner", "placements": [a], "fitting": rule("x", mate)},
             "fixed": {"id": "fixed", "placements": [b]}}
    manifest = {"components": list(parts.values()), "targetLengthM": .3}
    owners = {"a": "owner", "b": "fixed"}
    component_assembly.assemble_components([{**p, "path": str(asset)} for p in (a, b)], path)
    missing, = assembly_constraints.mating_checks(aa.rules(parts), {"a": a, "b": b}, owners, .3, {}, .001)
    assert missing["errorM"] == 0 and not missing["ok"]
    with mesh_clearance.inspection():
        result = assembly_interfaces.check_assembly_interfaces(path, manifest, owners)
        assert result["ok"] is expected, result
        contact, = [row for row in result["interfaceChecks"] if row.get("surface") == mode]
        assert contact["ok"] is expected and contact["errorM"] == 0
        contact["ok"] = not expected
        again = assembly_interfaces.check_assembly_interfaces(path, manifest, owners)
        assert again["ok"] is expected and len(again["reusedPairs"]) == 1


def test_moving_one_instance_does_not_invalidate_a_different_contact_pair(tmp_path):
    from component_fixtures import make_box_glb
    from core_daemon import component_assembly, assembly_interfaces, mesh_clearance

    asset = make_box_glb(tmp_path / "cube.glb", size=(1., 1., 1.))
    output = tmp_path / "scene.glb"
    places = [placed(k, (i * .1, 0., 0.)) for i, k in enumerate("abc")]
    manifest = {"physicalMounts": True, "targetLengthM": .3,
                "components": [{"id": p["id"], "placements": [p]} for p in places]}

    def measure():
        component_assembly.assemble_components([{**p, "path": str(asset)} for p in places], output)
        return assembly_interfaces.check_assembly_interfaces(output, manifest, {key: key for key in "abc"})

    with mesh_clearance.inspection():
        assert measure()["ok"]
        places[2]["centerYUp"][1] += .01
        result = measure()
        assert result["ok"] and sorted(map(sorted, result["reusedPairs"])) == [["a", "b"]]
