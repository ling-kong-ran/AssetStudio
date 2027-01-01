"""Joints: the declaration, the motion sweep, the free re-check, the delivery gate and joints.json."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import manifold3d as md
import numpy as np
import pytest
from fastapi.testclient import TestClient
from joint_fixtures import box, chest, write_glb
from PIL import Image
from test_single_asset import _sheet

from core_daemon import game_asset, joints, model_library, single_asset
from core_daemon.api import create_app
from core_daemon.game_asset import build_game_asset
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.motion_edit import _load_glb
from core_daemon.presets import store as preset_store
from core_daemon.store import Problem, Store, file_digest

LID = {"type": "hinge", "axis": "X", "range": [-100, 0], "parent": "Body"}


def _check(path, declaration, **kw):
    return joints.check(path, joints.declare(declaration, joints.part_names(path)), **kw)


def _by_name(block):
    return {r["name"]: r for r in block["joints"]}


def _chest_parts():
    return {"Body": (box((-.3, 0, -.2), (.3, .3, .2)), (0, 0, 0)),
            "Lid": (box((-.3, .3, -.2), (.3, .36, .2)), (0, .3, -.2))}


WALL = {"Wall": (box((-.4, .3, -.5), (.4, 1, -.27)), (0, .3, -.4))}
SPIN_PIVOT = [3.0, -2.0, 4.0]
SCENES = {
    "hinge": lambda: ({**_chest_parts(), **WALL}, {"Lid": LID}),
    "wrong sign": lambda: (_chest_parts(), {"Lid": dict(LID, range=[0, 100])}),
    # The drawer front stands 1 cm proud, so its sides cross the body's front at rest and keep doing so as it comes
    # out, until it reaches the stop. Flush, the surfaces would first meet as it leaves, and that counts as a hit.
    "slide": lambda: ({"Body": (box((-.3, 0, -.2), (.3, .3, .2)), (0, 0, 0)),
                      "Drawer": (box((-.25, .03, -.18), (.25, .12, .21)), (0, .075, .2)),
                      "Front": (box((-.4, 0, .35), (.4, .3, .5)), (0, 0, .4))},
                     {"Drawer": {"type": "slide", "axis": "Z", "range": [0, .3]}}),
    "spin": lambda: ({"Bar": (box((1, -2.125, 3.9), (5, -1.875, 4.1)), SPIN_PIVOT),
                     "Center": (md.Manifold.cylinder(.8, .08, circular_segments=36, center=True).translate(SPIN_PIVOT),
                                SPIN_PIVOT),
                     "Stop": (box((2.9, -.65, 3.9), (3.1, -.35, 4.1)), (3, -.5, 4))},
                     {"Bar": {"type": "spin", "axis": "Z"}}),
    "chain": lambda: ({**_chest_parts(),
                       # The latch straddles the lid and the body at rest and leaves the body as the lid opens.
                       "Latch": (box((-.04, .28, .18), (.04, .35, .23)), (0, .33, .2)),
                       "Arm": (md.Manifold.cylinder(.04, .03, circular_segments=24).rotate((-90, 0, 0))
                               .translate((0, .36, .05)), (0, .38, .05)),
                       # Only the tip on top of the arm reaches the stop behind the open lid.
                       "Tip": (box((-.02, .4, .03), (.02, .44, .07)), (0, .42, .05)),
                       "Stop": (box((-.1, .5, -.4), (.1, .6, -.29)), (0, .55, -.35))},
                      {"Lid": dict(LID, range=[-90, 0]), "Latch": {"type": "fixed", "parent": "Lid"},
                       "Arm": {"type": "spin", "axis": "Y", "parent": "Lid"}, "Tip": {"type": "fixed", "parent": "Arm"}}),
    # The lid carries a pin on its hinge line, through two knuckles beside the body and along the body's top rear
    # edge: it crosses them at rest and all the way round, and only the wall behind is struck.
    "seated pin": lambda: ({"Body": (box((-.3, 0, -.2), (.3, .3, .2)) + box((.31, .28, -.22), (.34, .32, -.18))
                                     + box((-.34, .28, -.22), (-.31, .32, -.18)), (0, 0, 0)),
                            "Lid": (box((-.3, .3, -.2), (.3, .36, .2)) + md.Manifold.cylinder(
                                .72, .01, circular_segments=24, center=True).rotate((0, 90, 0)).translate((0, .3, -.2)),
                                    (0, .3, -.2)),
                            **WALL},
                           {"Lid": LID}),
}


def _solve(tmp_path, scene):
    parts, declared = SCENES[scene]()
    return _check(write_glb(tmp_path / "scene.glb", parts), declared)


def test_hinge_that_opens_clear_and_one_that_turns_into_the_body(tmp_path):
    glb = chest(tmp_path / "chest.glb")
    block = _check(glb, {"Lid": LID}, poses=tmp_path / "poses.jpg")
    lid = _by_name(block)["Lid"]
    assert block["status"] == "ready" and block["ready"] and not block["warnings"]
    assert lid["verified"] and lid["hits"] == [] and lid["range"] == lid["declaredRange"] == [-100, 0]
    assert lid["axis"] == [1, 0, 0] and lid["origin"] == pytest.approx([0, .3, -.2]) and lid["parent"] == "Body"
    assert Path(block["posesPath"]).is_file()
    # The same hinge declared with the wrong sign drives the lid into the body at once.
    wrong = _check(glb, {"Lid": dict(LID, range=[0, 100])})
    lid = _by_name(wrong)["Lid"]
    assert not wrong["ready"] and wrong["status"] == "ready" and lid["verified"]
    assert lid["range"][0] == 0 and 0 <= lid["range"][1] < 5
    assert lid["hits"][0]["with"] == "Body" and lid["hits"][0]["from"] < 5 and lid["hits"][0]["to"] == 100
    assert any("range sign or the pivot is probably wrong" in w and "[-100, 0]" in w for w in wrong["warnings"])


def test_hinge_that_collides_partway_reports_its_clear_range(tmp_path):
    # Past upright the lid's top face swings behind the hinge line into the wall.
    block = _solve(tmp_path, "hinge")
    lid = _by_name(block)["Lid"]
    assert not block["ready"] and lid["verified"]
    assert -93 < lid["range"][0] < -89 and lid["range"][1] == 0
    hit = lid["hits"][0]
    assert hit["with"] == "Wall" and lid["range"][0] - 1 < hit["from"] < lid["range"][0] and hit["to"] == -100
    assert hit["at"] == -100 and hit["peakPct"] > joints.GRAZE
    assert any("Lid (hinge) hits Wall from" in w for w in block["warnings"])
    assert not any("probably wrong" in w for w in block["warnings"])


def test_only_a_range_that_was_not_asked_for_is_reduced_to_what_is_clear(tmp_path):
    chest_glb = write_glb(tmp_path / "chest.glb", {**_chest_parts(), **WALL})
    strict, asked, free = (_by_name(_check(chest_glb, {"Lid": {**LID, **extra}}))["Lid"]
                           for extra in ({}, {"asked": True}, {"asked": False}))
    for row in (strict, asked):
        assert row["hits"] and row["declaredRange"] == [-100, 0] and "narrowedFrom" not in row
    assert not free["hits"] and free["declaredRange"] == free["range"] == strict["range"]
    assert free["narrowedFrom"] == [-100, 0] and free["narrowedHits"] == strict["hits"]
    shipped, = joints.package([free])
    assert shipped["range"] == strict["range"] and shipped["declaredRange"] == [-100, 0] and shipped["asked"] is False
    # Nothing is left of a turn that is blocked at once: that stays a fault.
    chest_glb = write_glb(tmp_path / "wrong.glb", _chest_parts())
    stuck = _by_name(_check(chest_glb, {"Lid": {**LID, "range": [0, 100], "asked": False}}))["Lid"]
    assert stuck["hits"] and "narrowedFrom" not in stuck
    # A moved part may not lose any of it.
    assert joints.keeps_range(free, free) and joints.keeps_range(free, {**free, "range": [-100, 0]})
    assert not joints.keeps_range(free, {**free, "range": [free["range"][0] + 5, 0]})
    assert not joints.keeps_range(strict, free) and not joints.keeps_range(strict, {**strict, "declaredRange": [-50, 0]})
    with pytest.raises(Problem):
        _check(chest_glb, {"Lid": {**LID, "asked": "no"}})


def test_every_joint_of_a_large_model_is_checked_and_the_picture_says_what_it_leaves_out(tmp_path):
    keys = {f"Key_{i}": (box((.1 * i, 0, 0), (.1 * i + .05, .1, .1)), (.1 * i, 0, 0)) for i in range(60)}
    block = _check(write_glb(tmp_path / "keys.glb", keys), {name: {"type": "slide", "axis": "Y", "range": [0, .05]} for name in keys},
                   poses=tmp_path / "poses.jpg")
    assert len(block["joints"]) == 60 and block["ready"]
    assert ["6 of the 60 moving joints" in w for w in block["warnings"]] == [True]


def test_slide_and_spin(tmp_path):
    clear = _by_name(_check(chest(tmp_path / "chest.glb", extra=True), {
        # The drawer sits inside the solid body: overlap at rest is not a collision.
        "Drawer": {"type": "slide", "axis": "Z", "range": [0, .3]}, "Wheel": {"type": "spin", "axis": "X"}}))
    assert clear["Drawer"]["range"] == [0, .3] and clear["Wheel"]["range"] == [0, 360]
    assert all(clear[name]["verified"] and clear[name]["hits"] == [] for name in clear)
    # The drawer front reaches the stop after 0.14 m.
    drawer = _by_name(_solve(tmp_path, "slide"))["Drawer"]
    assert .13 < drawer["range"][1] < .145 and drawer["hits"][0]["with"] == "Front"
    turned = _by_name(_solve(tmp_path, "spin"))["Bar"]
    assert turned["declaredRange"] == [0, 360] and turned["verified"]
    # The axle sits in the bar at rest and keeps doing so; only the stop is struck, first near 90 degrees.
    assert {h["with"] for h in turned["hits"]} == {"Stop"} and 60 < turned["range"][1] < 90
    assert turned["hits"][0]["at"] == 90 and turned["hits"][-1]["at"] == 270


def test_parent_chain_moves_children_and_fixed_followers(tmp_path):
    parts, declared = SCENES["chain"]()
    glb = write_glb(tmp_path / "chain.glb", parts)
    specs = joints.declare(declared, joints.part_names(glb))
    assert [s["name"] for s in specs][:2] == ["Lid", "Latch"] and specs[-1] == {
        "name": "Tip", "type": "fixed", "parent": "Arm"}
    assert joints._group("Lid", specs) == {"Lid", "Latch", "Arm", "Tip"} and joints._group("Arm", specs) == {"Arm", "Tip"}
    by = _by_name(joints.check(glb, specs))
    assert [h["with"] for h in by["Lid"]["hits"]] == ["Stop"] and -90 < by["Lid"]["range"][0] < -45
    # Turned on its own the arm keeps the lid at rest and clears it.
    assert by["Arm"]["hits"] == [] and by["Arm"]["verified"] and by["Latch"] == {
        "name": "Latch", "type": "fixed", "parent": "Lid"}
    # Without the chain the lid moves alone: it runs into the arm left standing at rest and passes under the stop.
    struck = {h["with"] for h in _by_name(_check(glb, {"Lid": declared["Lid"]}))["Lid"]["hits"]}
    assert "Arm" in struck and "Stop" not in struck


def test_open_meshes_get_a_surface_sweep_and_what_cannot_be_checked_stays_unverified(tmp_path):
    shape = box((-.3, .3, -.2), (.3, .36, .2)).to_mesh64()
    glb = tmp_path / "open.glb"
    write_glb(glb, {"Body": (box((-.3, 0, -.2), (.3, .3, .2)), (0, 0, 0)),
                    "Lid": ((shape.vert_properties[:, :3], shape.tri_verts[:-1]), (0, .3, -.2))})
    block = _check(glb, {"Lid": dict(LID, range=[0, 100])}, poses=tmp_path / "poses.jpg")
    lid = _by_name(block)["Lid"]
    assert block["status"] == "ready" and not block["ready"] and Path(block["posesPath"]).is_file()
    assert lid["verified"] and lid["method"] == "surface" and lid["range"][0] == 0 and 0 <= lid["range"][1] < 5
    hit = lid["hits"][0]
    assert hit["with"] == "Body" and hit["to"] == 100 and hit["peakPct"] is None and hit["crossings"] > 0
    assert any("Lid (hinge) hits Body" in w and "triangle pairs" in w for w in block["warnings"])
    assert any("range sign or the pivot is probably wrong" in w for w in block["warnings"])
    timed = _by_name(_check(glb, {"Lid": LID}, seconds=0))["Lid"]
    assert not timed["verified"] and timed["reason"] == "time_budget" and "method" not in timed
    timed = _by_name(_check(chest(tmp_path / "c.glb"), {"Lid": dict(LID, range=[0, 100])}, seconds=0))["Lid"]
    assert not timed["verified"] and timed["reason"] == "time_budget"
    assert _by_name(joints.check(glb, [{"name": "Gone", "type": "spin", "axis": [0, 1, 0], "parent": None,
                                        "declaredRange": [0, 360]}]))["Gone"]["reason"] == "missing_part"
    # Coordinates that are not numbers leave nothing to sweep.
    bad = shape.vert_properties[:, :3].copy()
    bad[0] = np.nan
    bodies = {"Body": joints._Body([SimpleNamespace(points=box((-.3, 0, -.2), (.3, .3, .2)).to_mesh64()
                                                    .vert_properties[:, :3], indices=box((-.3, 0, -.2), (.3, .3, .2))
                                                    .to_mesh64().tri_verts)]),
              "Lid": joints._Body([SimpleNamespace(points=bad, indices=shape.tri_verts)])}
    record = dict(joints.declare({"Lid": LID}, ["Body", "Lid"])[0], origin=[0, .3, -.2])
    with pytest.raises(joints._Unknown, match="invalid_mesh"):
        joints._sweep(record, [record], bodies, float("inf"))


def _opened(parts):
    """The same parts with one triangle taken out of each, so none is a closed solid."""
    out = {}
    for name, (shape, pivot) in parts.items():
        mesh = shape.to_mesh64()
        out[name] = ((mesh.vert_properties[:, :3], mesh.tri_verts[:-1]), pivot)
    return out


@pytest.mark.parametrize("scene", SCENES)
def test_surface_sweep_of_opened_fixtures_agrees_with_the_solid_one(tmp_path, scene):
    parts, declared = SCENES[scene]()
    solid = _by_name(_check(write_glb(tmp_path / "closed.glb", parts), declared))
    surface = _by_name(_check(write_glb(tmp_path / "open.glb", _opened(parts)), declared))
    for name, closed in solid.items():
        if closed["type"] == "fixed":
            continue
        opened = surface[name]
        assert closed["method"] == "solid" and opened["method"] == "surface" and opened["verified"], opened
        lo, hi = closed["declaredRange"]
        step = joints.STEP_DEGREES if closed["type"] != "slide" else (hi - lo) / joints.SLIDE_STEPS
        assert opened["range"] == pytest.approx(closed["range"], abs=step), (closed["range"], opened["range"])
        assert {h["with"] for h in opened["hits"]} == {h["with"] for h in closed["hits"]}
    if scene == "seated pin":
        assert [h["with"] for h in solid["Lid"]["hits"]] == ["Wall"] and -93 < solid["Lid"]["range"][0] < -89


@pytest.mark.parametrize("bad, message", [
    ([], "maps part names"),
    ({"Nope": {"type": "spin", "axis": "X"}}, "not a part"),
    ({"Lid": {"type": "twist", "axis": "X"}}, "type is hinge"),
    ({"Lid": {"type": "spin", "axis": "X", "speed": 1}}, "unknown joint fields"),
    ({"Lid": {"type": "fixed"}}, "only takes a parent"),
    ({"Lid": {"type": "fixed", "parent": "Body", "axis": "X"}}, "only takes a parent"),
    ({"Lid": {"type": "spin", "axis": [0, 0, 0]}}, "not all zero"),
    ({"Lid": {"type": "spin", "axis": "W"}}, "not all zero"),
    ({"Lid": {"type": "spin", "axis": "X", "range": [0, 90]}}, "takes no range"),
    ({"Lid": {"type": "hinge", "axis": "X"}}, "range is"),
    ({"Lid": {"type": "hinge", "axis": "X", "range": [10, 20]}}, "range is"),
    ({"Lid": {"type": "hinge", "axis": "X", "range": [-200, 200]}}, "at most 360"),
    ({"Lid": {"type": "slide", "axis": "X", "range": [0, True]}}, "range is"),
    ({"Lid": {"type": "spin", "axis": "X", "parent": "Other"}}, "must be another part"),
    ({"Lid": {"type": "spin", "axis": "X", "origin": [0, 1]}}, "origin is a point"),
    ({"Lid": {"type": "spin", "axis": "X", "parent": "Body"}, "Body": {"type": "fixed", "parent": "Lid"}}, "form a loop"),
])
def test_declaration_is_validated(bad, message):
    with pytest.raises(Problem, match=message) as refused:
        joints.declare(bad, ["Body", "Lid"])
    assert refused.value.status == 422


def test_declaration_converts_the_modelling_frame_and_legacy_spin_axes():
    specs = joints.declare({"Lid": {"type": "hinge", "axis": "Y", "range": [-90, 0], "origin": [1, 2, 3]},
                            "Knob": {"type": "spin", "axis": [0, 3, 4], "parent": "Lid"},
                            "Drawer": {"type": "slide", "axis": "Z", "range": [-.2, .1], "origin": [5, 5, 5]}},
                           ["Lid", "Knob", "Drawer", "Wheel"], modelling=True, spin_axes={"Wheel": "Y"})
    by = {s["name"]: s for s in specs}
    assert by["Lid"]["axis"] == [0, 0, -1] and by["Lid"]["origin"] == [1, 3, -2]
    assert by["Knob"]["axis"] == pytest.approx([0, .8, -.6]) and "origin" not in by["Knob"]
    # A slide has no axis point, so a given origin is ignored.
    assert by["Drawer"]["axis"] == [0, 1, 0] and "origin" not in by["Drawer"]
    assert by["Wheel"] == {"name": "Wheel", "type": "spin", "axis": [0, 1, 0], "parent": None,
                           "declaredRange": [0, 360]}
    assert [s["name"] for s in specs].index("Knob") > [s["name"] for s in specs].index("Lid")
    with pytest.raises(Problem, match="both spin_axes and joints"):
        joints.declare({"Wheel": {"type": "spin", "axis": "X"}}, ["Wheel"], spin_axes={"Wheel": "Y"})


def test_package_ships_the_clear_range_and_records_the_declared_one():
    records = [
        {"name": "Lid", "type": "hinge", "axis": [1, 0, 0], "origin": [0, .3, -.2], "declaredRange": [-100, 0],
         "range": [-60, 0], "parent": "Body", "verified": True, "hits": [{"with": "Wall"}]},
        {"name": "Wheel", "type": "spin", "axis": [1, 0, 0], "origin": [0, 0, 0], "declaredRange": [0, 360],
         "range": [0, 360], "parent": None, "verified": False, "hits": [], "reason": "time_budget"},
        {"name": "Latch", "type": "fixed", "parent": "Lid"},
    ]
    assert joints.package(records) == [
        {"name": "Lid", "type": "hinge", "axis": [1, 0, 0], "origin": [0, .3, -.2], "range": [-60, 0],
         "declaredRange": [-100, 0], "parent": "Body", "verified": True},
        {"name": "Wheel", "type": "spin", "axis": [1, 0, 0], "origin": [0, 0, 0], "parent": None, "verified": False},
        {"name": "Latch", "type": "fixed", "parent": "Lid"},
    ]
    assert joints.status(records) == "partial" and joints.status([]) == "none"


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A single-concept job whose every preview builds the chest and passes the outline and review bars."""
    from core_daemon import model_critic, turnaround_check
    image = tmp_path / "concept.png"
    Image.new("RGB", (64, 64), "white").save(image)
    store = Store(tmp_path / "data")
    model = chest(tmp_path / "chest.glb")
    monkeypatch.setattr(store, "asset_path", lambda key: model)
    views = ("front", "side", "back", "top")
    monkeypatch.setattr(turnaround_check, "compare", lambda *a: {
        "ready": True, "verdict": "", "trustedViews": list(views), "sheetPath": str(image), "meanMatch": 95.0,
        "views": {view: {"match": 95.0, "iou": 95.0} for view in views}})
    monkeypatch.setattr(model_critic, "review", lambda *a: {
        "available": True, "shape": 8, "surface": 8, "clean": 8, "defects": [], "pass": True, "bar": 6, "seconds": 0})
    key = single_asset.create(store, {"reference": str(image), "quality": "quick", "articulated": True})["id"]
    single_asset.run(store, "asset_views", key, {"sheet_path": _sheet(tmp_path / "sheet.png")})
    builds = []

    def preview(**params):
        def build(script, controls, title):
            builds.append(script)
            return {"asset": {"id": "chest"}}, model
        return single_asset.run(store, "asset_preview", key, params, build)

    delivered = []
    lods = [{"level": 0, "triangles": 24, "target": 24000, "withinBudget": True, "sha256": file_digest(model)}]
    monkeypatch.setattr(game_asset, "build_game_asset", lambda *a, **k: delivered.append(k) or {
        "lods": lods, "path": str(model), "engineBundlePath": "engines.zip", "asset": {"id": "chest"}})
    return store, key, preview, builds, delivered


INVENTORY = {"Body": "the box", "Lid": "the slab on top"}
REVIEW = {"Body": "checked", "Lid": "checked"}


def _next_hint(store, key, state):
    """What the agent is told after the preview that led to `state`."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(single_asset, "run", lambda *a, **k: state)
        res = asyncio.run(create_compact_mcp(store).call_tool("model_3d", {
            "action": "asset_preview", "job_id": key, "params": {"joints": {"Lid": LID}}}))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)["nextHint"]


def test_joints_alone_are_checked_again_without_a_build(job):
    store, key, preview, builds, delivered = job
    first = preview(script="import bpy", inventory=INVENTORY)
    row = first["revisions"][0]
    # An articulated job that declares nothing cannot ship, and declaring is what it is told to do.
    assert row["check"]["joints"]["ready"] is False and first["suggestedStep"] == "declare_joints"
    assert any("articulated" in w for w in row["check"]["warnings"])
    wrong = preview(joints={"Lid": dict(LID, range=[0, 100])})
    row = wrong["revisions"][0]
    assert len(builds) == 1 and len(wrong["revisions"]) == 1 and wrong["usage"]["previews"] == 1
    assert wrong["usage"]["jointChecks"] == 1 and row["joints"] == {"Lid": dict(LID, range=[0, 100])}
    assert wrong["suggestedStep"] == "declare_joints" and wrong["jointsOnlyRevisions"] == [1]
    assert any("range sign or the pivot is probably wrong" in w for w in row["check"]["warnings"])
    assert not any("articulated" in w for w in row["check"]["warnings"])
    hint = _next_hint(store, key, wrong)
    assert hint.startswith("Every other check passes.") and "Lid hits Body" in hint and "costs no preview" in hint
    assert "Previews left" not in hint
    with pytest.raises(Problem, match=r"Lid hits Body from .* deg.*costs no preview") as refused:
        single_asset.run(store, "asset_deliver", key, {"review": REVIEW})
    assert refused.value.status == 409 and refused.value.extra["joints"]["Lid"]["declaredRange"] == [0, 100]
    good = preview(joints={"Lid": LID})
    row = good["revisions"][0]
    assert row["check"]["joints"]["ready"] and good["suggestedStep"] == "review" and len(builds) == 1
    assert not any("hits" in w for w in row["check"]["warnings"])
    hint = _next_hint(store, key, good)
    assert "posesPath" in hint and "asset_deliver" in hint
    assert Path(row["check"]["joints"]["posesPath"]).is_file()
    assert store.joints("chest") == json.loads(json.dumps(row["check"]["joints"]["joints"]))
    # The same declaration again is a plain cache hit.
    assert preview(joints={"Lid": LID})["usage"]["cacheHits"] == 1
    done = single_asset.run(store, "asset_deliver", key, {"review": REVIEW})
    assert done["stage"] == "completed" and delivered[0]["joints"] == row["check"]["joints"]["joints"]


def test_spent_previews_still_allow_declaring_joints(job):
    store, key, preview, builds, _ = job
    for n in range(4):
        preview(script=f"import bpy  # {n}", inventory=INVENTORY, joints={"Lid": dict(LID, range=[0, 100])})
    status = single_asset.run(store, "asset_status", key, {})
    assert status["suggestedStep"] == "declare_joints" and status["jointsOnlyRevisions"] == [1, 2, 3, 4]
    with pytest.raises(Problem, match="exhausted"):
        preview(script="import bmesh")
    with pytest.raises(Problem, match="only joints"):
        preview(revision=2, script="import bpy")
    fixed = preview(revision=2, joints={"Lid": LID})
    assert fixed["selectedRevision"] == 2 and len(builds) == 4 and fixed["suggestedStep"] == "review_and_deliver"
    assert fixed["revisions"][1]["check"]["joints"]["ready"]


def test_user_accepts_colliding_joints_and_the_clear_range_ships(job):
    store, key, preview, _, delivered = job
    preview(script="import bpy", inventory=INVENTORY, joints={"Lid": dict(LID, range=[0, 100])})
    state = single_asset.accept(store, key, 1)
    assert state["stage"] == "completed" and state["accepted"]["below"] == ["motion"]
    lid = state["accepted"]["belowMotion"]["Lid"]
    assert lid["declaredRange"] == [0, 100] and lid["range"][1] < 5
    assert state["review"]["Lid"].startswith("Accepted by the user below the motion bar")
    shipped = joints.package(delivered[0]["joints"])
    assert shipped[0]["range"] == lid["range"] and shipped[0]["declaredRange"] == [0, 100]


def test_concept_rows_summarise_joints_and_serve_the_poses(job):
    store, key, preview, _, _ = job
    preview(script="import bpy", inventory=INVENTORY, joints={"Lid": dict(LID, range=[0, 100])})
    with TestClient(create_app(store, "test"), client=("127.0.0.1", 5000)) as client:
        client.headers["Authorization"] = "Bearer test"
        row = client.get("/mcp/concepts").json()["jobs"][0]["revisions"][0]
        assert row["joints"] == {"ready": False, "status": "ready", "moving": 1, "colliding": ["Lid"]}
        image = client.get(f"/mcp/concepts/{key}/poses?revision=1")
        assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
        assert client.get(f"/mcp/concepts/{key}/poses?revision=2").status_code == 404


def test_asset_joints_routes_mcp_action_and_presets(tmp_path, monkeypatch):
    store = Store(tmp_path / "data")
    asset = store.import_path(chest(tmp_path / "chest.glb"))["id"]
    with TestClient(create_app(store, "test"), client=("127.0.0.1", 5000)) as client:
        assert client.get(f"/assets/{asset}/joints").status_code == 401
        client.headers["Authorization"] = "Bearer test"
        assert client.get("/assets/glb-missing/joints").status_code == 404
        assert client.get(f"/assets/{asset}/joints").json() == {"joints": [], "status": "none"}
        posted = client.post(f"/assets/{asset}/joints", json={"joints": {"Lid": LID}}).json()
        assert posted["status"] == "ready" and posted["joints"][0]["range"] == [-100, 0]
        assert client.get(f"/assets/{asset}/joints").json() == posted
        assert client.post(f"/assets/{asset}/joints", json={"joints": {"Nope": LID}}).status_code == 422
        assert client.post(f"/assets/{asset}/joints", json={"joints": {}}).json() == {"joints": [], "status": "none"}
    mcp = create_compact_mcp(store)
    res = asyncio.run(mcp.call_tool("model_3d", {"action": "joints", "asset_id": asset,
                                                 "params": {"joints": {"Lid": dict(LID, range=[0, 100])}}}))
    data = json.loads((res[0] if isinstance(res, tuple) else res)[0].text)
    assert data["ok"] and "range sign" in data["nextHint"] and store.joints(asset)[0]["declaredRange"] == [0, 100]
    # A model preset may carry a declaration in glTF world. Importing it checks and keeps the joints.
    _offer_preset(monkeypatch, chest(tmp_path / "preset.glb"), {"Lid": LID}, [.6, .36, .4])
    made = model_library.generate_builtin_model(store, "test_chest")
    assert made["jointsStatus"] == "ready" and store.joints(made["asset"]["id"]) == made["joints"]


def _offer_preset(monkeypatch, glb, declared, dimensions):
    """Puts a model in the catalogue as `test_chest` for the length of the test, the way the cloud describes one."""
    entry = {"id": "model.test_chest", "slug": "test_chest", "family": "model", "tier": "free", "access": "granted",
             "state": "ready", "i18n": {"zh-CN": {"name": "Chest"}},
             "meta": {"group": "场景类", "storeCategory": "scene_prop", "credit": "Test", "dimensions": dimensions, "joints": declared}}
    data = glb.read_bytes()
    monkeypatch.setattr(preset_store, "get", {entry["id"]: entry}.__getitem__)
    monkeypatch.setattr(preset_store, "open", {entry["id"]: data}.__getitem__)


def _shell(solid, hidden):
    """The surface of a solid without the triangles that face `hidden`: an open mesh, as scanned parts are."""
    mesh = solid.to_mesh64()
    points, faces = np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts)
    a, b, c = (points[faces[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    return points, faces[normals @ np.asarray(hidden, float) < .99 * np.linalg.norm(normals, axis=1)]


def test_a_preset_of_open_shells_imports_with_exactly_its_declared_joints(tmp_path, monkeypatch):
    """Every kind of joint, a chain and a fixed follower. The parts are open meshes, so the surface sweep checks them."""
    parts = {
        "Base": (_shell(box((-.5, 0, -.3), (.5, .4, .3)), (0, -1, 0)), (0, 0, 0)),
        "Arm": (_shell(box((-.1, .42, -.1), (.1, .5, .6)), (0, 0, -1)), (0, .42, -.1)),
        "Tip": (_shell(box((-.08, .52, .5), (.08, .6, .58)), (0, -1, 0)), (0, .52, .54)),
        "Tray": (_shell(box((-.4, .05, .32), (.4, .15, .5)), (0, 0, -1)), (0, .1, .32)),
        "Wheel": (_shell(md.Manifold.cylinder(.05, .1, .1, 24, True).rotate((0, 90, 0)).translate((.56, .1, 0)), (1, 0, 0)),
                  (.56, .1, 0)),
    }
    declared = {
        "Arm": {"type": "hinge", "axis": [-1, 0, 0], "origin": [0, .42, -.1], "range": [0, 60]},
        "Tip": {"type": "fixed", "parent": "Arm"},
        "Tray": {"type": "slide", "axis": [0, 0, 2], "range": [0, .2]},
        "Wheel": {"type": "spin", "axis": "X", "origin": [.56, .1, 0]},
    }
    _offer_preset(monkeypatch, write_glb(tmp_path / "preset.glb", parts), declared, [1.1, .6, .8])
    store = Store(tmp_path / "data")
    made = model_library.generate_builtin_model(store, "test_chest")
    assert "jointsError" not in made, made.get("jointsError")
    records = {r["name"]: r for r in made["joints"]}
    assert store.joints(made["asset"]["id"]) == made["joints"] and set(records) == set(declared)
    assert made["jointsStatus"] == joints.status(made["joints"]) == "ready"
    assert records["Tip"]["type"] == "fixed" and records["Tip"]["parent"] == "Arm"
    for name, axis, origin, reach in (("Arm", [-1, 0, 0], [0, .42, -.1], [0, 60]), ("Tray", [0, 0, 1], None, [0, .2]),
                                      ("Wheel", [1, 0, 0], [.56, .1, 0], [0, 360])):
        record = records[name]
        assert record["type"] == declared[name]["type"] and record["parent"] is None
        assert record["axis"] == pytest.approx(axis)
        if origin:
            assert record["origin"] == pytest.approx(origin)
        assert record["verified"] and record["method"] == "surface", record
        assert record["hits"] == [] and record["range"] == record["declaredRange"] == reach, record


def test_resized_presets_carry_their_joints(tmp_path, monkeypatch):
    """A uniform resize moves the hinge line with the model and stretches slides. A non-uniform one keeps turns about
    an axis it scales evenly across and drops the others, which it would shear."""
    parts = {**_chest_parts(), **WALL, "Drawer": (box((-.25, .03, -.18), (.25, .12, .21)), (0, .075, .2)),
             "Knob": (md.Manifold.cylinder(.04, .03, circular_segments=24).rotate((-90, 0, 0)).translate((.2, .36, .1)),
                      (.2, .38, .1))}
    declared = {"Lid": LID, "Drawer": {"type": "slide", "axis": "Z", "range": [0, .1]},
                "Knob": {"type": "spin", "axis": "Y", "origin": [.2, .38, .1], "parent": "Lid"}}
    _offer_preset(monkeypatch, write_glb(tmp_path / "preset.glb", parts), declared, [.8, 1, .7])
    lo = np.min([np.asarray(p.bounding_box()).reshape(2, 3)[0] for p, _ in parts.values()], axis=0)
    hi = np.max([np.asarray(p.bounding_box()).reshape(2, 3)[1] for p, _ in parts.values()], axis=0)
    # The variant script scales about the centre of the footprint on the floor and leaves the model standing there.
    floor = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])

    def variant(src, dst, merged, store=None, timeout=None):
        w, h = merged["scale"] * merged["widthScale"], merged["scale"] * merged["heightScale"]
        # As Blender exports after applying transforms: every node at the world origin.
        write_glb(dst, {name: (shape.translate(tuple(-floor)).scale((w, h, w)), (0, 0, 0))
                        for name, (shape, _) in parts.items()})
        return {}

    monkeypatch.setattr(model_library, "_invoke_pbr_variant_blender", variant)
    store = Store(tmp_path / "data")
    plain = _by_name(model_library.generate_builtin_model(store, "test_chest"))
    big = model_library.generate_builtin_model(store, "test_chest", {"scale": 1.5})
    by = _by_name(big)
    assert big["jointsStatus"] == "ready" and "jointsDropped" not in big
    assert by["Lid"]["origin"] == pytest.approx((np.array([0, .3, -.2]) - floor) * 1.5, abs=1e-6)
    assert by["Knob"]["origin"] == pytest.approx((np.array([.2, .38, .1]) - floor) * 1.5, abs=1e-6)
    # Angles do not change with size: the lid meets the wall where it did, and the drawer travels 1.5 times as far.
    assert by["Lid"]["range"] == plain["Lid"]["range"] and plain["Lid"]["range"][0] > -100
    assert [h["with"] for h in by["Lid"]["hits"]] == [h["with"] for h in plain["Lid"]["hits"]] == ["Wall"]
    assert by["Drawer"]["declaredRange"] == pytest.approx([0, .15]) and by["Drawer"]["axis"] == [0, 0, 1]
    tall = model_library.generate_builtin_model(store, "test_chest", {"heightScale": 1.5})
    assert tall["jointsDropped"] == ["Lid"] and sorted(r["name"] for r in tall["joints"]) == ["Drawer", "Knob"]
    by = _by_name(tall)
    assert by["Knob"]["origin"] == pytest.approx((np.array([.2, .38, .1]) - floor) * [1, 1.5, 1], abs=1e-6)
    assert by["Drawer"]["declaredRange"] == pytest.approx([0, .1]) and all(r["verified"] for r in tall["joints"])


def test_joints_json_is_written_only_for_assets_with_joints(tmp_path):
    store = Store(tmp_path / "data")
    asset = store.import_path(chest(tmp_path / "chest.glb", extra=True))["id"]
    plain = build_game_asset(store, asset_id=asset, budget=4000)
    assert plain["joints"] == [] and plain["jointsPath"] is None
    assert not (Path(plain["path"]).parent / "joints.json").exists()
    joints.apply(store, asset, {"Lid": LID, "Latch": {"type": "fixed", "parent": "Lid"},
                                "Wheel": {"type": "spin", "axis": "X"}})
    built = build_game_asset(store, asset_id=asset, budget=4000)
    written = json.loads(Path(built["jointsPath"]).read_text("utf8"))
    assert written["version"] == 1 and "+Y up" in written["space"] and written["joints"] == built["joints"]
    nodes = {n["name"] for n in _load_glb(Path(built["path"])).gltf["nodes"]}
    colliders = {c["name"] for c in json.loads(Path(built["colliderPath"]).read_text("utf8"))["colliders"]}
    assert {j["name"] for j in written["joints"]} <= nodes == colliders
    assert [j["name"] for j in written["joints"]] == ["Lid", "Wheel", "Latch"]
    assert "range" not in written["joints"][1] and written["joints"][0]["range"] == [-100, 0]
    assert store.joints(built["asset"]["id"]) == store.joints(asset)
    with pytest.raises(Problem, match="没有的部件"):
        build_game_asset(store, asset_id=asset, budget=4000, joints=[{"name": "Gone", "type": "fixed",
                                                                       "parent": "Body"}])
