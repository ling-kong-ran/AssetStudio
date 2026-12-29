"""Local reference drawings survive explicit assembly placement, never unrelated edits."""
from copy import deepcopy
from pathlib import Path

import pytest
from langgraph.checkpoint.base import empty_checkpoint

from _workflow_model3d_helpers import FakeStore, answered, apertured_mesh, mock_materials, reviewed_sheet, run_context
from core_daemon.store import Problem, file_digest
from core_daemon.workflow import checkpointer
from core_daemon.workflow.model3d import assemble, contour_fit, part_views, plan, view_placement


@pytest.mark.parametrize(("mount_y", "expected_y"), [(.5, .5), (.4, .6)])
def test_old_image_fit_restores_only_the_unchanged_automatic_branch(tmp_path, monkeypatch, mount_y, expected_y):
    from core_daemon.workflow.model3d import blockout, sheets

    parts = {k: {"id": k, "placements": [{"id": k, "centerYUp": [.15, .5, z], "sizeYUp": [.2, .5, .2]}]}
             for k, z in (("unit", .5), ("support", .3))}
    parts["unit"]["mountOn"] = ["support"]
    parts["support"]["placements"][0]["centerYUp"][1] = mount_y
    before = {"order": list(parts), "targetLength": 2, "components": parts}
    state = {**deepcopy(before), "blockout": {"passed": True, "layout": {"selected": "solver"}},
             "modulePlan": {"reviewMode": "test"}}
    state["components"]["unit"]["placements"][0]["centerYUp"] = [.2, .6, .5]
    event = {"node": "blockout", "passed": True, "placements": deepcopy(blockout.placements_of(state))}
    state["history"] = [event]
    monkeypatch.setattr(view_placement, "_previous", lambda *args: before)
    monkeypatch.setattr(sheets, "pending_sheets", lambda s: [])
    with run_context(FakeStore(tmp_path)) as ctx:
        restored = view_placement.recover_registration(ctx, state)
        assert list(restored) == ["unit"]
        assert restored["unit"]["placements"][0]["centerYUp"] == [.15, expected_y, .5]
        assert not view_placement.recover_registration(ctx, {**state, "reviewRound": 1})
        assert not view_placement.recover_registration(ctx, {**state, "history": [event, {"node": "blockout", "decision": "correct"}]})
        monkeypatch.setattr(sheets, "pending_sheets", lambda s: ["unit"])
        assert not view_placement.recover_registration(ctx, state)
        monkeypatch.setattr(sheets, "pending_sheets", lambda s: [])
        state["components"]["unit"]["placements"][0]["centerYUp"][0] = .25
        assert not view_placement.recover_registration(ctx, state)


@pytest.fixture
def placed(tmp_path, monkeypatch):
    mock_materials(monkeypatch)
    model = apertured_mesh(tmp_path)
    comp = {"id": "panel", "label": "panel", "details": ["hole"],
            "joint": {"axis": "X", "type": "hinge", "origin": [0, .21, .08]},
            "placements": [{"id": "a", "sizeYUp": [1., .8, .12], "centerYUp": [0, .4, 0]}]}
    sheet = reviewed_sheet(tmp_path, comp)
    part = {"glbPath": str(model), "sha256": file_digest(model)}
    old = {"order": ["panel"], "components": {"panel": comp}, "built": {"panel": part},
           "sheets": {"panel": sheet}, "history": [{"node": "join"}], "assetType": "rigid_assembly"}
    monkeypatch.setattr(part_views.ai, "ask", lambda c, q, check, **k: answered(check(
        {"views": {v: {"status": "match", "note": "visible"} for v in part_views.VIEWS}})))
    with run_context(FakeStore(tmp_path)) as ctx:
        report = part_views.inspect(ctx, part_views._assignment(old, "panel"))
        part["viewReview"] = {**report, "binding": sheet["binding"]}
        transform = {"origin": [.3, .21, -.001], "scale": .9999999991}
        after = deepcopy(old["components"])
        contour_fit.transformed(after, {}, transform["origin"], transform["scale"])
        update = {"components": after, "interfaces": {"worldTransform": transform},
                  "history": [{"node": "iface", "worldTransform": transform}]}
        try:
            yield ctx, old, update
        finally:
            checkpointer.close_saver(ctx.store)


def test_verified_placement_links_the_local_drawing_to_the_new_frame_only(placed, monkeypatch):
    ctx, old, update = placed
    monkeypatch.setattr(assemble, "_check_interfaces", lambda _: deepcopy(update))
    monkeypatch.setattr(assemble, "_refine_camera", lambda state, changes, ctx: changes)
    monkeypatch.setattr(assemble, "run_edits", lambda _: [])
    changes = assemble.iface(old)
    current = {**old, **changes, "history": old["history"] + changes["history"]}
    assert part_views.require_complete(current) == part_views.require_complete(old)
    assert not view_placement.recover(ctx, current)
    for key in ("joint", "size", "detail", "binding"):
        bad = deepcopy(current)
        panel = bad["components"]["panel"]
        if key == "joint":
            panel["joint"]["origin"][2] += .00001
        elif key == "size":
            panel["placements"][0]["sizeYUp"][0] += 1e-12
        elif key == "detail":
            panel["details"] = ["new design"]
            assert not view_placement.record(old, bad["components"])
        else:
            bad["sheets"]["panel"]["binding"] = "another drawing"
        with pytest.raises(Problem):
            part_views.checked_sheet(bad, "panel")


def test_legacy_grounding_recovers_once_from_the_matching_parent_checkpoint(placed, monkeypatch):
    ctx, old, update = placed
    config = {"configurable": {"thread_id": ctx.run_id, "checkpoint_ns": ""}}
    saver = checkpointer.open_saver(ctx.store)
    grounded = {**old, **update, "history": old["history"] + update["history"]}
    current = {**grounded, "history": grounded["history"] + [{"node": "highpoly"}], "rebuild": ["panel"],
               "buildFrom": "mat", "reviewRound": 1}
    for state in (old, grounded, current):
        config = saver.put(config, {**empty_checkpoint(), "channel_values": state}, {}, {})
    with pytest.raises(Problem):
        part_views.checked_sheet(current, "panel")
    monkeypatch.setattr(plan.gates, "wait_children", lambda specs: [
        {"key": s["key"], "status": "completed", "output": current["built"][s["key"]]} for s in specs])
    result = plan.wait_parts(current)
    assert result["viewBatch"] == ["panel"]
    resumed = {**current, "history": current["history"] + result["history"]}
    assert part_views.require_complete(resumed) == part_views.require_complete(old)
    assert not view_placement.recover(ctx, resumed)
    changed = deepcopy(current)
    changed["components"]["panel"]["placements"][0]["sizeYUp"][1] += 1e-12
    assert not view_placement.recover(ctx, changed)
    with pytest.raises(Problem):
        plan.wait_parts(changed)
    changed = deepcopy(current)
    changed["built"]["panel"]["sha256"] = "different"
    assert not view_placement.recover(ctx, changed)
    retired = deepcopy(current)
    retired["components"]["retired"] = {**retired["components"]["panel"], "id": "retired"}
    retired["sheets"]["retired"] = {**retired["sheets"]["panel"], "componentId": "retired"}
    assert list(view_placement.recover(ctx, retired)["drawingPlacements"]) == ["panel"]
    Path(current["built"]["panel"]["viewReview"]["comparison"]).write_bytes(b"changed")
    assert not view_placement.recover(ctx, current)


def test_legacy_lookup_never_crosses_a_cycle_in_a_damaged_checkpoint(placed, monkeypatch):
    from types import SimpleNamespace

    ctx, old, update = placed
    state = {**old, **update, "history": old["history"] + update["history"]}
    checkpoint = {**empty_checkpoint(), "channel_values": state}
    calls = []

    def repeating(config):
        assert len(calls) < 2
        calls.append(config)
        return SimpleNamespace(checkpoint=checkpoint, parent_config=config)

    monkeypatch.setattr(checkpointer, "open_saver", lambda _: SimpleNamespace(get_tuple=repeating))
    assert not view_placement.recover(ctx, state)
    with pytest.raises(Problem):
        part_views.checked_sheet(state, "panel")
