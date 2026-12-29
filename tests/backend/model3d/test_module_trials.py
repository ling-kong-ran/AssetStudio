"""A procedural trial is compiled and reprojected in one live modelling question only."""
import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from _workflow_model3d_helpers import FakeCtx, apertured_mesh, measured_drawings

from core_daemon import agent_files, mcp_compact
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow.model3d import module_build, module_trials, part_views


def _question(ctx, sheet):
    state = {
        "members": {"piece": {"component": {"id": "piece"}, "sheet": sheet,
                              "contract": {"bounds": {"sizeYUp": [1, 1, 1]}}}},
        "design": {"palette": {"surface": ["445566", .4, .2]}},
    }
    # The compiler fits the whole component to its contract. The second
    # object fixes the extent, so a local height edit is visible.
    original = {"piece": [["box", "surface", -25, 0, 0, 35, 50, 40],
                          ["box", "surface", 25, 0, 0, 25, 80, 30]]}

    def validate(raw):
        return module_build._validate_answer(raw, state, ["piece"], original)

    return module_trials.Trials(ctx, {"piece": sheet}, validate)


def _patch(height):
    return {"patches": {"piece": {"edit": {"0": {"h": height}}}}}


def _info(folder):
    return dict(appRun=True, source="local", isRemote=False, workDir=str(folder), scope="model_3d")


async def _invoke(server, folder, params=None):
    token = mcp_compact.MCP_CLIENT_INFO.set(_info(folder))
    try:
        if params is None:
            tool = next(item for item in await server.list_tools() if item.name == "model_3d")
            fields = tool.inputSchema["properties"]
            assert ("proposal" in fields) == (module_trials.ACTION in fields["action"]["enum"])
            return fields["action"]["enum"]
        proposal = params if isinstance(params, str) else json.dumps(params)
        result = await server.call_tool("model_3d", {"action": module_trials.ACTION, "proposal": proposal})
        blocks = result[0] if isinstance(result, tuple) else result
        return json.loads(blocks[0].text)
    finally:
        mcp_compact.MCP_CLIENT_INFO.reset(token)


def test_retry_reopens_only_verified_proposals_for_unchanged_inputs(tmp_path, monkeypatch):
    store = Store(tmp_path / "lib")
    ctx = FakeCtx(store)
    monkeypatch.setattr(ctx, "marked", lambda key: key in ctx.done)
    sheet = measured_drawings(tmp_path, "piece", apertured_mesh(tmp_path))
    original = _question(ctx, sheet)
    folder = ctx.new_dir()
    server = mcp_compact.create_compact_mcp(store)
    files = {"reference.png": Path(sheet["path"])}
    assert not original.reopen("build:0", "same request", files.copy())
    with agent_files.bind_tool_session(store, folder, "model_3d", original, operation=module_trials.ACTION):
        for height in (52, 24, 52):
            old = asyncio.run(_invoke(server, folder, _patch(height)))["data"]
    assert len(ctx.done) == 2
    for key, text, refs in [("build:1", "same request", files), ("build:0", "new request", files),
                            ("build:0", "same request", {})]:
        assert not _question(ctx, sheet).reopen(key, text, refs.copy())
    retry = _question(ctx, sheet)
    restored = files.copy()
    note = retry.reopen("build:0", "same request", restored)
    entries = json.loads(note.splitlines()[-1])
    assert len(entries) == 2
    with pytest.raises(ValueError, match="No completed trial"):
        retry.answer({"selectedTrial": old["trialId"]})
    for item, height in zip(entries, (52, 24), strict=True):
        assert retry.answer({"selectedTrial": item["trialId"]}) == original.answer(_patch(height))
        assert json.loads(restored[item["proposal"]].read_text()) == _patch(height)
        assert restored[item["comparisons"]["piece"]].is_file()
    assert all(p.parent != folder for p in restored.values())
    next(iter(ctx.done.values()))["proposal"] = _patch(13)
    with pytest.raises(Problem, match="saved component trial"):
        _question(ctx, sheet).reopen("build:0", "same request", files.copy())


def test_local_trial_changes_are_checked_and_saved_as_an_independent_candidate(tmp_path, monkeypatch):
    store = Store(tmp_path / "lib")
    ctx = FakeCtx(store)
    monkeypatch.setattr(ctx, "marked", lambda key: key in ctx.done)
    sheet = measured_drawings(tmp_path, "piece", apertured_mesh(tmp_path))
    session = _question(ctx, sheet)
    folder = ctx.new_dir()
    server = mcp_compact.create_compact_mcp(store)
    session.reopen("build", "shape", {})
    with agent_files.bind_tool_session(store, folder, "model_3d", session, operation=module_trials.ACTION):
        first = asyncio.run(_invoke(server, folder, _patch(40)))["data"]
        delta = {"baseTrial": first["trialId"],
                 "changes": [{"op": "replace", "path": "/patches/piece/edit/0/h", "value": 60}]}
        second = asyncio.run(_invoke(server, folder, delta))["data"]
        assert session.answer({"selectedTrial": first["trialId"]}) == session.answer(_patch(40))
        assert session.answer({"selectedTrial": second["trialId"]}) == session.answer(_patch(60))
        for bad in ([], [{"op": "copy", "path": "/patches", "from": "/patches"}],
                    [{"op": "replace", "path": "/bad", "value": 22}],
                    [{"op": "remove", "path": "/patches/piece/edit/0/h", "value": 22}]):
            with pytest.raises(ValueError):
                session._proposal({**delta, "changes": bad})
        with pytest.raises(ValueError, match="current question"):
            _question(ctx, sheet)._proposal(delta)
    assert [item["proposal"] for item in ctx.done.values()] == [_patch(40), _patch(60)]
    retry = _question(ctx, sheet)
    restored = json.loads(retry.reopen("build", "shape", {}).splitlines()[-1])
    assert retry._proposal({**delta, "baseTrial": restored[0]["trialId"]}) == _patch(60)


def test_preview_only_inside_own_question_and_select_earlier_exact_proposal(tmp_path):
    store = Store(tmp_path / "lib")
    ctx = FakeCtx(store)
    sheet = measured_drawings(tmp_path, "piece", apertured_mesh(tmp_path))
    trials = _question(ctx, sheet)
    server = mcp_compact.create_compact_mcp(store)
    left, right = ctx.new_dir(), ctx.new_dir()
    action = module_trials.ACTION

    def invoke(folder, params=None):
        return asyncio.run(_invoke(server, folder, params))

    assert action not in invoke(left)
    with agent_files.bind_tool_session(store, left, "model_3d", trials, operation=action):
        assert action in invoke(left) and "blender_build" in invoke(left)
        assert action not in invoke(right)
        assert agent_files.tool_session(store, _info(left), "model_3d") is None
        assert agent_files.tool_sources(store, _info(left), "model_3d", "blender_build") is None
        assert not invoke(right, _patch(52))["ok"]
        assert not invoke(left, {"patches": {"other": {}}})["ok"]
        assert not invoke(left, '{"patches": {}, "patches": {}}')["ok"]
        assert not invoke(left, '[]')["ok"]
        assert not invoke(left, json.dumps(_patch(52)) + " extra")["ok"]
        bad = invoke(left, {"patches": {"piece": {"edit": {"9": {"h": 42}}}}})
        assert not bad["ok"] and "9" in str(bad["error"]) and "[0, 2)" in str(bad["error"])
        conflict = invoke(left, {"patches": {"piece": {"edit": {"0": {"h": 52}}, "replace": {"0": []}}}})
        assert not conflict["ok"] and "both edit and replace" in str(conflict["error"])
        first = invoke(left, _patch(52))["data"]
        second = invoke(left, _patch(24))["data"]
        assert first["trialId"] != second["trialId"]
        one = first["comparisons"]["piece"]
        two = second["comparisons"]["piece"]
        assert one["modelSha256"] != two["modelSha256"]
        assert one["measurements"] != two["measurements"]
        assert one["sheetSha256"] == two["sheetSha256"] == sheet["sha256"]
        assert set(one["contours"]) == {*part_views.VIEWS, *sheet["extraViews"]}
        for entry in one["contours"].values():
            assert file_digest(left / entry["file"]) == entry["sha256"]
        assert file_digest(left / one["file"]) == one["comparisonSha256"]
        assert not (right / one["file"]).exists()
        pick = {"selectedTrial": first["trialId"]}
        with pytest.raises(ValueError, match="alone"):
            trials.answer({**pick, **_patch(28)})
        with pytest.raises(ValueError, match="No completed trial"):
            _question(ctx, sheet).answer(pick)
        selected = trials.answer(pick)
        assert selected == trials.answer(_patch(52))
        data, _ = module_build.compile_member(selected["piece"], "maps")
        assert hashlib.sha256(data).hexdigest() == one["modelSha256"]
        selected["piece"]["solids"].clear()
        assert trials.answer(pick)["piece"]["solids"]
        Path(sheet["path"]).write_bytes(b"changed")
        with pytest.raises(Problem):
            trials.answer(pick)
    assert action not in invoke(left)
    assert not invoke(left, _patch(52))["ok"]
