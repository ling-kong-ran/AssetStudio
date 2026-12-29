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
