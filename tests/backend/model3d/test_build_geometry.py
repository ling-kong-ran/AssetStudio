"""The grey geometry evidence belongs only to the active modelling call and to the indicated build."""
import asyncio
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from _workflow_model3d_helpers import FakeCtx, apertured_mesh, measured_drawings

from core_daemon import agent_files, blender, mcp_compact
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow.model3d import build_session, part_views, sheet_camera, view_contours


def _mask(loops, shape):
    contours = [np.array(path["points"], np.int32) for path in loops]
    return cv2.drawContours(np.zeros(shape, np.uint8), contours, -1, 1, cv2.FILLED).astype(bool)


def test_contours_keep_every_exterior_hole_and_island_in_its_own_tree():
    mask = np.zeros((73, 81), bool)
    mask[4:67, 2:51] = True
    mask[9:55, 7:48] = False
    mask[12:39, 10:41] = True
    mask[14:37, 14:40] = False
    mask[20, 20] = True
    mask[9:55, 63:79] = True
    mask[25, 66] = False
    loops = view_contours._loops(mask)
    assert len(loops) == 7
    assert sum(item["parent"] is None for item in loops) == 2
    assert sum(item["inside"] == "background" for item in loops) == 3
    for row in loops:
        if row["parent"] is not None:
            assert loops[row["parent"]]["inside"] != row["inside"]
    assert np.array_equal(_mask(loops, mask.shape), mask)
    with pytest.raises(ValueError, match="visible"):
        view_contours._loops(np.zeros_like(mask))


@pytest.mark.parametrize("view", ["front", "right", "top", "iso", "back", "left", "bottom"])
def test_plane_inverts_the_same_rounded_crop_in_every_camera(view):
    axes = sheet_camera._screen(view)
    center = np.array([1.21, 0.022, -7.7])
    camera = {"center": center.tolist(), "up": (-axes[:, 1]).tolist(), "eye": axes[:, 2].tolist(), "span": 3.2}
    size = part_views.SIDE
    mask = np.zeros((size, size), bool)
    mask[50:223, 72:354] = True
    registration = {}
    _, cropped = part_views._canvas((None, mask), registration=registration)
    ys, xs = np.nonzero(cropped)
    nw, nh = np.ptp(xs) + 1, np.ptp(ys) + 1
    plane = view_contours._plane(camera, registration["fit"], size)
    for x, y in [(xs.min(), ys.min()), (xs.max(), ys.max()), (83, 182)]:
        p = np.array(plane["origin"]) + x * np.array(plane["stepX"]) + y * np.array(plane["stepY"])
        col, row, depth = (p - center) @ axes * size / camera["span"]
        assert np.isclose(depth, 0)
        assert np.isclose(col + size / 2, 72 + (x - xs.min() + .5) * (354 - 72) / nw)
        assert np.isclose(row + size / 2, 50 + (y - ys.min() + .5) * (223 - 50) / nh)


def _job(store, tmp, cid, mesh):
    ctx = FakeCtx(store)
    folder = ctx.run_dir / "shape" / cid / "1"
    folder.mkdir(parents=True)
    sheet = measured_drawings(tmp, cid, mesh)
    return folder, build_session.GeometryReview(ctx, cid, sheet)


def _info(folder, scope="model_3d"):
    return dict(appRun=True, source="local", isRemote=False, workDir=str(folder), scope=scope)


async def _call(server, folder, params=None, scope="model_3d"):
    token = mcp_compact.MCP_CLIENT_INFO.set(_info(folder, scope))
    try:
        if params is None:
            params = {"script": "import bpy\nbpy.ops.mesh.primitive_cube_add()"}
        if "select_build" not in params:
            params = {**params, "render_4view": False, "preserve_parts": True, "bake_ao": False, "bake_pbr": False}
        result = await server.call_tool("model_3d", {"action": "blender_build", "params": params})
        blocks = result[0] if isinstance(result, tuple) else result
        return json.loads(blocks[0].text)
    finally:
        mcp_compact.MCP_CLIENT_INFO.reset(token)


def test_blender_build_compares_only_its_own_reference_across_parallel_mcp_calls(tmp_path, monkeypatch):
    store = Store(tmp_path / "lib")
    server = mcp_compact.create_compact_mcp(store)
    a = apertured_mesh(tmp_path)
    b = apertured_mesh(tmp_path, hollow=False)
    left, owner_a = _job(store, tmp_path, "first", a)
    right, owner_b = _job(store, tmp_path, "second", b)

    def run(script, args, **options):
        assert Path(script).name == "blender_mcp_runner.py"
        assert json.loads(args[3])["defer_uv"] is True
        # A real GLB supplied in place of the external process. Everything from import to MCP return is real.
        shutil.copyfile(a, args[1])
        Path(args[2]).write_text(json.dumps({"triangles": 32}))

    monkeypatch.setattr(blender, "run", run)

    async def tools():
        return await asyncio.gather(_call(server, left), _call(server, right))

    with agent_files.bind_tool_session(store, left, build_session.SCOPE, owner_a), \
            agent_files.bind_tool_session(store, right, build_session.SCOPE, owner_b):
        first, second = asyncio.run(tools())
        assert first["ok"] and second["ok"], (first, second)
        paired = []
        for result, owner, folder, other in ((first, owner_a, left, right), (second, owner_b, right, left)):
            match = result["data"]["geometryComparison"]
            assert match["version"] == 1
            assert match["componentId"] == owner.component_id and match["sheetSha256"] == owner.sheet["sha256"]
            assert match["modelSha256"] == file_digest(a)
            assert match["extraSha256"]["back"] == owner.sheet["extraViews"]["back"]["sha256"]
            assert list(match["measurements"]) == [*part_views.VIEWS, "back"] == list(match["rows"])
            assert "camera -Z" in match["rows"]["back"]
            assert file_digest(folder / match["file"]) == match["comparisonSha256"]
            assert set(match["contours"]) == set(match["rows"])
            for view, record in match["contours"].items():
                path = folder / record["file"]
                assert not (other / record["file"]).exists()
                assert file_digest(path) == record["sha256"]
                data = json.loads(path.read_bytes())
                assert data["view"] == view and data["row"] == match["rows"][view]
                for key in ("componentId", "comparisonSha256", "sheetSha256", "modelSha256", "extraSha256"):
                    assert data[key] == match[key]
                shape = (data["side"], data["side"])
                mesh = _mask(data["model"], shape)
                y, x = np.nonzero(mesh)
                facts = part_views._shape_facts(_mask(data["reference"], shape), mesh)
                assert match["measurements"][view] == {
                    **facts, "modelAspect": round((np.ptp(x) + 1) / (np.ptp(y) + 1), 5),
                }
            assert match["file"] in result["nextHint"] and not (other / match["file"]).exists()
            assert not (folder / "output.glb").exists() and "savedTo" not in result["data"]
            assert not asyncio.run(_call(server, other, {"select_build": result["data"]["buildChoice"]}))["ok"]
            paired.append(match["measurements"]["front"])
            assert not ({"passed", "viewReview"} & set(match))
        assert paired[0]["foregroundIoU"] > .98 and paired[1]["foregroundIoU"] < .9
        for invalid in (_info(left, "vfx_design"), {**_info(right), "appRun": False}, _info(tmp_path), None):
            assert agent_files.tool_session(store, invalid, build_session.SCOPE) is None
        assert not agent_files.tool_session(Store(tmp_path / "other"), _info(left), build_session.SCOPE)
        assert not agent_files.tool_session(store, _info(left, "vfx_design"), "vfx_design")
        with pytest.raises(RuntimeError), agent_files.bind_tool_session(store, left, "vfx_design", owner_b):
            pass
        Path(owner_b.sheet["path"]).write_bytes(b"changed")
        bad = asyncio.run(_call(server, right))
        assert not bad["ok"] and bad["error"]["code"] == "HTTP_422" and "second" in bad["error"]["message"]
        assert not asyncio.run(_call(server, right, {"select_build": second["data"]["buildChoice"]}))["ok"]
        assert asyncio.run(_call(server, left, {"select_build": first["data"]["buildChoice"]}))["ok"]
        assert (left / "output.glb").read_bytes() == a.read_bytes()
    assert agent_files.tool_session(store, _info(left), build_session.SCOPE) is None
    # A delayed raw script has no active binding. It must not fall back to direct handoff.
    for scope in ("model_3d", "vfx_design"):
        failure = asyncio.run(_call(server, left, {"script": "import bpy\n# late"}, scope))
        assert not failure["ok"] and failure["error"]["code"] == "HTTP_409"
        assert "active part session" in failure["error"]["message"]
    assert (left / "build.py").read_text(encoding="utf-8") == "import bpy\nbpy.ops.mesh.primitive_cube_add()"
    assert (left / "output.glb").read_bytes() == a.read_bytes()


@pytest.mark.parametrize("change", ["mesh", "script", "stale"])
def test_interrupt_cannot_hide_changed_previous_source(tmp_path, monkeypatch, change):
    store = Store(tmp_path / "catalog")
    source = apertured_mesh(tmp_path)
    folder, owner = _job(store, tmp_path, "part", source)
    script = folder / "previous_build.py"
    script.write_bytes(b"import bpy\r\n")
    mesh = folder / "previous.glb"
    shutil.copyfile(source, mesh)
    checksum = None if change == "stale" else file_digest(script)
    owner = replace(owner, previous_sha256=checksum, previous_mesh_sha256=file_digest(mesh))
    if change != "stale":
        (mesh if change == "mesh" else script).write_bytes(b"changed")
    earlier = tmp_path / "interrupted"
    earlier.mkdir()
    (earlier / "build.py").write_bytes(b"import bpy\n# earlier edit")
    monkeypatch.setattr(build_session.ai, "run_session", lambda *a, **kw: pytest.fail("Unverified inputs"))
    with pytest.raises(Problem) as blocked:
        build_session.build(owner.ctx, "", folder, title="Part", geometry_review=owner, earlier=earlier)
    assert blocked.value.code == "INVALID_BUILD_RECEIPT"
    assert agent_files.tool_session(store, _info(folder), build_session.SCOPE) is None


@pytest.mark.parametrize("interrupted", [False, True])
def test_build_registers_only_while_the_exact_question_is_live(tmp_path, monkeypatch, interrupted):
    store = Store(tmp_path / "catalog")
    source = apertured_mesh(tmp_path)
    folder, owner = _job(store, tmp_path, "part", source)
    info = _info(folder)
    old = folder / "previous_build.py"
    old.write_bytes(b"import bpy\r\n# previous revision\r\n")
    shutil.copyfile(source, folder / "previous.glb")
    owner = replace(owner, previous_sha256=file_digest(old), previous_mesh_sha256=file_digest(source))
    earlier = tmp_path / "interrupted" if interrupted else None
    if earlier:
        earlier.mkdir()
        (earlier / "build.py").write_text("import bpy\n# interrupted edit", encoding="utf-8")

    def run(ctx, instruction, path, **kwargs):
        assert kwargs["scope"] == build_session.SCOPE
        assert "geometryComparison.file" in instruction and "silhouette" in instruction
        assert "front/back" in instruction and "between the references" in instruction
        assert agent_files.tool_session(store, info, kwargs["scope"]) is owner
        assert "script_patch" in instruction and "previous revision" not in instruction
        assert "select_build" in instruction
        sources = agent_files.tool_sources(store, info, kwargs["scope"], "blender_build")
        assert sources.read(file_digest(old)).encode() == old.read_bytes()
        assert file_digest(old) in instruction
        change = [{"line": 2, "remove": 1, "text": "# patch\n"}]
        assert sources.apply({"baseSha256": file_digest(old), "edits": change}) == "import bpy\r\n# patch\n"
        if earlier:
            other = earlier / "build.py"
            assert file_digest(other) in instruction and "Interrupted work" in instruction
            assert sources.read(file_digest(other)).encode() == other.read_bytes()
            assert (folder / "previous" / "build.py").read_bytes() == other.read_bytes()
        else:
            assert "Interrupted work" not in instruction
        raise InterruptedError("cancel")

    monkeypatch.setattr(build_session.ai, "run_session", run)
    with pytest.raises(InterruptedError):
        build_session.build(owner.ctx, "", folder, title="Part", geometry_review=owner, earlier=earlier)
    assert agent_files.tool_session(store, info, build_session.SCOPE) is None
    assert agent_files.tool_sources(store, info, build_session.SCOPE, "blender_build") is None
    token = mcp_compact.MCP_CLIENT_INFO.set(info)
    try:
        for script in (None, b"# late delivery"):
            with pytest.raises(Problem) as blocked:
                agent_files.hand_to_workflow(store, "glb-" + file_digest(source), script=script)
            assert blocked.value.code == "BUILD_SELECTION_REQUIRED"
    finally:
        mcp_compact.MCP_CLIENT_INFO.reset(token)
    assert not (folder / "output.glb").exists()


@pytest.mark.parametrize("scope", ["model_3d", "vfx_design"])
def test_tool_patches_the_receipted_build_in_this_live_session_and_rechecks_the_whole_script(tmp_path, monkeypatch, scope):
    from types import SimpleNamespace

    store = Store(tmp_path / "lib")
    server = mcp_compact.create_compact_mcp(store)
    mesh = apertured_mesh(tmp_path)
    folder, owner = _job(store, tmp_path, "a", mesh)
    if scope == "vfx_design":
        folder = owner.ctx.run_dir / "fx"
        folder.mkdir()
        owner = SimpleNamespace(dialogue=False)
    executed = []

    def run(script, args, **options):
        executed.append(Path(args[0]).read_bytes())
        shutil.copyfile(mesh, args[1])
        Path(args[2]).write_text(json.dumps({"triangles": 32}))

    monkeypatch.setattr(blender, "run", run)

    def call(**params):
        return asyncio.run(_call(server, folder, params, scope))

    source = "import bpy\r\nbpy.ops.mesh.primitive_cube_add()\n# 尾行"
    changed = "import bpy\r\nbpy.ops.mesh.primitive_cube_add(size=3)\n# 尾行"
    with agent_files.bind_tool_session(store, folder, scope, owner):
        first = call(script=source)
        assert first["ok"], first
        receipt = first["data"]["scriptSource"]
        assert (folder / receipt["file"]).read_bytes() == source.encode()
        assert receipt["lines"] == 3 and not receipt["finalNewline"]
        edit = {"line": 2, "remove": 1, "text": "bpy.ops.mesh.primitive_cube_add(size=3)\n"}
        patch = {"baseSha256": receipt["sha256"], "edits": [edit]}
        other = agent_files.tool_sources(store, _info(folder, scope), scope, "prototype")
        with pytest.raises(ValueError, match="session"):
            other.apply(patch)
        assert not call(script=source, script_patch=patch)["ok"]
        assert not call(script_path=receipt["file"], script_patch=patch)["ok"]
        assert not call(script_patch={**patch, "edits": [{**edit, "text": "import os\n"}]})["ok"]
        assert not call(script_patch={**patch, "edits": [{**edit, "line": 14}]})["ok"]
        assert executed == [source.encode()]
        second = call(script_patch=patch)
        assert second["ok"], second
        assert executed == [source.encode(), changed.encode()]
        assert ("geometryComparison" in second["data"]) is (scope == "model_3d")
        if scope == "model_3d":
            assert second["data"]["geometryComparison"]["version"] == 2
            assert not (folder / "build.py").exists()
            assert not call(select_build=first["data"]["buildChoice"], script=source)["ok"]
            # Two scripts may produce the identical GLB. Selection must preserve the chosen source.
            assert call(select_build=first["data"]["buildChoice"])["ok"]
            assert not call(select_build=second["data"]["buildChoice"])["ok"]
            assert (folder / "build.py").read_bytes() == source.encode()
        else:
            assert "buildChoice" not in second["data"]
            assert not call(select_build="foreign")["ok"]
            assert (folder / "build.py").read_bytes() == changed.encode()
            assert second["data"]["scriptSource"]["sha256"] == file_digest(folder / "build.py")
        (folder / receipt["file"]).write_bytes(b"changed externally")
        assert not call(script_patch=patch)["ok"]
    assert not call(script_patch=patch)["ok"]
    with agent_files.bind_tool_session(store, folder, scope, owner):
        assert not call(script_patch=patch)["ok"]
    assert len(executed) == 2


def test_interruption_requires_an_explicit_choice_of_verified_session_local_files(tmp_path, monkeypatch):
    store = Store(tmp_path / "lib")
    server = mcp_compact.create_compact_mcp(store)
    meshes = [apertured_mesh(tmp_path), apertured_mesh(tmp_path, False)]
    folder, owner = _job(store, tmp_path, "panel", meshes[0])
    built = []

    def run(script, args, **options):
        shutil.copyfile(meshes[len(built)], args[1])
        built.append(file_digest(Path(args[1])))
        Path(args[2]).write_text(json.dumps({"triangles": 32}))

    monkeypatch.setattr(blender, "run", run)

    def call(**params):
        return asyncio.run(_call(server, folder, params))

    with agent_files.bind_tool_session(store, folder, build_session.SCOPE, owner):
        first = call(script="import bpy\n# first")["data"]
        last = call(script="import bpy\n# last")["data"]
        assert first["buildChoice"] != last["buildChoice"] and built[0] != built[1]
    assert not call(select_build=first["buildChoice"])["ok"]
    with pytest.raises(Problem) as no_choice:
        build_session.last_build(store, folder, owner)
    assert no_choice.value.code == "BUILD_CHOICE_REQUIRED"
    assert not (folder / "output.glb").exists()
    resumed = build_session.GeometryReview(owner.ctx, owner.component_id, owner.sheet)
    with agent_files.bind_tool_session(store, folder, build_session.SCOPE, resumed) as live:
        prompt = resumed.choices.start(store, resumed, live.sources("blender_build"))
        options = json.loads(prompt.split(": ", 1)[1])
        assert len(options) == 2 and not call(select_build=first["buildChoice"])["ok"]
        key = options[0]["buildChoice"]
        for path in [folder / options[0]["scriptSource"]["file"], folder / first["geometryComparison"]["file"],
                     folder / options[0]["contours"]["back"]["file"], store.asset_path(first["asset"]["id"])]:
            backup = path.read_bytes()
            try:
                path.write_bytes(b"modified")
                assert not call(select_build=key)["ok"]
                assert not (folder / "output.glb").exists()
            finally:
                path.write_bytes(backup)
        chosen = call(select_build=key)
        assert chosen["ok"], chosen
        assert call(select_build=key)["ok"]  # delivery retry
        assert not call(script="import bpy")["ok"]
    assert len(built) == 2
    assert file_digest(folder / "output.glb") == built[0]
    assert (folder / "build.py").read_bytes() == b"import bpy\n# first"
    result = build_session.last_build(store, folder, resumed)
    assert result["selectedBuild"] == key
    assert build_session.script_digest(result, cid="panel") == file_digest(folder / "build.py")
    for wrong, component in (({"selectedBuild": options[1]["buildChoice"]}, "panel"),
                             ({"scriptSha256": options[1]["scriptSource"]["sha256"]}, "panel"),
                             ({}, "other")):
        with pytest.raises(Problem) as changed:
            build_session.script_digest({**result, **wrong}, cid=component)
        assert changed.value.code == "INVALID_BUILD_RECEIPT"
    (folder / "build.py").write_bytes(b"changed after confirmation")
    with pytest.raises(Problem):
        build_session.last_build(store, folder, resumed)


def test_material_retry_can_select_its_own_untextured_source_with_a_verified_receipt(tmp_path, monkeypatch):
    from _workflow_model3d_helpers import answered
    from material_fixtures import build_fixture_part
    from stage_quality_helpers import box_part, write_glb_parts

    from core_daemon.motion_edit import _load_glb
    from core_daemon.workflow import gates
    from core_daemon.workflow.model3d import source_uv, surface

    store = Store(tmp_path / "lib")
    server = mcp_compact.create_compact_mcp(store)
    cid = "panel"
    data = box_part(cid, (1., .8, .12))
    old = write_glb_parts(tmp_path / "old.glb", [data])
    bare = {k: v for k, v in data.items() if k != "uvs"}
    flat = write_glb_parts(tmp_path / "bare.glb", [bare])
    folder, owner = _job(store, tmp_path, cid, old)
    sheet = {**owner.sheet, "binding": owner.sheet["sha256"]}
    calls = []

    def run(script, args, **options):
        calls.append(Path(script).name)
        source = old
        if calls[-1] == "blender_mcp_runner.py" and len(calls) > 1:
            assert json.loads(args[3])["defer_uv"] is True
            source = flat
        shutil.copyfile(source, args[1])
        Path(args[2]).write_text(json.dumps({"objects": [cid], "atlasSize": 2048}))

    monkeypatch.setattr(blender, "run", run)
    with agent_files.bind_tool_session(store, folder, build_session.SCOPE, owner):
        first = asyncio.run(_call(server, folder))["data"]
        selected = asyncio.run(_call(server, folder, {"select_build": first["buildChoice"]}))
        assert selected["ok"]
    model = build_session.last_build(store, folder, owner)
    board = first["geometryComparison"]
    outcomes = {v: {"status": "match", "note": "same outline"} for v in board["rows"]}
    outcomes["front"] = {"status": "change", "fix": "mat", "note": "discontinuous paint"}
    report = {**part_views.verdict({"views": outcomes}, sheet["extraViews"]), "componentId": cid,
              "comparison": str(folder / board["file"]), "comparisonSha256": board["comparisonSha256"],
              "modelSha256": board["modelSha256"], "sheetSha256": sheet["sha256"],
              "extraSha256": board["extraSha256"], "binding": sheet["binding"]}
    prior = {**model, "sha256": file_digest(old), "viewReview": report, "backend": "blender",
             "materials": {cid: build_fixture_part("metal_painted")}}
    request = part_views.feedback(report["faults"])
    parent = {"inputKind": "concept", "built": {cid: prior}, "buildFeedback": {cid: request}}
    invite = source_uv.invitation(parent, cid, "mat", False)
    assert invite == {"sourceUVReview": report["comparisonSha256"]}
    for conflict in ({"finishLocks": {"colour": []}}, {"inputKind": "edit"}, {"viewRequests": {cid: "keep UVs"}},
                     {"buildFeedback": {cid: "some other correction"}},
                     {"built": {cid: {**prior, "viewReview": {**report, "passed": True}}}}):
        assert not source_uv.invitation({**parent, **conflict}, cid, "mat", False)
    assert not source_uv.invitation(parent, cid, "mat", True)
    ctx = FakeCtx(store)
    ctx.run_id = "correction"
    ctx.never_asks = True
    submitted = {"graph": "build", "status": "completed", "parent_run_id": "assembly", "component_id": cid,
                 "parent_interrupt_id": "request",
                 "root_run_id": ctx.root_run_id, "policy": {"asks": "never"}, "input": {"start": "shape"},
                 "output": {"output": prior}}
    monkeypatch.setattr(ctx.records, "run", lambda key: submitted if key == owner.ctx.run_id else
                        {"parent_run_id": "assembly"})
    state = {**invite, "component": {"id": cid, "label": cid}, "sheet": sheet, "start": "mat",
             "previous": prior, "request": request, "comparison": report["comparison"],
             "contract": {"budget": {"textureBudgetPx": 2048}},
             "platform": "pc", "backend": "blender", "pictures": []}
    monkeypatch.setattr(gates, "context", lambda: ctx)
    plan = {"groups": [{"indices": [0], **prior["materials"][cid]}]}

    def select(ctx, prompt, check, **kwargs):
        uv = json.loads(kwargs["files"]["parts.json"].read_bytes())["uv"]
        assert uv["sourceAvailable"] and uv["triangles"] == 12 and uv["atlasSidePx"] > 0
        assert "uvLayout" in prompt
        return answered(check({**plan, "uvLayout": "source"}))

    monkeypatch.setattr(surface.ai, "ask", select)
    selection = surface.mat(state)
    assert surface.route_mat(selection) == "uv"
    state.update(selection)
    assert surface.apply_mat(state, {"action": "revise"})["sourceUVChoice"] == {}
    assert source_uv.choose(plan, None, [cid]) == (plan, None)
    for bad in ("missing", "source", None):
        with pytest.raises(ValueError, match="uvLayout"):
            source_uv.choose({**plan, "uvLayout": bad}, None, [cid])
    chosen = state["sourceUVChoice"]
    uv = surface.uv(state)
    assert calls == ["blender_mcp_runner.py", "blender_mcp_runner.py", "blender_unwrap.py"]
    assert not uv["sourceUVChoice"] and uv["unwrapped"]["report"]["sourceReplay"] == chosen
    assert surface.route_uv({**state, **uv}) == "maps"
    assert file_digest(Path(uv["unwrapped"]["glbPath"])) == file_digest(old)
    with pytest.raises(ValueError, match="Authored UVs"):
        source_uv._proof(_load_glb(old), raw=True, replay=True)
    changed = write_glb_parts(tmp_path / "change.glb", [{**bare, "normals": -bare["normals"]}])
    assert source_uv._proof(_load_glb(changed), raw=True) != chosen["raw"]
    moved = write_glb_parts(tmp_path / "moved.glb", [{**bare, "translation": [0, 0, 1]}])
    with pytest.raises(Problem, match="geometry"):
        source_uv.verify(moved, chosen, prior["materials"])
    with pytest.raises(Problem):
        source_uv.replay(ctx, {**state, "sourceUVChoice": {**chosen, "modelSha256": "changed"}}, tmp_path)
    submitted["parent_interrupt_id"] = None
    with pytest.raises(Problem):
        source_uv.replay(ctx, state, tmp_path)
    submitted["parent_interrupt_id"] = "request"
    Path(model["scriptPath"]).write_text("import bpy\n# changed after approval")
    with pytest.raises(Problem):
        source_uv.replay(ctx, state, tmp_path)
    assert len(calls) == 3

    def retain(ctx, prompt, check, **kwargs):
        assert json.loads(kwargs["files"]["parts.json"].read_bytes())["uv"]["sourceAvailable"] is False
        with pytest.raises(ValueError, match="unavailable"):
            check({**plan, "uvLayout": "source"})
        return answered(check({**plan, "uvLayout": "current"}))

    monkeypatch.setattr(surface.ai, "ask", retain)
    retained = surface.mat({k: v for k, v in state.items() if k != "sourceUVChoice"})
    assert not retained.get("sourceUVChoice") and ctx.logs and surface.route_mat(retained) is None
