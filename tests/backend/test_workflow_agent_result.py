"""The model an agent builds through the MCP reaches the workflow step that asked for it.

The agent of a step may not run commands, so it cannot copy a file: the Blender tools put the model into the step's
folder themselves, also when the CLI stopped waiting for the tool.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from _workflow_model3d_helpers import run_context, said
from blender_env import has_blender
from stage_quality_helpers import make_box_mesh, write_glb_parts

from core_daemon import agent_files, agent_skills, ai
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow.model3d import build_session

CUBE = """
import bpy
bpy.ops.mesh.primitive_cube_add(size=1)
bpy.context.object.name = "tower_body"
"""


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


@pytest.fixture
def step(store):
    """The folder of a running step, with the MCP call coming from its agent."""
    folder = store.root / "workflow_runs" / "run1" / "shape" / "tower" / "1"
    folder.mkdir(parents=True)
    token = MCP_CLIENT_INFO.set({"mcp": True, "appRun": True, "workDir": str(folder)})
    yield folder
    MCP_CLIENT_INFO.reset(token)


def asset(store: Store, tmp_path: Path, width: float = 1.0) -> str:
    pos, faces, normals, uvs = make_box_mesh((width, 1.0, 1.0), (0.0, 0.0, 0.0))
    glb = write_glb_parts(tmp_path / f"m{width}.glb", [
        {"name": "body", "positions": pos, "faces": faces, "normals": normals, "uvs": uvs}])
    return store.import_path(glb)["id"]


def test_a_built_model_lands_in_the_steps_folder(store, step, tmp_path):
    first, second = asset(store, tmp_path), asset(store, tmp_path, 2.0)
    agent_files.hand_to_workflow(store, first)
    assert agent_files.hand_to_workflow(store, second) == str(step.resolve() / "output.glb")
    assert (step / "output.glb").read_bytes() == store.asset_path(second).read_bytes()
    assert [p.name for p in step.iterdir()] == ["output.glb"]


@pytest.mark.parametrize("where", ["agent_turns/t1/work", "workflow_runs", "../elsewhere"])
def test_only_a_steps_own_folder_is_written(store, tmp_path, where):
    folder = store.root / where
    folder.mkdir(parents=True, exist_ok=True)
    token = MCP_CLIENT_INFO.set({"mcp": True, "appRun": True, "workDir": str(folder)})
    try:
        assert agent_files.hand_to_workflow(store, asset(store, tmp_path)) is None
    finally:
        MCP_CLIENT_INFO.reset(token)
    assert not (folder / "output.glb").exists()


def test_a_step_may_run_the_script_it_wrote(store, step):
    script = step / "build.py"
    script.write_text("import bpy\n", encoding="utf-8")
    other = step.parent / "2" / "build.py"
    other.parent.mkdir()
    other.write_text("import bpy\n", encoding="utf-8")
    assert agent_files.confine(store, script, "params.script_path") == script.resolve()
    with pytest.raises(Problem):
        agent_files.confine(store, other, "params.script_path")


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
@pytest.mark.parametrize("given", ["script_path", "script"])
def test_a_blender_build_stays_in_the_step_until_it_is_imported(store, step, given):
    script = step / "build.py"
    if given == "script_path":
        script.write_text(CUBE, encoding="utf-8")
    mcp = create_compact_mcp(store)
    tools = asyncio.run(mcp.list_tools())
    assert [tool.name for tool in tools] == ["model_3d"]
    assert tools[0].inputSchema["properties"]["action"]["enum"] == ["blender_build"]
    result = asyncio.run(mcp.call_tool("model_3d", {"action": "blender_build", "params": {
        given: str(script) if given == "script_path" else CUBE, "preserve_parts": True, "render_4view": False}}))
    reply = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
    assert reply["ok"], reply
    model = step / "output.glb"
    assert reply["data"]["savedTo"] == str(model.resolve()) and model.is_file()
    assert not reply["data"]["aoBaked"] and not reply["data"]["pbrBaked"]  # baking is a later step of the workflow
    assert script.read_text(encoding="utf-8").strip() == CUBE.strip()
    assert not store.list_assets()
    ident = store.import_path(model)["id"]
    store.import_path(model, source="workflow:r:p")
    assert [a["id"] for a in store.list_assets()] == [ident]


def test_long_receipt_atomic_write_keeps_temporary_name_short(tmp_path, monkeypatch):
    target = tmp_path / ("glb-" + "a" * 64 + ".json")
    original = agent_files.os.replace

    def replace(src, dst):
        assert src.parent == dst.parent and len(src.name) < len(dst.name)
        original(src, dst)

    monkeypatch.setattr(agent_files.os, "replace", replace)
    agent_files._publish_file(target, b"{}")
    assert target.read_bytes() == b"{}"


def test_recovery_restores_corresponding_script_for_chosen_glb(store, step, tmp_path):
    first, second = asset(store, tmp_path), asset(store, tmp_path, 2.0)
    agent_files.hand_to_workflow(store, first, script=b"first")
    agent_files.hand_to_workflow(store, second, script=b"second")
    (step / "build.py").write_bytes(b"failed edit")
    (step / "output.glb").unlink()
    assert agent_files.restore_workflow_build(store, step)
    assert (step / "build.py").read_bytes() == b"second"
    (step / "output.json").write_text(json.dumps({"assetId": first}))
    build_session.last_build(store, step)
    assert (step / "build.py").read_bytes() == b"first"
    assert (step / "output.glb").read_bytes() == store.asset_path(first).read_bytes()


def test_a_chosen_model_that_was_not_built_here_is_an_error_and_not_the_last_build(store, step, tmp_path):
    agent_files.hand_to_workflow(store, asset(store, tmp_path), script=b"first")
    foreign = asset(store, tmp_path, 2.0)
    for named in (foreign, "the second one"):
        (step / "output.json").write_text(json.dumps({"assetId": named}))
        with pytest.raises(Problem, match="none of the models built here"):
            build_session.last_build(store, step)


def test_skill_snapshot_is_reused_across_nodes(store, step, monkeypatch):
    nodes = "assetstudio-modeling/workflow-nodes#"
    every = (nodes + "shape", "assetstudio-part-sheets/workflow-nodes#split", nodes + "mat", "assetstudio-motion")

    def said(*refs):
        return agent_skills.workflow_guidance(store, refs, every, step, project_id=None)

    assert "local prototype" in said(nodes + "shape")
    monkeypatch.setattr(agent_skills, "read_skill_layered", lambda *a, **kw: pytest.fail("reloaded"))
    assert "image box" in said("assetstudio-part-sheets/workflow-nodes#split")
    assert "local prototype" not in said(nodes + "mat")
    # A whole skill brings its own text and only the names of its other chapters.
    whole = said("assetstudio-motion")
    assert "# Motion workshop" in whole and "- assetstudio-motion/design: Designing a motion" in whole and "one after the other" not in whole.split("Further chapters")[1]
    assert said() == ""


def older_edit(store, text, skill="assetstudio-modeling", chapter="workflow-nodes"):
    """A local version from before the app checked it on saving."""
    folder = store.root / "skills" / "overrides" / skill
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{chapter}.md").write_text(text, encoding="utf-8")


@pytest.mark.parametrize("missing", ["section", "chapter"])
def test_a_text_missing_from_the_local_version_stops_the_run_and_is_named(store, step, monkeypatch, missing):
    ref = "assetstudio-modeling/workflow-nodes#shape" if missing == "section" else "assetstudio-modeling/left_out"
    if missing == "section":
        older_edit(store, "## mat\nMine.\n")
    mat = "assetstudio-modeling/workflow-nodes#mat"
    for refs, every in (((ref,), ()), ((mat,), (mat, ref))):  # also when only a later step of the workflow needs it
        with pytest.raises(Problem) as stopped:
            agent_skills.workflow_guidance(store, refs, every, step, project_id=None)
        told = str(stopped.value)
        assert all(part in told for part in ("assetstudio-modeling", "1", ref.partition("/")[2], "Agent 技能")), told
    assert not list(store.root.rglob(".workflow-skills.json"))
    if missing == "section":
        from core_daemon import skill_store

        assert agent_skills.workflow_guidance(store, (mat,), (), step, project_id=None) == "Mine."
        skill_store.reset_override(store, "assetstudio-modeling", "workflow-nodes")
        assert "local prototype" in agent_skills.workflow_guidance(store, (ref,), (), step, project_id=None), "the retry goes on"


def test_only_a_missing_chapter_is_called_missing(store, step):
    """Something else that is wrong with the skill is told as what it is."""
    older_edit(store, "## shape\nMine.\n")
    (store.root / "skills" / "overrides" / "assetstudio-modeling" / "workflow-nodes.md").write_bytes(b"\xff\xfe")
    with pytest.raises(Problem) as stopped:
        agent_skills.workflow_guidance(store, ("assetstudio-modeling/workflow-nodes#shape",), (), step, project_id=None)
    assert stopped.value.code == "SKILL_OVERRIDE_CORRUPT"


def test_a_local_version_without_a_section_the_workflows_use_is_not_saved(store):
    from core_daemon import skill_store

    official = skill_store.read_official_chapter(store, "assetstudio-modeling", "workflow-nodes")[0]
    with pytest.raises(Problem) as refused:
        skill_store.save_override(store, "assetstudio-modeling", "workflow-nodes", official.replace("## shape\n", "## outline\n"))
    assert refused.value.status == 422 and "## shape" in str(refused.value) and "## mat" not in str(refused.value)
    assert skill_store.get_override(store, "assetstudio-modeling", "workflow-nodes") is None
    changed = official.replace("## shape\n", "## shape\nKeep the silhouette first.\n")
    assert skill_store.save_override(store, "assetstudio-modeling", "workflow-nodes", changed)["modified"]
    assert skill_store.save_override(store, "assetstudio-sfx", "design", "# My own way")["modified"], "a chapter no workflow cuts up"


def test_what_was_learned_comes_with_each_section_and_is_counted_once(store, step):
    from core_daemon import skill_store

    older_edit(store, "## shape\nMine.\n## mat\nMine too.\n")
    learned = skill_store.add_lesson(store, skill="assetstudio-modeling/workflow-nodes", situation="a part has a slot",
                                     lesson="Cut the slot last.", author_kind="user")

    def delivered():
        return next(row["deliveredCount"] for row in skill_store.list_lessons(store) if row["id"] == learned["id"])

    for count, (section, text) in enumerate((("shape", "Mine."), ("mat", "Mine too.")), 1):
        said = agent_skills.workflow_guidance(store, (f"assetstudio-modeling/workflow-nodes#{section}",), (), step, project_id=None)
        assert said.startswith(text + "\n") and said.endswith("Cut the slot last.") and delivered() == count


@pytest.mark.parametrize("name", ["assetstudio-motion/design", "assetstudio-vfx/design"])
def test_a_step_that_asks_a_model_itself_has_the_chapter_as_pinned_for_its_run(store, tmp_path, name):
    from core_daemon import designing, skill_store

    skill, title = name.split("/")
    skill_store.save_override(store, skill, title, "Mine, first.")
    with run_context(store) as ctx:
        ctx.run_dir, ctx.skills = tmp_path, lambda: ((name,), (name,))
        assert designing.chapter(name, store)[0] == "Mine, first."
        skill_store.save_override(store, skill, title, "Mine, second.")
        assert designing.chapter(name, store)[0] == "Mine, first."
    assert designing.chapter(name, store)[0] == "Mine, second."


def test_a_step_that_asks_a_model_itself_stops_when_the_version_in_effect_lacks_its_chapter(store, tmp_path, monkeypatch):
    from core_daemon import designing

    def older(ref, chapter=None, **_):
        raise Problem(404, "no such chapter", code="SKILL_CHAPTER_MISSING")

    monkeypatch.setattr(agent_skills, "read_skill_layered", older)
    with run_context(store) as ctx:
        ctx.run_dir, ctx.skills = tmp_path, lambda: (("assetstudio-vfx/design",), ("assetstudio-vfx/design",))
        with pytest.raises(Problem) as stopped:
            designing.chapter("assetstudio-vfx/design", store)
    assert "assetstudio-vfx" in str(stopped.value) and "design" in str(stopped.value)


# ---------------------------------------------------------------- the session that builds a part


def leaves(*names: str, then: Problem | None = None, choose: str | None = None):
    def run(ctx, instruction, work_dir, **kwargs):
        for name in names:
            (work_dir / name).write_bytes(b"last")
        if choose is not None:
            (work_dir / "output.json").write_text(json.dumps({"assetId": choose}), encoding="utf-8")
        if then is not None:
            raise then
        return said(work_dir, "done")

    return run


def built(ctx) -> Path:
    return Path(build_session.build(ctx, "build it", ctx.new_dir(), title="tower")["glbPath"])


TIMEOUT = Problem(504, "too long", code="AGENT_TIMEOUT")


@pytest.mark.parametrize("names, problem, kept", [
    pytest.param(("output.glb", "build.py"), TIMEOUT, True, id="timeout-with-a-model"),
    pytest.param((), TIMEOUT, False, id="timeout-with-nothing"),
    pytest.param(("build.py",), TIMEOUT, False, id="timeout-with-only-a-script"),
    pytest.param(("output.glb", "build.py"), Problem(502, "CLI broke"), False, id="cli-error-with-a-model"),
])
def test_only_a_session_that_ran_out_of_time_with_a_model_still_counts(store, monkeypatch, names, problem, kept):
    monkeypatch.setattr(ai, "run_session", leaves(*names, then=problem))
    with run_context(store) as ctx:
        if kept:
            assert built(ctx).read_bytes() == b"last"
            return
        with pytest.raises(Problem) as err:
            built(ctx)
    assert err.value is problem


def test_the_agent_can_keep_an_earlier_build(store, monkeypatch, tmp_path):
    good = asset(store, tmp_path)
    monkeypatch.setattr(ai, "run_session", leaves("output.glb", "build.py", choose=good))
    with run_context(store) as ctx:
        kept = built(ctx)
    assert kept.read_bytes() == store.asset_path(good).read_bytes()
    monkeypatch.setattr(ai, "run_session", leaves("output.glb", "build.py", choose="glb-nothing"))
    with run_context(store) as ctx, pytest.raises(Problem) as err:
        built(ctx)
    assert err.value.status == 422
