"""The model an agent builds through the MCP reaches the workflow step that asked for it.

The agent of a step may not run commands, so it cannot copy a file: the Blender tools put the model into the step's
folder themselves, also when the CLI stopped waiting for the tool.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from _workflow_model3d_helpers import run_context
from blender_env import has_blender
from stage_quality_helpers import make_box_mesh, write_glb_parts

from core_daemon import agent_cli, agent_files, agent_skills
from core_daemon.mcp_compact import MCP_CLIENT_INFO, create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow.model3d import agent_step
from core_daemon.workflow.runtime import total_memory_gb, workers_for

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
def test_blender_build_from_the_steps_script_leaves_output_glb(store, step):
    (step / "build.py").write_text(CUBE, encoding="utf-8")
    mcp = create_compact_mcp(store)
    result = asyncio.run(mcp.call_tool("model_3d", {"action": "blender_build", "params": {
        "script_path": str(step / "build.py"), "preserve_parts": True, "render_4view": False}}))
    reply = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
    assert reply["ok"], reply
    assert reply["data"]["savedTo"] == str(step.resolve() / "output.glb") and (step / "output.glb").is_file()
    assert not reply["data"]["aoBaked"] and not reply["data"]["pbrBaked"]  # baking is a later step of the workflow


@pytest.mark.skipif(not has_blender(), reason="needs Blender")
def test_inline_build_stays_private_until_explicit_import(store, step):
    mcp = create_compact_mcp(store)
    tools = asyncio.run(mcp.list_tools())
    assert [tool.name for tool in tools] == ["model_3d"]
    assert tools[0].inputSchema["properties"]["action"]["enum"] == ["blender_build"]
    result = asyncio.run(mcp.call_tool("model_3d", {"action": "blender_build", "params": {
        "script": CUBE, "preserve_parts": True, "render_4view": False}}))
    reply = result[1] if isinstance(result, tuple) else json.loads(result[0].text)
    assert reply["ok"], reply
    assert (step / "build.py").read_text(encoding="utf-8").strip() == CUBE.strip()
    assert not store.list_assets()
    model = step / "output.glb"
    ident = store.import_path(model)["id"]
    assert [a["id"] for a in store.list_assets()] == [ident]
    store.import_path(model, source="workflow:r:p")
    assert [a["id"] for a in store.list_assets()] == [ident]


def test_long_receipt_atomic_write_keeps_temporary_name_short(tmp_path, monkeypatch):
    target = tmp_path / ("glb-" + "a" * 64 + ".json")
    original = agent_cli.os.replace

    def replace(src, dst):
        assert src.parent == dst.parent and len(src.name) < len(dst.name)
        original(src, dst)

    monkeypatch.setattr(agent_cli.os, "replace", replace)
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
    agent_step._keep_chosen(store, step, step / "output.glb")
    assert (step / "build.py").read_bytes() == b"first"
    assert (step / "output.glb").read_bytes() == store.asset_path(first).read_bytes()


def test_skill_snapshot_is_reused_across_nodes(store, step, monkeypatch):
    nodes = "assetstudio-modeling/workflow-nodes#"
    every = (nodes + "shape", "assetstudio-part-sheets/workflow-nodes#split", nodes + "mat", "assetstudio-motion")

    def said(*refs):
        return agent_skills.workflow_guidance(store, refs, every, step)

    assert "local prototype" in said(nodes + "shape")
    monkeypatch.setattr(agent_skills, "read_skill_layered", lambda *a, **kw: pytest.fail("reloaded"))
    assert "image box" in said("assetstudio-part-sheets/workflow-nodes#split")
    assert "local prototype" not in said(nodes + "mat")
    # A whole skill is installed for the agent, not put into its instructions.
    assert said("assetstudio-motion") == said() == ""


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
            agent_skills.workflow_guidance(store, refs, every, step)
        told = str(stopped.value)
        assert all(part in told for part in ("assetstudio-modeling", "1", ref.partition("/")[2], "Agent 技能")), told
    assert not list(store.root.rglob(".workflow-skills.json"))
    if missing == "section":
        from core_daemon import skill_store

        assert agent_skills.workflow_guidance(store, (mat,), (), step) == "Mine."
        skill_store.reset_override(store, "assetstudio-modeling", "workflow-nodes")
        assert "local prototype" in agent_skills.workflow_guidance(store, (ref,), (), step), "the retry goes on"


def test_only_a_missing_chapter_is_called_missing(store, step):
    """Something else that is wrong with the skill is told as what it is."""
    older_edit(store, "## shape\nMine.\n")
    (store.root / "skills" / "overrides" / "assetstudio-modeling" / "workflow-nodes.md").write_bytes(b"\xff\xfe")
    with pytest.raises(Problem) as stopped:
        agent_skills.workflow_guidance(store, ("assetstudio-modeling/workflow-nodes#shape",), (), step)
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
    assert skill_store.save_override(store, "assetstudio-sfx", "layering-and-foley", "# My own way")["modified"], "a chapter no workflow cuts up"


# ---------------------------------------------------------------- build_glb


def leaves(*names: str, then: Problem | None = None, choose: str | None = None):
    def run(instruction, work_dir, **kwargs):
        for name in names:
            (Path(work_dir) / name).write_bytes(b"last")
        if choose is not None:
            (Path(work_dir) / "output.json").write_text(json.dumps({"assetId": choose}), encoding="utf-8")
        if then is not None:
            raise then
        return "done"

    return run


TIMEOUT = Problem(504, "too long", code="AGENT_TIMEOUT")


def test_a_session_that_ran_out_of_time_still_counts_when_the_model_is_there(store, monkeypatch):
    monkeypatch.setattr(agent_step, "run_cli", leaves("output.glb", "build.py", then=TIMEOUT))
    with run_context(store):
        assert Path(agent_step.build_glb("shape", "build it")["glbPath"]).read_bytes() == b"last"


@pytest.mark.parametrize("names, problem", [
    ((), TIMEOUT), (("build.py",), TIMEOUT), (("output.glb", "build.py"), Problem(502, "CLI broke")),
])
def test_other_failures_stay_failures(store, monkeypatch, names, problem):
    monkeypatch.setattr(agent_step, "run_cli", leaves(*names, then=problem))
    with run_context(store), pytest.raises(Problem) as err:
        agent_step.build_glb("shape", "build it")
    assert err.value is problem


def test_the_agent_can_keep_an_earlier_build(store, monkeypatch, tmp_path):
    good = asset(store, tmp_path)
    monkeypatch.setattr(agent_step, "run_cli", leaves("output.glb", "build.py", choose=good))
    with run_context(store):
        kept = Path(agent_step.build_glb("shape", "build it")["glbPath"])
    assert kept.read_bytes() == store.asset_path(good).read_bytes()
    monkeypatch.setattr(agent_step, "run_cli", leaves("output.glb", "build.py", choose="glb-nothing"))
    with run_context(store), pytest.raises(Problem) as err:
        agent_step.build_glb("shape", "build it")
    assert err.value.status == 422


# ---------------------------------------------------------------- how much runs at once


def test_a_small_machine_runs_fewer_steps_at_once():
    assert [workers_for(gb) for gb in (4, 8, 16, 64, None)] == [2, 3, 6, 6, 4]
    assert (total_memory_gb() or 1) > 0.5
