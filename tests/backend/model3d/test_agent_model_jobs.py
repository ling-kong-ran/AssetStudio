"""Agent modelling jobs: running the CLI, what a delivery needs, how a stopped job ends, and the assistant around them."""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import textwrap
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from core_daemon import agent_model_jobs, ai, live_turns, run_program, studio_agent
from core_daemon.ai import agent, channels, events, programs
from core_daemon.const import const
from core_daemon.sound_design import make
from core_daemon.store import Problem, Store

from ai_stand_ins import in_place_of_the_network
from glb_fixture import sample_glb
from joint_fixtures import chest
from other_programs import installed, started_instead
from places import ROOT
from sound_designs import PLATE
from test_fidelity import _shape, _sheet, _views


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "data")


@pytest.fixture()
def sheet(tmp_path: Path) -> Path:
    return _sheet(_views(_shape()), tmp_path / "ref_sheet.png")


def _write_fake_agent_script(path: Path, mode: str, store_root: Path, render_img: Path) -> Path:
    code = textwrap.dedent(
        f"""\
        import asyncio
        import json
        import re
        import sys
        import time
        from pathlib import Path

        sys.path.insert(0, {str(ROOT)!r})
        from core_daemon.mcp_compact import create_compact_mcp
        from core_daemon.store import Store

        args = " ".join(sys.argv[1:])
        m = re.search(r"am_[a-f0-9]{{12}}", args)
        task_id = m.group(0) if m else ""
        print(f"FAKE_AGENT_START mode={mode!r} task_id={{task_id}}", flush=True)

        if {mode!r} == "crash":
            print("SIMULATED_CRASH_LINE_1", flush=True)
            print("SIMULATED_CRASH_LINE_2_TAIL", flush=True)
            sys.exit(2)

        from core_daemon import agent_model_jobs

        store = Store(Path({str(store_root)!r}))
        mcp = create_compact_mcp(store)
        sess_dir = store.root / "blender_sessions" / task_id
        asset = store.import_path(Path({str(chest(path.with_suffix(".glb")))!r}), source="test")

        async def run():
            tool = mcp._tool_manager.get_tool("model_3d")
            g = await tool.fn(action="task_get", params={{"task_id": task_id}})
            assert g["ok"], g
            # Stands in for the server scoring session renders (audit_diff -> _fidelity_for).
            agent_model_jobs.record_server_score(sess_dir, {{
                "isoScored": True,
                "overallScore": 93.4,
                "orthoGeometryScore": 94.2,
                "constructionViews": ["top", "side", "front"],
                "heldOutViews": ["iso"],
                "perView": {{"iso": {{"overall": 93.4, "role": "held_out"}}}},
            }})
            render = sess_dir / "captures_iso.png"
            render.write_bytes(Path({str(render_img)!r}).read_bytes())
            u = await tool.fn(
                action="task_update",
                params={{
                    "task_id": task_id,
                    "stage": "modeling",
                    "progress": 60,
                    "message": "第 1 轮评分完成",
                    "round": {{
                        "round": 1,
                        "fidelity": {{"isoScored": True, "perView": {{"iso": {{"overall": 1.0}}}}}},
                        "renders": {{"iso": str(render)}},
                        "note": "round 1 passed",
                    }},
                }},
            )
            assert u["ok"], u
            c = await tool.fn(
                action="task_complete",
                params={{"task_id": task_id, "asset_id": asset["id"]}},
            )
            assert c["ok"], c
            print("FAKE_AGENT_DONE", flush=True)

        asyncio.run(run())
        """
    )
    path.write_text(code, encoding="utf-8")
    return path


@pytest.fixture()
def fake_cli(store: Store, sheet: Path, tmp_path: Path, monkeypatch):
    """Runs the script above in place of the installed CLI, with the config files the real command would get."""
    def use(mode: str) -> None:
        script = _write_fake_agent_script(tmp_path / f"fake_{mode}.py", mode, store.root, sheet)

        def command(text: str, folder: Path) -> list[str]:
            assert "Bearer" in (folder / "mcp_config.json").read_text(encoding="utf-8")
            return [sys.executable, str(script), text]

        started_instead(monkeypatch, "claude", command)
    return use


def _use_script(store: Store, tmp_path: Path, name: str, code: str) -> None:
    """Makes a Python script the custom CLI the user has chosen and allowed."""
    script = tmp_path / f"{name}.py"
    script.write_text(textwrap.dedent(code), encoding="utf-8")
    programs.save_cli_settings(store, preferred_cli="custom", allow_unrestricted={"custom": True}, custom_cli_name=name,
                              custom_cli_command=sys.executable, custom_cli_args=f'"{script}" --prompt {{prompt}}')


# --- running the CLI ---------------------------------------------------------------------


def test_fake_cli_completes_agent_modeling_job_and_cleans_mcp_config(store: Store, sheet: Path, fake_cli) -> None:
    fake_cli("ok")
    job = agent_model_jobs.start_job(store, ref_image_path=sheet, prompt="测试四视图建模", name="测试件", run_async=False)
    assert job["stage"] == "completed" and job["assetId"], job
    # The agent's own `fidelity` (iso 1.0) is ignored; the server score (93.4) is what counts.
    assert job["best"]["passed"] is True and job["best"]["isoOverall"] == pytest.approx(93.4, abs=0.05)
    assert len(job["rounds"]) == 1 and "iso" in job["rounds"][0]["renderUrls"]
    assert not (store.root / "agent_model_jobs" / job["id"] / "mcp_config.json").exists()  # it holds the token


def test_fake_cli_early_exit_marks_failed_with_log_tail(store: Store, sheet: Path, fake_cli, monkeypatch) -> None:
    fake_cli("crash")
    job = agent_model_jobs.start_job(store, ref_image_path=sheet, prompt="崩溃测试", run_async=False)
    assert job["stage"] == "failed"
    assert job["message"] == "agent 提前退出" and "exit 2" in job["error"] and "SIMULATED_CRASH_LINE_2_TAIL" in job["error"]

    log = agent_model_jobs._job_dir(store, job["id"]) / "agent.log"
    assert log.is_file()

    def denied(self, *_args, **_options):
        raise OSError("io denied")

    monkeypatch.setattr(Path, "read_text", denied)
    assert "unable to read" in agent_model_jobs._tail_log(log) and "io denied" in agent_model_jobs._tail_log(log)


def test_a_job_needs_a_picture_and_one_picture_becomes_a_component_job(store: Store, tmp_path: Path, monkeypatch) -> None:
    launched = []
    installed(monkeypatch, "claude")
    monkeypatch.setattr(agent_model_jobs, "launch", lambda _store, job_id, **_kw: launched.append(job_id))
    with pytest.raises(Problem) as err:
        agent_model_jobs.start_job(store, prompt="一个金属零件", run_async=False)
    assert err.value.status == 422 and err.value.code == "NEEDS_SHEET" and err.value.extra["inputKind"] == "text"
    assert launched == []

    picture = tmp_path / "one.png"  # only one quarter is filled, so it is no four-view sheet
    image = Image.new("RGB", (320, 320), (250, 250, 252))
    image.paste((80, 120, 180), (30, 30, 120, 120))
    image.save(picture)
    agent_model_jobs.start_job(store, ref_image_path=picture, prompt="单图测试", run_async=False)
    job_id, = launched
    assert agent_model_jobs.get_job(store, job_id)["componentWorkflow"] is True


def test_a_retried_component_job_keeps_its_drawings_and_knows_why_the_last_one_stopped(
    store: Store, sheet: Path, tmp_path: Path, monkeypatch
) -> None:
    # The first agent has the parts drawn, then finds that something is missing and says so.
    script = tmp_path / "agent.py"
    script.write_text(textwrap.dedent(f"""\
        import sys
        from pathlib import Path

        sys.path.insert(0, {str(ROOT)!r})
        from core_daemon import agent_model_jobs, component_sheets
        from core_daemon.store import Store

        store, task = Store(Path({str(store.root)!r})), sys.argv[1]
        drawn = component_sheets.component_views(store, ref_image_path={str(sheet)!r}, target_length=2.0)
        agent_model_jobs.attach_component_set(store, task, None, drawn["id"])
        agent_model_jobs.task_fail(store, task, reason="Tripo is not logged in")
        """), "utf8")
    seen = []

    def command(_text, folder):
        seen.append(agent_model_jobs.task_get(store, folder.name))
        return [sys.executable, *([str(script), folder.name] if len(seen) == 1 else ["-c", "pass"])]

    started_instead(monkeypatch, "claude", command)
    first = agent_model_jobs.start_job(store, ref_image_path=sheet, component_workflow=True, run_async=False)
    assert first["stage"] == "failed" and first["error"] == "Tripo is not logged in"
    drawn, = (store.exports / "component_views").glob("cs_*")
    assert first["componentSetId"] == drawn.name and seen[0]["previousError"] is None
    again = agent_model_jobs.retry_job(store, first["id"], run_async=False)
    assert again["id"] != first["id"] and again["componentSetId"] == drawn.name
    assert seen[1]["componentSetId"] == drawn.name and seen[1]["previousError"] == "Tripo is not logged in"
    assert len(list((store.exports / "component_views").glob("cs_*"))) == 1


def test_delete_running_job_terminates_subprocess(store: Store, sheet: Path, tmp_path: Path, monkeypatch) -> None:
    started, over = tmp_path / "started", tmp_path / "over"
    script = tmp_path / "hangs.py"
    script.write_text(
        f"import pathlib, time\npathlib.Path({str(started)!r}).touch()\ntime.sleep(20)\npathlib.Path({str(over)!r}).touch()\n", encoding="utf-8")
    started_instead(monkeypatch, "claude", script)
    launches, run = [], run_program.run
    monkeypatch.setattr(run_program, "run", lambda *a, **kw: launches.append(run(*a, **kw)))

    jid = agent_model_jobs.start_job(store, ref_image_path=sheet, prompt="运行中删除测试", run_async=True)["id"]
    until = time.monotonic() + 30
    while not started.exists() and time.monotonic() < until:
        time.sleep(0.05)
    assert started.exists()

    began = time.monotonic()
    assert agent_model_jobs.delete_job(store, jid)["ok"] is True and time.monotonic() - began < 15
    assert launches and not over.exists()  # the program was ended
    assert not (store.root / "agent_model_jobs" / jid).exists()
    assert not list(store.stage.glob("deleted_job_*"))


def _queued_job(store: Store) -> tuple[str, Path]:
    job_id = f"am_{uuid.uuid4().hex[:12]}"
    folder = agent_model_jobs._job_dir(store, job_id)
    folder.mkdir(parents=True)
    agent_model_jobs._write(store, {"id": job_id, "stage": "queued", "progress": 0, "input": {}, "createdAt": 1})
    return job_id, folder


@pytest.mark.parametrize("stopped", [True, False])
def test_a_job_deleted_while_its_agent_ends_does_not_come_back(tmp_path: Path, monkeypatch, stopped: bool) -> None:
    store = Store(tmp_path / "data")
    job_id, folder = _queued_job(store)

    def command(*_):
        if stopped:
            agent_model_jobs._CANCELLED.add(job_id)
        return [sys.executable, "-c", ""]

    started_instead(monkeypatch, "claude", command)
    read = agent_model_jobs._read_raw

    def deleted_after_reading(store_, id_):
        job = read(store_, id_)
        if job and job["stage"] == "launching":
            shutil.rmtree(folder)
        return job

    monkeypatch.setattr(agent_model_jobs, "_read_raw", deleted_after_reading)
    result = agent_model_jobs.launch(store, job_id, cli_name="claude")
    assert result == {"id": job_id, "stage": "cancelled"}
    assert not folder.exists()


def test_a_job_deleted_while_its_parts_are_modelled_does_not_come_back(tmp_path: Path, monkeypatch) -> None:
    from core_daemon import component_parallel, component_parallel_assembly

    store = Store(tmp_path / "data")
    job_id, folder = _queued_job(store)
    installed(monkeypatch, "claude")

    def deleted_meanwhile(store_, *, job_dir, **kw):
        shutil.rmtree(folder)
        with pytest.raises(Problem) as gone:
            component_parallel.save_parallel_state(job_dir, {"components": {}, "stage": "cancelled"})
        assert gone.value.status == 404
        return {"stage": "cancelled"}

    monkeypatch.setattr(component_parallel_assembly, "execute_component_parallel_pipeline", deleted_meanwhile)
    with pytest.raises(Problem) as gone:
        agent_model_jobs.run_component_parallel_job(store, job_id, manifest_override={"components": []})
    assert gone.value.status == 404 and not folder.exists()
    assert job_id not in agent_model_jobs._LIVE


@pytest.mark.parametrize("kind", ["agent job", "single asset"])
def test_a_job_whose_files_are_in_use_is_reported_and_stays_whole(store: Store, monkeypatch, kind: str) -> None:
    if kind == "agent job":
        jid, folder = "am_0123456789ab", store.root / "agent_model_jobs" / "am_0123456789ab"
    else:
        jid = "sa_" + "0" * 20
        folder = agent_model_jobs._single_assets_root(store) / jid
    folder.mkdir(parents=True)
    (folder / "job.json").write_text("{}", encoding="utf-8")
    (folder / "agent.log").write_text("still written to", encoding="utf-8")
    real = os.replace

    def busy(src, dst):
        if Path(src) == folder:
            raise PermissionError(13, "in use", str(src))
        real(src, dst)

    monkeypatch.setattr(agent_model_jobs.os, "replace", busy)
    monkeypatch.setitem(agent_model_jobs._delete_job_dir.__kwdefaults__, "wait_s", 0)
    with pytest.raises(Problem) as refused:
        agent_model_jobs.delete_job(store, jid)
    assert refused.value.status == 409 and refused.value.code == "JOB_FILES_IN_USE"
    assert sorted(p.name for p in folder.iterdir()) == ["agent.log", "job.json"]
    assert not list(store.stage.glob("deleted_job_*"))

    monkeypatch.setattr(agent_model_jobs.os, "replace", real)
    assert agent_model_jobs.delete_job(store, jid)["deleted"] == jid and not folder.exists()


# --- what a delivery needs ---------------------------------------------------------------


@pytest.fixture()
def task(store: Store, sheet: Path, tmp_path: Path):
    """A started task: (task id, folder of its Blender session, id of a model in the library)."""
    tid = agent_model_jobs.task_start(store, ref_image_path=sheet, prompt="校验斜视评分")["taskId"]
    return tid, store.root / "blender_sessions" / tid, store.import_path(chest(tmp_path / "model.glb"), source="test")["id"]


def _score(iso: float, role: str = "held_out", **more) -> dict:
    return {"isoScored": True, "orthoGeometryScore": 95.0, "constructionViews": ["top", "side", "front"],
            "perView": {"iso": {"overall": iso, "role": role}}, **more}


def test_a_task_completes_only_with_a_server_score_of_a_held_out_view(store: Store, task) -> None:
    tid, session, asset = task

    def refused(why: str, asset_id: str = asset, status: int = 422) -> None:
        with pytest.raises(Problem) as err:
            agent_model_jobs.task_complete(store, tid, asset_id=asset_id)
        assert err.value.status == status, why

    refused("no round at all")
    # What the agent says about its own work is ignored, and so is a session it names by another key.
    job = agent_model_jobs.task_update(store, tid, round_data={"round": 1, "fidelity": _score(99.0), "sessionId": "sess_b"})
    first = job["rounds"][0]
    assert (first["scored"], first["fidelity"], first["sessionId"]) == (False, {}, tid) and job["best"]["passed"] is False
    refused("a score the agent made up")
    for why, score in (
        ("no fitted iso camera", {"isoScored": False, "orthoGeometryScore": 95.0, "perView": {"top": {"overall": 95.0}}}),
        ("iso used for construction", _score(97.0, "construction", constructionViews=["top", "side", "front", "iso"])),
    ):
        agent_model_jobs.record_server_score(session, score)
        assert agent_model_jobs.task_update(store, tid, round_data={"round": 1})["best"]["passed"] is False, why
        refused(why)

    agent_model_jobs.record_server_score(session, _score(82.0))
    agent_model_jobs.task_update(store, tid, round_data={"round": 2})
    refused("an asset that is not in the library", "does-not-exist", 404)
    done = agent_model_jobs.task_complete(store, tid, asset_id=asset)
    assert done["stage"] == "completed" and done["best"]["passed"] is False  # 82 < 90: delivered, not passed


def test_a_round_refuses_renders_from_elsewhere_and_scores_it_cannot_read(store: Store, task, tmp_path: Path) -> None:
    tid, session, _asset = task
    outside = tmp_path / "elsewhere.png"
    Image.new("RGB", (8, 8)).save(outside)
    with pytest.raises(Problem) as err:
        agent_model_jobs.task_update(store, tid, round_data={"round": 1, "renders": {"iso": str(outside)}})
    assert err.value.status == 422
    session.mkdir(parents=True, exist_ok=True)
    (session / agent_model_jobs._SCORE_LOG).write_text("{not json\n", encoding="utf-8")
    with pytest.raises(Problem) as err:
        agent_model_jobs.task_update(store, tid, round_data={"round": 1, "score_id": "sc_1"})
    assert err.value.status == 500


def test_task_update_cannot_set_terminal_stage_or_touch_finished_task(store: Store, task) -> None:
    tid, _session, asset = task
    for stage in ("completed", "failed", "cancelled"):
        with pytest.raises(Problem) as err:
            agent_model_jobs.task_update(store, tid, stage=stage)
        assert err.value.status == 422, stage
    assert agent_model_jobs.get_job(store, tid)["stage"] != "completed"
    agent_model_jobs.task_fail(store, tid, reason="测试失败")
    for change in (lambda: agent_model_jobs.task_update(store, tid, stage="modeling"),
                   lambda: agent_model_jobs.task_complete(store, tid, asset_id=asset)):
        with pytest.raises(Problem) as err:
            change()
        assert err.value.status == 409


# --- the list of jobs --------------------------------------------------------------------


def test_list_jobs_surfaces_single_asset_jobs_and_media(store: Store) -> None:
    sa_id = "sa_0123456789abcdef0123"
    sa_dir = store.exports / "single_assets" / sa_id
    (sa_dir / "v1").mkdir(parents=True)
    (sa_dir / "views").mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 60, 90)).save(sa_dir / "concept.png")
    Image.new("RGB", (64, 64), (50, 90, 120)).save(sa_dir / "v1" / "check.jpg")
    Image.new("RGB", (64, 64), (70, 110, 140)).save(sa_dir / "views" / "rulers.png")
    (sa_dir / "job.json").write_text(
        json.dumps({
            "id": sa_id,
            "name": "FrostBastion",
            "stage": "completed",
            "createdAt": time.time(),
            "revisions": [
                {
                    "revision": 1,
                    "sourceAsset": "glb-demo",
                    "check": {
                        "triangles": 12000,
                        "turnaround": {
                            "ready": True,
                            "meanMatch": 93.5,
                            "views": {"front": {"match": 92.0}, "top": {"match": 95.0}},
                        },
                    },
                }
            ],
            "delivery": {"asset": {"id": "glb-demo"}, "path": str(sa_dir / "lod0.glb"), "lods": [{"triangles": 12000}]},
        }),
        encoding="utf-8",
    )

    jobs = agent_model_jobs.list_jobs(store)
    found = next(j for j in jobs if j["id"] == sa_id)
    assert found["stage"] == "completed"
    assert found["assetId"] == "glb-demo"
    assert found["hasLog"] is False
    assert found["referenceCheck"]["available"] is False
    assert found["rounds"][0]["renderUrls"]["check"].endswith("v1__check.jpg")
    assert found["rounds"][0]["renderUrls"]["rulers"].endswith("views__rulers.png")
    assert agent_model_jobs.get_media_path(store, sa_id, "v1__check.jpg").is_file()
    assert agent_model_jobs.delete_job(store, sa_id)["deleted"] == sa_id
    assert not sa_dir.exists()


def _single_asset(store: Store, key: str, **record) -> Path:
    folder = store.exports / "single_assets" / key
    folder.mkdir(parents=True)
    Image.new("RGB", (64, 64), (30, 60, 90)).save(folder / "concept.png")
    record = {"id": key, "name": "Fortress", "stage": "planning", "revisions": [], "turnaround": {"status": "needed"}, **record}
    (folder / "job.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_a_job_nobody_works_on_any_more_ends_as_failed(store: Store, tmp_path: Path) -> None:
    def stage(key: str) -> str:
        return agent_model_jobs.get_job(store, key)["stage"]

    picture = tmp_path / "concept.png"
    Image.new("RGB", (512, 512), (40, 80, 130)).save(picture)
    idle = time.time() - (const("wait.outside_agent") + 30)

    # A task of the user's own agent. One picture has no four views to compare it with.
    job = agent_model_jobs.task_start(store, ref_image_path=picture, name="Fortress", component_workflow=True)["job"]
    assert job["input"]["kind"] == "image" and job["hasLog"] is False
    assert job["referenceCheck"]["available"] is False and job["referenceCheck"]["geometryCeiling"] is None
    record = {**agent_model_jobs._read_raw(store, job["id"]), "updatedAt": idle}
    (agent_model_jobs._job_dir(store, job["id"]) / "job.json").write_text(json.dumps(record), encoding="utf-8")
    assert stage(job["id"]) == "failed" and agent_model_jobs.get_job(store, job["id"])["error"]

    # A single asset: idle, but not while a live process holds it.
    key = "sa_" + "a" * 20
    folder = _single_asset(store, key)
    os.utime(folder / "job.json", (idle, idle))
    assert stage(key) == "failed"
    (folder / "active").write_text(str(os.getpid()), encoding="utf-8")
    assert stage(key) == "modeling"

    # Both kinds belong to a turn of the app: they go on while it runs and end with it.
    turn, _cancel = live_turns.create("build fortress", store=store, scope="model")
    linked = "sa_" + "b" * 20
    _single_asset(store, linked, turnId=turn["id"])
    task = agent_model_jobs.task_start(store, ref_image_path=picture, name="LinkedTask", turn_id=turn["id"])["taskId"]
    assert stage(linked) == "modeling" and stage(task) != "failed"
    live_turns.finish(turn["id"], status="failed", error="CLI timed out")
    assert stage(linked) == stage(task) == "failed"


# --- the assistant and the planner on the same CLI ---------------------------------------


def test_one_agent_program_answers_questions_and_is_the_assistant(store: Store, tmp_path: Path) -> None:
    _use_script(store, tmp_path, "UniversalCLI", """\
        import json, os
        if os.environ.get("ASSETSTUDIO_MCP_URL"):
            print(json.dumps({"event": "tool_call", "tool": "vfx", "ok": True}))
            print(json.dumps({"event": "result", "response": "已通过全局 MCP 完成特效与动作编排"}))
        else:
            print(json.dumps({"name": "cli_jump", "fps": 30}))
        """)
    assert ai.ask(ai.Outside(store), "plan a jump", dict).value["name"] == "cli_jump"

    res = studio_agent.run_studio_agent(store, message="帮我添加一个火焰特效并生成跳跃动作",
                                        context={"workspaceSummary": {"tab": "vfx", "frame": 0, "items": []}})
    assert res["ok"] is True and res["mode"] == "program" and res["provider"]["name"] == "UniversalCLI"
    assert "全局 MCP" in res["reply"] and res["toolLogs"][0]["tool"] == "vfx"


def test_the_assistant_without_a_provider_says_so(store: Store, monkeypatch) -> None:
    installed(monkeypatch)
    for ask in (studio_agent.run_studio_agent, studio_agent.start_studio_agent_turn):
        with pytest.raises(Problem) as err:
            ask(store, message="添加特效")
        assert err.value.code == "AGENT_NOT_CONFIGURED"
    # A program that is there and may not run is another matter: the person is told what to switch on.
    installed(monkeypatch, "cursor")
    with pytest.raises(Problem) as err:
        studio_agent.start_studio_agent_turn(store, message="添加特效")
    assert err.value.code == "AGENT_CLI_UNRESTRICTED" and live_turns.list_turns(store) == []


def test_the_assistants_tools_refuse_missing_or_unknown_arguments(store: Store, monkeypatch) -> None:
    first_only = {"workspaceSummary": {"items": [{"id": "fx-first"}], "selectedItemId": None}}
    selected = {"workspaceSummary": {"selectedItemId": "fx-first"}}
    layer = {"layerId": "glow", "field": "opacity", "value": "0.5"}
    commands: list[dict] = []

    def use(tool: str, args: dict, context: dict | None = None) -> dict:
        return studio_agent._exec_tool(store, tool, args, context or {}, commands, [])

    for tool, args, context in (
        ("update_vfx_item", {"scale": 2.0}, first_only),  # the first effect is not the one that was meant
        ("set_vfx_layer", layer, first_only),
        ("set_vfx_layer", {**layer, "value": "half"}, selected),
        ("add_scene_actor", {"assetId": "a1"}, None),
        ("add_sound", {"startFrame": 3}, None),
        ("add_sound", {"audioId": "feedfeedfeedfeed"}, None),
        ("start_sound_task", {"prompt": " "}, None),
        ("list_catalog", {"scope": "unknown"}, None),
        ("scene_control", {"action": "bogus"}, None),
        ("scene_control", {"action": "seek"}, None),
        ("scene_control", {"action": "switch_tab", "tab": "bogus"}, None),
        ("scene_control", {"action": "rename_scene", "name": "   "}, None),
    ):
        assert use(tool, args, context)["ok"] is False and commands == [], (tool, args)

    use("set_vfx_layer", {"layerId": "glow", "field": "motion.gravity", "value": "[0, -9.8, 0]"}, selected)
    assert commands == [{"type": "vfx.layer.set", "id": "fx-first", "layerId": "glow", "field": "motion.gravity", "value": [0, -9.8, 0]}]
    assert use("add_scene_actor", {"assetId": "a1", "role": "prop"})["ok"] and commands[-1]["actor"]["role"] == "prop"
    bell, = make.save(store, PLATE, {}, name="Bell", category="sfx", prompt="a bell in a tower")
    listed, = studio_agent._exec_tool(store, "list_catalog", {"scope": "sounds"}, {}, [], [])["sounds"]
    assert (listed["id"], listed["description"]) == (bell["id"], "a bell in a tower")
    assert use("add_sound", {"audioId": bell["id"], "volume": 0.5}, {"workspaceSummary": {"frame": 24}})["ok"]
    placed = commands[-1]["audio"]
    assert commands[-1]["type"] == "audio.add" and (placed["audioId"], placed["startFrame"], placed["volume"]) == (bell["id"], 24, 0.5)


def test_the_assistant_passes_a_broken_catalogue_on(store: Store, monkeypatch) -> None:
    def broken(_family):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(studio_agent.library, "rows", broken)
    with pytest.raises(RuntimeError, match="catalog down"):
        studio_agent._system_prompt(store, {})
    listed = studio_agent._exec_tool(store, "list_catalog", {"scope": "models"}, {}, [], [])
    assert listed["ok"] is False and "catalog down" in listed["error"]


def test_a_reply_the_assistant_cannot_use_is_an_error(store: Store, monkeypatch) -> None:
    channel = {"id": "own", "name": "Own", "protocol": "openai", "baseUrl": "http://127.0.0.1:9999", "apiKey": "k", "model": "m"}
    # Arguments that are no JSON are told to the model as an error of the tool instead of running it with {}.
    call = {"id": "tc-1", "type": "function", "function": {"name": "add_scene_actor", "arguments": "{broken json"}}
    replies = iter([{"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [call]}}]},
                    {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "noted"}}]}])
    sent: list[dict] = []

    def provider(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=next(replies))

    in_place_of_the_network(monkeypatch, provider)
    monkeypatch.setattr(channels, "get_active_llm_config", lambda *a, **k: channel)
    done = studio_agent.run_studio_agent(store, message="place actor")
    assert done["reply"] == "noted" and done["workspaceCommands"] == []
    log, = done["toolLogs"]
    assert log["ok"] is False and "Invalid JSON" in log["summary"]
    answer, = [m for m in sent[1]["messages"] if m.get("role") == "tool"]
    assert json.loads(answer["content"])["ok"] is False

    # An answer without an answer in it is an error, not a success.
    for protocol, empty in (("openai", {"choices": []}), ("gemini", {"candidates": []})):
        replies = iter([empty])
        monkeypatch.setattr(channels, "get_active_llm_config", lambda *a, protocol=protocol, **k: {**channel, "protocol": protocol})
        with pytest.raises(Problem) as err:
            studio_agent.run_studio_agent(store, message="hi")
        assert (err.value.status, err.value.code) == (503, "CHANNEL_UNUSABLE"), empty


def test_global_assistant_session_persistence_and_reset(store: Store, tmp_path: Path) -> None:
    _use_script(store, tmp_path, "SessionCLI", """\
        import json
        from pathlib import Path
        marker = Path.cwd() / "turn_count.txt"
        n = int(marker.read_text()) + 1 if marker.exists() else 1
        marker.write_text(str(n))
        print(json.dumps({"event": "result", "conversation_id": "conv_abc123", "response": f"turn={n}"}))
        """)

    def turn(text: str) -> str:
        return studio_agent.run_studio_agent(store, message=text, session_id="sid_test_1")["reply"]

    try:
        assert turn("第一轮") == "turn=1"
        assert turn("第二轮") == "turn=2"
        assert agent.reset_session("sid_test_1") is True
        assert turn("清空后第一轮") == "turn=1"
    finally:
        agent.reset_session("sid_test_1")


def test_antigravity_step_updates_are_read() -> None:
    su_text = events.parse_stream_line(json.dumps({
        "event": "step_update",
        "step_update": {"step_type": "agent_response", "state": "ACTIVE", "text_delta": "正在修改炮台"},
    }))
    assert su_text == [{"kind": "message", "text": "正在修改炮台", "append": True}]
    su_tool = events.parse_stream_line(json.dumps({
        "event": "step_update",
        "step_update": {"step_type": "tool", "state": "DONE", "tool_name": "write_file", "duration_seconds": 1.2, "tool_info": {"name": "write_file", "parameters": {"Path": "/tmp/build.py"}}},
    }))
    assert su_tool and su_tool[0]["kind"] == "tool" and su_tool[0]["ok"] is True and "build.py" in su_tool[0]["text"]


def test_the_budget_is_the_agents_estimate_or_an_error(store: Store, tmp_path: Path) -> None:
    line = agent_model_jobs.budget_text({
        "category": "medium_prop", "categoryLabel": "中型道具", "platform": "pc", "maxTriangles": 8000, "lodLevels": [1.0, 0.5, 0.25, 0.1]})
    assert "8,000" in line

    _use_script(store, tmp_path, "Estimator", """\
        import json
        print(json.dumps({"maxTriangles": 19500, "category": "architecture", "lodLevels": [1.0, 0.5], "reason": "多炮台要塞"}))
        """)
    estimate = agent_model_jobs.estimate_modeling_budget(store, prompt="冰霜科幻要塞", platform="pc")
    assert (estimate["source"], estimate["maxTriangles"], estimate["category"]) == ("agent", 19500, "architecture")
    assert estimate["reason"] == "多炮台要塞"
    with pytest.raises(Problem):
        agent_model_jobs.estimate_modeling_budget(store, platform="pc")
    _use_script(store, tmp_path, "BrokenEstimator", "raise SystemExit(1)")
    with pytest.raises(Problem):
        agent_model_jobs.estimate_modeling_budget(store, prompt="冰霜科幻要塞", platform="pc")


def _pixels(data: bytes | Path) -> np.ndarray:
    with Image.open(io.BytesIO(data) if isinstance(data, bytes) else data) as picture:
        return np.asarray(picture.convert("RGB"))


def test_the_estimate_sees_the_model_it_is_about(store: Store, tmp_path: Path, monkeypatch) -> None:
    asked = []

    def ask(ctx, instruction, check, *, files):
        asked.append((instruction, {name: _pixels(data) for name, data in files.items()}))
        return SimpleNamespace(value=check({"maxTriangles": 1500, "category": "architecture", "lodLevels": [1.0]}))

    monkeypatch.setattr(agent_model_jobs.ai, "ask", ask)
    asset = store.import_bytes(sample_glb(), "model.glb")
    agent_model_jobs.estimate_modeling_budget(store, prompt="Tower", asset_id=asset["id"])
    instruction, files = asked[0]
    assert set(files) == {"model_front.png", "model_behind.png"} and "model_front.png and model_behind.png show it as it is now" in instruction
    assert all(len(np.unique(one.reshape(-1, 3), axis=0)) > 1 for one in files.values()), "not an empty picture"
    agent_model_jobs.estimate_modeling_budget(store, prompt="a tower")
    assert asked[1][1] == {} and ".png" not in asked[1][0]


@pytest.mark.parametrize("wrong", [{"category": "castle"}, {"maxTriangles": 20}, {"lodLevels": [1.0, "half"]}, {"lodLevels": []}])
def test_a_budget_that_cannot_be_used_goes_back_with_the_reason(store: Store, tmp_path: Path, wrong: dict) -> None:
    field, = wrong
    good = {"maxTriangles": 1500, "category": "architecture", "lodLevels": [1.0, 0.5]}
    _use_script(store, tmp_path, "Corrected", f"""\
        import json, sys
        good = {good!r}
        told = '"{field}" must be' in " ".join(sys.argv)
        print(json.dumps(good if told else {{**good, **{wrong!r}}}))
        """)
    estimate = agent_model_jobs.estimate_modeling_budget(store, prompt="a tower")
    assert {name: estimate[name] for name in good} == good
