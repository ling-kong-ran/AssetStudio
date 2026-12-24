"""A client the user connects over MCP reaches the workshops through their input boxes only (core_daemon/mcp_workflows.py).

The surface is decided by the MCP url: the app's own CLIs carry `run=app` and this process's key; everyone else,
including a url that only claims `run=app`, gets the `workflow` tool.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import urllib.parse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import mcp_workflows
from core_daemon.ai import programs
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.presets import library
from core_daemon.store import Problem, Store
from core_daemon.workflow import packs, registry

from other_programs import installed
from scripted_websites import websites  # noqa: F401  (fixture)

HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


def _rpc(client, url: str, headers: dict, body: dict) -> dict:
    resp = client.post(url, headers=headers, json=body)
    assert resp.status_code == 200, resp.text
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            return json.loads(line[6:])
    return resp.json()


def _session(client, url: str) -> dict:
    init = client.post(url, headers=HEADERS, json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "1"}}})
    assert init.status_code == 200, init.text
    sess = {**HEADERS, "Mcp-Session-Id": init.headers["mcp-session-id"]}
    client.post(url, headers=sess, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    return sess


def _tool_names(client, url: str) -> list[str]:
    sess = _session(client, url)
    return [t["name"] for t in _rpc(client, url, sess, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]


def test_only_the_key_the_app_hands_out_opens_the_internal_tools(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    app = create_app(store, "tok")
    app_url = programs.resolve_mcp_connection(store, 4178, scope="vfx")[0].replace("http://127.0.0.1:4178", "")
    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        assert _tool_names(client, "/mcp") == ["workflow"]
        # Claiming to be an app run, scoped or not, without the key changes nothing.
        assert _tool_names(client, "/mcp?run=app") == ["workflow"]
        assert _tool_names(client, "/mcp?run=app&runKey=guess&scope=vfx") == ["workflow"]
        assert sorted(_tool_names(client, app_url)) == ["assets", "studio_info", "vfx"]

        sess = _session(client, "/mcp?run=app")
        for name, args in (("vfx", {"action": "list_presets"}), ("model_3d", {"action": "task_get"})):
            out = _rpc(client, "/mcp?run=app", sess, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                                       "params": {"name": name, "arguments": args}})
            assert out["result"]["isError"] is True, out
        templates = _rpc(client, "/mcp", sess, {"jsonrpc": "2.0", "id": 4, "method": "resources/templates/list"})
        assert templates["result"]["resourceTemplates"] == []
        read = _rpc(client, "/mcp", sess, {"jsonrpc": "2.0", "id": 5, "method": "resources/read",
                                           "params": {"uri": "assetstudio://guide"}})
        assert "error" in read

        # The app's agents do not see the entry (no run starting runs).
        app_sess = _session(client, app_url)
        out = _rpc(client, app_url, app_sess, {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                                               "params": {"name": "workflow", "arguments": {"action": "list"}}})
        assert out["result"]["isError"] is True


ALL_READY = {name: {"ok": True, "detail": name} for name in
             ("agentCli", "modelWebsites", "dialogueModel", "imageChannel", "blender", "appWindow", "signedIn")}


class _Runtime:
    def __init__(self, folder: Path):
        self.folder = folder
        self.started: list[tuple[str, dict, str | None]] = []
        self.cancelled: list[str] = []
        self.details: dict[str, dict] = {}
        self.outputs: dict[str, dict] = {}

    def start(self, workflow, data, *, title=None):
        self.started.append((workflow, data, title))
        return {"run_id": f"{registry.get(workflow).domain}-{len(self.started)}"}

    def summary(self, run):
        return {"status": run["status"], "currentLabel": "check", "assetId": run.get("asset"), "error": None,
                "passed": None}

    def tree_dir(self, run_id):
        return self.folder / run_id

    def detail(self, run_id):
        return self.details[run_id]

    def node_outputs(self, run_id, nodes):
        return {n: self.outputs[n] for n in nodes if n in self.outputs}

    def cancel(self, run_id):
        self.cancelled.append(run_id)


class _Records:
    def __init__(self):
        self.rows: dict[str, dict] = {}
        self.pending: list[dict] = []
        self.feed: list[dict] = []

    def run(self, run_id):
        return self.rows.get(run_id)

    def runs(self, project=None, domain=None, limit=50):
        return [r for r in self.rows.values() if domain in (None, r["domain"])][:limit]

    def pending_interrupts(self, root):
        return self.pending

    def events(self, root, after=0, limit=500):
        return self.feed


class _Services:
    def __init__(self, store: Store, folder: Path):
        self.store, self.runtime, self.records = store, _Runtime(folder), _Records()


def _row(run_id: str, domain: str, status: str, created: float = 1.0, **extra) -> dict:
    return {"run_id": run_id, "root_run_id": run_id, "workflow_id": f"{domain}.standard", "domain": domain, "status": status, "title": run_id,
            "created_at": created, **extra}


@pytest.fixture
def entry(tmp_path: Path, monkeypatch):
    # The real definitions: other test modules replace or unregister them, and an imported module registers only once.
    from core_daemon.workflow.graphs import model_3d, vfx, website, workshops

    for definition in (model_3d.DEFINITION, website.DEFINITION, vfx.DEFINITION, *workshops.DEFINITIONS):
        registry.register(definition)
    store = Store(tmp_path / "data")
    svc = _Services(store, tmp_path / "runs")
    monkeypatch.setattr(mcp_workflows, "_services", lambda _store: svc)
    checks = {k: dict(v) for k, v in ALL_READY.items()}
    monkeypatch.setattr(mcp_workflows, "environment", lambda _store: checks)
    server = create_compact_mcp(store)

    def call(**args):
        res = asyncio.run(server.call_tool("workflow", args))
        blocks = res[0] if isinstance(res, tuple) else res
        return json.loads(blocks[0].text)

    return store, svc, checks, call


def _png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), "white").save(path)
    return path


def test_list_names_each_workshop_its_readiness_and_its_input_box(entry) -> None:
    _store, _svc, checks, call = entry
    checks["agentCli"] = {"ok": False, "detail": "No agent command line is installed."}
    checks["blender"] = {"ok": False, "detail": "Blender not found."}
    out = call(action="list")
    assert out["ok"], out
    assert out["data"]["environment"]["agentCli"]["ok"] is False
    rows = {row["workshop"]: row for row in out["data"]["workshops"]}
    assert set(rows) == {"model_3d", "vfx", "motion", "sfx", "ui", "scene"}
    assert [m["needs"] for m in rows["model_3d"]["missing"]] == ["agentCli", "blender"]
    # The effect designer runs on the agent command line or on a dialogue model: one of them is enough.
    assert rows["vfx"]["ready"] is True and rows["motion"]["ready"] is False
    assert "image" in rows["model_3d"]["accepts"] and "image" not in rows["vfx"]["accepts"]
    # Every workshop has its workflows: for something new, and for a change of what the request names.
    assert {key: [(f["id"], f["default"], f["takesTarget"]) for f in row["workflows"]] for key, row in rows.items()} == {
        "model_3d": [("model_3d.standard", True, False), ("model_3d.website", False, False), ("model_3d.edit", True, True)],
        "vfx": [("vfx.standard", True, False), ("vfx.edit", True, True)],
        "motion": [("motion.make", True, False), ("motion.edit", True, True)],
        "sfx": [("sfx.make", True, False), ("sfx.edit", True, True)],
        "ui": [("ui.make", True, False), ("ui.edit", True, True)],
        "scene": [("scene.make", True, False)]}
    assert set(rows["vfx"]["workflows"][0]["options"]) == {"engines"} and rows["motion"]["workflows"][0]["options"] == {}
    assert "asset id" in rows["sfx"]["accepts"]["target"] and "asset id" not in rows["ui"]["accepts"]["target"]
    assert "target" not in rows["scene"]["accepts"]
    # Paid workflows are not on sale: nothing of them is listed.
    assert not any("paid" in f for row in rows.values() for f in row["workflows"])


def test_the_workflow_for_websites_is_ready_only_when_an_agent_can_work_on_them(entry) -> None:
    _store, _svc, checks, call = entry
    checks["modelWebsites"] = {"ok": False, "detail": "The desktop app is not there."}
    flows = {f["id"]: f for f in call(action="list")["data"]["workshops"][0]["workflows"]}
    assert flows["model_3d.website"]["missing"] == [{"needs": "modelWebsites", "detail": "The desktop app is not there."}]
    assert flows["model_3d.website"]["ready"] is False and flows["model_3d.standard"]["ready"] is True


def test_a_workshop_that_is_not_ready_refuses_before_anything_starts(entry, tmp_path: Path) -> None:
    store, svc, checks, call = entry
    checks["agentCli"] = {"ok": False, "detail": "No agent command line is installed."}
    out = call(action="run", workshop="motion", prompt="走路", attachments=[str(_png(tmp_path / "a.png"))])
    assert not out["ok"] and out["error"]["code"] == "NOT_READY"
    assert "No agent command line" in out["error"]["message"]
    assert not svc.runtime.started
    assert not (store.exports / "agent_attachments").exists()  # nothing staged for a refused run


def test_run_hands_the_workflow_what_the_input_box_would(entry, tmp_path: Path) -> None:
    store, svc, _checks, call = entry
    svc.records.rows["vfx-1"] = _row("vfx-1", "vfx", "running")
    ref = _png(tmp_path / "ref.png")
    out = call(action="run", workshop="vfx", prompt="一团地面爆炸", attachments=[str(ref)])
    assert out["ok"], out
    assert out["data"]["runId"] == "vfx-1" and out["data"]["status"] == "running"
    workflow, data, title = svc.runtime.started[0]
    assert workflow == "vfx.standard" and out["data"]["workflow"] == "vfx.standard" and title == "一团地面爆炸"
    assert data["prompt"] == "一团地面爆炸"
    staged = Path(data["attachments"][0]["path"])
    assert staged.parent == (store.exports / "agent_attachments").resolve() and staged.read_bytes() == ref.read_bytes()
    assert set(data) == {"prompt", "attachments"}

    # The model workshop's picture slot and box options; nothing else gets through.
    svc.records.rows["model_3d-2"] = _row("model_3d-2", "model_3d", "queued")
    out = call(action="run", workshop="model_3d", image=str(ref), options={"engines": ["godot"], "platform": "mobile"})
    assert out["ok"], out
    _domain, data, title = svc.runtime.started[1]
    assert data["imageBase64"].startswith("data:image/png;base64,") and data["engines"] == ["godot"]
    assert data["prompt"] == "" and title is None


def test_a_model_website_is_ordered_by_naming_its_workflow_and_the_site(entry, tmp_path: Path, websites) -> None:  # noqa: F811
    store, svc, _checks, call = entry
    websites.online(store)
    svc.records.rows["model_3d-1"] = _row("model_3d-1", "model_3d", "queued")
    picture = tmp_path / "stool.png"
    Image.new("RGB", (256, 192), "white").save(picture)
    listed = {row["workshop"]: row for row in call(action="list")["data"]["workshops"]}["model_3d"]["workflows"][1]
    assert set(listed["options"]) == {"site"} and all(site in listed["options"]["site"] for site in ("tripo", "meshy"))
    order = {"action": "run", "workshop": "model_3d", "workflow": "model_3d.website", "prompt": "一张木凳"}
    assert call(**order, image=str(picture), options={"site": "meshy"})["ok"]
    workflow, data, _title = svc.runtime.started[0]
    assert workflow == "model_3d.website" and set(data) == {"prompt", "attachments", "imageBase64", "site"}
    # The workflow takes it as it comes, and keeps the picture as a file of its own.
    ready = registry.get("model_3d.website").prepare(store, data)
    assert ready["site"] == "meshy" and ready["prompt"] == "一张木凳" and Path(ready["referencePath"]).is_file()
    # Which site is never guessed, and one that is not known is refused with the ones that are.
    for options in ({}, {"site": "Tripo"}):
        svc.runtime.started.clear()
        assert call(**order, options=options)["ok"]
        with pytest.raises(Problem, match="tripo, meshy"):
            registry.get("model_3d.website").prepare(store, svc.runtime.started[0][1])
    assert "no option backend" in call(**order, options={"backend": "tripo"})["error"]["message"]


def test_a_workshop_offers_every_workflow_it_has_with_that_workflows_own_options(entry) -> None:
    _store, svc, _checks, call = entry
    second = dataclasses.replace(registry.get("vfx.standard"), id="vfx.second", label="Second", default=False,
                                 options={"frames": "How many."}, needs=())
    text = dataclasses.replace(second, id="motion.second", domain="motion")
    registry.register(second)
    registry.register(text)
    try:
        rows = {row["workshop"]: row for row in call(action="list")["data"]["workshops"]}
        assert [f["id"] for f in rows["vfx"]["workflows"]] == ["vfx.standard", "vfx.second", "vfx.edit"]
        svc.records.rows["vfx-1"] = _row("vfx-1", "vfx", "running")
        assert call(action="run", workshop="vfx", workflow="vfx.second", prompt="x", options={"frames": 8})["ok"]
        assert svc.runtime.started[0][0] == "vfx.second" and svc.runtime.started[0][1]["frames"] == 8
        refused = call(action="run", workshop="vfx", workflow="vfx.second", prompt="x", options={"engines": ["godot"]})
        assert "vfx.second has no option engines" in refused["error"]["message"]
        svc.records.rows["motion-2"] = _row("motion-2", "motion", "running")
        assert call(action="run", workshop="motion", workflow="motion.second", prompt="x")["ok"]
        svc.records.rows["motion-3"] = _row("motion-3", "motion", "running")
        assert call(action="run", workshop="motion", prompt="x")["ok"]
        assert [started[0] for started in svc.runtime.started[1:]] == ["motion.second", "motion.make"]
    finally:
        registry.unregister("vfx.second")
        registry.unregister("motion.second")


def test_a_paid_workflow_is_one_more_workflow_of_its_workshop(entry, monkeypatch) -> None:
    _store, svc, _checks, call = entry
    row = {"id": "workflow.glow", "domain": "vfx", "starts": "prompt", "steps": "vfx.standard", "version": 3, "name": "Glow",
           "description": "Glowing effects", "fits": "ok", "tier": "plan", "price": 0, "yourPrice": 0, "access": "granted", "state": "ready"}
    locked = {**row, "id": "workflow.smoke", "access": "plan", "state": "locked"}
    late = {**row, "id": "workflow.ice", "fits": "client_outdated"}
    byclick = {**row, "id": "workflow.click", "starts": "action"}
    monkeypatch.setattr(library, "listing", lambda family, refresh=False: {"presets": [row, locked, late, byclick], "skipped": 0})
    opened = []
    monkeypatch.setattr(packs, "definition", lambda workflow, *a, **k: opened.append(workflow) or dataclasses.replace(
        registry.find("vfx.standard"), id=workflow))
    listed = {r["workshop"]: r for r in call(action="list")["data"]["workshops"]}["vfx"]["workflows"]
    assert [(f["id"], f["ready"], [m["needs"] for m in f["missing"]]) for f in listed] == [
        ("vfx.standard", True, []), ("vfx.edit", True, []), ("workflow.glow", True, []), ("workflow.smoke", False, ["access"]), ("workflow.ice", False, ["update"])]
    assert listed[2]["paid"]["tier"] == "plan" and "engines" in listed[2]["options"]
    svc.records.rows["vfx-1"] = _row("vfx-1", "vfx", "running")
    assert call(action="run", workshop="vfx", workflow="workflow.glow", prompt="x")["ok"]
    assert svc.runtime.started[0][0] == "workflow.glow" and set(opened) == {"workflow.glow"}
    # It belongs to one workshop.
    assert "it has: model_3d.standard" in call(action="run", workshop="model_3d", workflow="workflow.glow", prompt="x")["error"]["message"]


@pytest.mark.parametrize("args, text", [
    ({"workshop": "vfx", "prompt": "x", "image": "a.png"}, "no image slot"),
    ({"workshop": "vfx", "prompt": "x", "options": {"cli": "codex"}}, "no option cli"),
    ({"workshop": "model_3d", "prompt": "x", "options": {"conceptPath": "/etc/passwd"}}, "no option conceptPath"),
    ({"workshop": "vfx", "prompt": "x", "workflow": "workflow.a"}, "it has: vfx.standard"),
    ({"workshop": "vfx", "prompt": "x", "workflow": "model_3d.standard"}, "it has: vfx.standard"),
    # Cleaning up a motion needs a motion to work on; it is not something the text box can start.
    ({"workshop": "motion", "prompt": "x", "workflow": "motion.standard"}, "it has: motion.make"),
    ({"workshop": "motion", "prompt": "x", "workflow": "motion.edit"}, "without a target; it has: motion.make"),
    ({"workshop": "motion", "prompt": "x", "workflow": "motion.make", "target": "m1"}, "with a target; it has: motion.edit"),
    ({"workshop": "scene", "prompt": "x", "target": "s1"}, "nothing that takes a target"),
])
def test_run_refuses_what_the_input_box_does_not_have(entry, args, text) -> None:
    _store, svc, _checks, call = entry
    out = call(action="run", **args)
    assert not out["ok"] and text in out["error"]["message"], out
    assert not svc.runtime.started


def test_effect_box_takes_pictures_and_videos_only(entry, tmp_path: Path) -> None:
    _store, svc, _checks, call = entry
    model = tmp_path / "ref.glb"
    model.write_bytes(b"glTF" + b"\x00" * 16)
    out = call(action="run", workshop="vfx", prompt="x", attachments=[str(model)])
    assert not out["ok"] and "image or video files only" in out["error"]["message"], out
    assert not svc.runtime.started


def test_a_target_is_changed_and_without_one_something_new_is_made(entry, tmp_path: Path) -> None:
    _store, svc, _checks, call = entry
    for number, domain in enumerate(("motion", "sfx", "ui", "scene"), 1):
        svc.records.rows[f"{domain}-{number}"] = _row(f"{domain}-{number}", domain, "running")
    clip = tmp_path / "walk.mp4"
    clip.write_bytes(b"\x00" * 16)
    out = call(action="run", workshop="motion", prompt="走路循环", attachments=[str(clip)])
    assert out["ok"] and out["data"]["runId"] == "motion-1" and out["data"]["status"] == "running", out
    assert call(action="run", workshop="sfx", prompt="更重一点", target="sfx_asset_7")["ok"]
    # A board has no asset id; the result of its run names the document and the board.
    assert call(action="run", workshop="ui", prompt="换配色", target="ui_1/ab_2")["ok"]
    assert call(action="run", workshop="scene", prompt="镜头拉远")["ok"]
    started = [(workflow, data.get("context")) for workflow, data, _title in svc.runtime.started]
    assert started == [("motion.make", None), ("sfx.edit", {"assetId": "sfx_asset_7"}),
                       ("ui.edit", {"projectId": "ui_1", "artboardId": "ab_2"}), ("scene.make", None)]
    assert svc.runtime.started[0][1]["attachments"][0]["kind"] == "video"


def test_a_finished_run_says_what_it_made_and_what_is_wrong_with_it(entry) -> None:
    _store, svc, _checks, call = entry
    svc.records.rows["ui-1"] = _row("ui-1", "ui", "completed", output={"digest": {
        "reply": "背包做好了", "resultId": "ui_1/ab_2", "reasons": ["标题超出画板"], "summary": "背包做好了"}})
    told = call(action="status", run_id="ui-1")["data"]
    assert (told["reply"], told["resultId"], told["reasons"]) == ("背包做好了", "ui_1/ab_2", ["标题超出画板"])


def test_runs_lists_parallel_runs_of_every_kind_newest_first(entry) -> None:
    _store, svc, _checks, call = entry
    svc.records.rows["model_3d-a"] = _row("model_3d-a", "model_3d", "running", created=1.0)
    svc.records.rows["model_3d-b"] = _row("model_3d-b", "model_3d", "waiting_human", created=2.0)
    svc.records.rows["motion-c"] = _row("motion-c", "motion", "completed", created=3.0, asset="m1")
    svc.records.rows["sfx-1"] = _row("sfx-1", "sfx", "running", created=4.0)
    listed = call(action="runs")["data"]["runs"]
    assert [r["runId"] for r in listed] == ["sfx-1", "motion-c", "model_3d-b", "model_3d-a"]
    assert {r["runId"]: r["status"] for r in listed}["model_3d-b"] == "waiting_for_person"
    only = call(action="runs", workshop="model_3d")["data"]["runs"]
    assert [r["runId"] for r in only] == ["model_3d-b", "model_3d-a"]


def test_status_detail_shows_steps_parts_reviews_and_intermediate_files(entry, tmp_path: Path) -> None:
    _store, svc, _checks, call = entry
    run_id = "model_3d-9"
    svc.records.rows[run_id] = _row(run_id, "model_3d", "waiting_human",
                                    input={"cli": "codex", "workflowPack": "workflow.toon", "prompt": "p"})
    folder = svc.runtime.tree_dir(run_id)
    _png(folder / "parts" / "arm.png")
    _png(folder / "review" / "front.png")
    _png(folder / "views" / "sheet.png")
    svc.records.pending = [{"payload": {"title": "四视图确认", "summary": "看一下手臂"}}]
    svc.records.feed = [
        {"kind": "node_start", "node_id": "views", "payload": {}, "ts": 1.0},
        {"kind": "log", "node_id": "views", "payload": {"text": "画好了 4 张视图"}, "ts": 2.0},
        {"kind": "node_error", "node_id": "build", "payload": {"message": "轮廓不符"}, "ts": 3.0},
        {"kind": "spend", "node_id": "build", "payload": {"tokens": 10}, "ts": 3.5},
    ]
    svc.runtime.details[run_id] = {
        "stages": [{"id": "draw", "label": "出图", "seconds": 12}, {"id": "build", "label": "建模", "seconds": None}],
        "nodes": [
            {"id": "views", "label": "四视图", "stage": "draw", "by": "ai", "status": "done", "seconds": 12, "times": 1,
             "progress": None},
            {"id": "build", "label": "建模", "stage": "build", "by": "ai", "status": "failed", "seconds": 3,
             "times": 2, "progress": {"done": 1, "total": 2}},
            {"id": "deliver", "label": "交付", "stage": "build", "by": "program", "status": "pending", "seconds": None,
             "times": 0, "progress": None},
        ],
        "children": [{"title": "手臂", "status": "failed", "currentLabel": "建模", "error": "轮廓不符",
                      "preview": "parts/arm.png"}],
        "interrupts": [{"title": "四视图确认", "summary": "看一下手臂",
                        "items": [{"label": "正面", "status": "warning", "imageUrl": "review/front.png"},
                                  {"label": "越界", "imageUrl": "../../../etc/passwd"}]}],
        "doubts": [{"componentId": "arm", "what": "手肘角度", "tried": 2, "tool": "x", "anchor": None}],
        "spent": {"tokens": 1200.0}, "digest": None, "lastSeq": 4, "inputPicture": None,
        "input": {"cli": "codex"}, "policy": {"mode": "auto"}, "history": [{"checkpointId": "c1"}],
    }
    svc.runtime.outputs["views"] = {"label": "四视图", "items": [
        {"title": run_id, "files": [{"src": "views/sheet.png", "name": "sheet.png", "kind": "image", "key": "sheet"},
                                    {"src": None, "name": "big.glb", "kind": "model", "key": "model"}],
         "values": {"views": 4}}]}

    out = call(action="status", run_id=run_id, detail=True)
    assert out["ok"], out
    d = out["data"]
    assert d["status"] == "waiting_for_person"
    assert [s["label"] for s in d["stages"]] == ["出图", "建模"]
    assert d["stages"][1]["steps"][0] == {"label": "建模", "status": "failed", "by": "ai", "seconds": 3, "times": 2,
                                          "parts": {"done": 1, "total": 2}}
    assert d["parts"][0]["picture"] == str((folder / "parts" / "arm.png").resolve())
    items = d["reviews"][0]["items"]
    assert items[0]["picture"] == str((folder / "review" / "front.png").resolve())
    assert items[1]["picture"] is None  # a path outside the run folder is never handed out
    assert d["outputs"] == [{"step": "四视图", "part": run_id, "values": {"views": 4}, "files": [
        {"name": "sheet.png", "kind": "image", "key": "sheet", "path": str((folder / "views" / "sheet.png").resolve())},
        {"name": "big.glb", "kind": "model", "key": "model", "path": None}]}]
    assert [line["text"] for line in d["feed"]] == ["started: 四视图", "画好了 4 张视图", "建模 failed: 轮廓不符"]
    assert d["feed"][2]["failed"] is True
    assert d["doubts"] == [{"what": "手肘角度", "tried": 2, "part": "arm"}]
    # The run's input (agent choice, workflow pack), policy and checkpoints are not part of what is shown.
    text = json.dumps(d, ensure_ascii=False)
    assert "codex" not in text and "workflow.toon" not in text and "checkpoint" not in text.lower()


def test_the_plain_status_of_a_failed_run_says_why_its_parts_failed(entry) -> None:
    _store, svc, _checks, call = entry
    svc.records.rows.update({
        "model_3d-7": _row("model_3d-7", "model_3d", "failed", output={"failedParts": ["arm", "leg"]}),
        "arm": _row("arm", "model_3d", "failed", error="轮廓不符"), "leg": _row("leg", "model_3d", "completed", error=None)})
    answer = call(action="status", run_id="model_3d-7")["data"]
    assert answer["failedParts"] == [{"title": "arm", "error": "轮廓不符"}]
    svc.records.rows["model_3d-7"]["status"] = "running"
    assert "failedParts" not in call(action="status", run_id="model_3d-7")["data"]


def test_status_finds_a_run_by_id_alone_and_cancel_stops_it(entry) -> None:
    _store, svc, _checks, call = entry
    svc.records.rows["vfx-9"] = _row("vfx-9", "vfx", "running")
    assert call(action="status", run_id="vfx-9")["data"]["workshop"] == "vfx"
    assert call(action="cancel", run_id="vfx-9")["ok"] and svc.runtime.cancelled == ["vfx-9"]
    missing = call(action="status", run_id="nope")
    assert not missing["ok"] and missing["error"]["code"] == "HTTP_404"


def test_environment_reads_the_apps_own_settings(tmp_path: Path, monkeypatch) -> None:
    from core_daemon import blender, vfx_model

    store = Store(tmp_path / "data")
    installed(monkeypatch)
    with pytest.raises(Problem) as nobody:
        programs.resolve_cli(store)
    no_program = {"ok": False, "detail": str(nobody.value)}
    monkeypatch.setattr(vfx_model, "active", lambda _store: {"model": "m-1"})
    monkeypatch.setattr(blender, "executable", lambda _store=None: tmp_path / "blender")
    checks = mcp_workflows.environment(store)
    assert checks["agentCli"] == no_program
    assert checks["dialogueModel"] == {"ok": True, "detail": "m-1"}
    assert checks["blender"]["ok"] is True and checks["appWindow"]["ok"] is False
    assert checks["modelWebsites"]["ok"] is False and "在线" in checks["modelWebsites"]["detail"]
    store.claim("window-1")  # the app window's command receiver polls
    assert mcp_workflows.environment(store)["appWindow"]["ok"] is True
    assert store.provider_worker()["online"] is False  # the window is not the desktop provider worker
    assert [m["needs"] for m in mcp_workflows.missing(registry.default("vfx", "prompt").needs, checks)] == []
    assert [m["needs"] for m in mcp_workflows.missing(registry.default("motion", "prompt").needs, checks)] == ["agentCli"]
    store.claim("desktop", consumer="provider")
    # The app is there now, a program that can work on a website is not.
    assert mcp_workflows.environment(store)["modelWebsites"] == no_program


def test_missing_attachment_is_reported(entry, tmp_path: Path) -> None:
    _store, _svc, _checks, call = entry
    out = call(action="run", workshop="vfx", prompt="x", attachments=[str(tmp_path / "nope.png")])
    assert not out["ok"] and "nope.png" in out["error"]["message"]


def test_stage_attachment_matches_the_upload_route(tmp_path: Path) -> None:
    from core_daemon.production import stage_attachment

    store = Store(tmp_path / "data")
    src = _png(tmp_path / "参考 图.png")
    app = create_app(store, "tok")
    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        uploaded = client.post("/production/agent-attachments?name=" + urllib.parse.quote(src.name),
                               content=src.read_bytes(), headers={"Authorization": "Bearer tok",
                                                                  "Content-Type": "image/png"}).json()["attachment"]
    staged = stage_attachment(store, src)
    for key in ("name", "size", "mime", "kind"):
        assert staged[key] == uploaded[key]
    assert Path(staged["path"]).name.split("_", 1)[1] == Path(uploaded["path"]).name.split("_", 1)[1]
    with pytest.raises(Problem):
        stage_attachment(store, tmp_path)


def test_the_remote_listener_serves_the_entry_even_with_the_app_key(tmp_path: Path) -> None:
    import httpx
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
    from mcp.server.transport_security import TransportSecuritySettings

    from core_daemon.remote_mcp import build_remote_mcp_app, update_remote_config

    store = Store(tmp_path / "data")
    token = update_remote_config(store, remote_enabled=True, lan_enabled=False)["remoteToken"]
    server = create_compact_mcp(store, streamable_http_path="/mcp")
    url = "/mcp?" + urllib.parse.urlencode(mcp_workflows.app_run_params())

    async def run() -> list[str]:
        mgr = StreamableHTTPSessionManager(app=server._mcp_server, security_settings=TransportSecuritySettings(
            enable_dns_rebinding_protection=False))
        remote = build_remote_mcp_app(mgr.handle_request, store, bind_kind="tailscale")
        async with mgr.run():
            transport = httpx.ASGITransport(app=remote, client=("100.100.1.2", 54321))
            async with httpx.AsyncClient(transport=transport, base_url="http://100.100.1.1:4322") as client:
                headers = {**HEADERS, "Authorization": f"Bearer {token}"}
                init = await client.post(url, headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
                headers["Mcp-Session-Id"] = init.headers["mcp-session-id"]
                await client.post(url, headers=headers, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
                resp = await client.post(url, headers=headers, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
                body = next(json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: "))
                return [t["name"] for t in body["result"]["tools"]]

    assert asyncio.run(run()) == ["workflow"]
