"""A client the user connects over MCP reaches the workshops through their input boxes only (core_daemon/mcp_workflows.py).

The surface is decided by the MCP url: the app's own CLIs carry `run=app` and this process's key; everyone else,
including a url that only claims `run=app`, gets the `workflow` tool.
"""

from __future__ import annotations

import asyncio
import json
import urllib.parse
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import mcp_workflows
from core_daemon.ai import programs
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from core_daemon.workflow import registry

from other_programs import installed
from places import TESTS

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
    app_url = programs.resolve_mcp_connection(store, scope="vfx")[0].replace("http://127.0.0.1:4178", "")
    with TestClient(app, base_url="http://127.0.0.1:4178") as client:
        assert _tool_names(client, "/mcp") == ["workflow"]
        # Claiming to be an app run, scoped or not, without the key changes nothing.
        assert _tool_names(client, "/mcp?run=app") == ["workflow"]
        assert _tool_names(client, "/mcp?run=app&runKey=guess&scope=vfx") == ["workflow"]
        assert sorted(_tool_names(client, app_url)) == ["assets", "model_3d", "studio_info", "vfx"]
        scoped = _session(client, app_url)
        surface = _rpc(client, app_url, scoped, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
        model = next(t for t in surface if t["name"] == "model_3d")
        assert model["inputSchema"]["properties"]["action"]["enum"] == ["blender_build"]
        denied = _rpc(client, app_url, scoped, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                                "params": {"name": "model_3d", "arguments": {"action": "asset_status"}}})
        assert "TOOL_OUT_OF_SCOPE" in json.dumps(denied)

        sess = _session(client, "/mcp?run=app")
        for name, args in (("vfx", {"action": "list_presets"}), ("model_3d", {"action": "asset_status"})):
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
            "created_at": created, "package": None, **extra}


@pytest.fixture
def entry(tmp_path: Path, monkeypatch):
    registry.load_builtin()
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


def _png(path: Path, shade: int = 255) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (shade, shade, shade)).save(path)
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
    # Effects, motions, sounds and screens are designed on the agent command line or on a dialogue model: one of them is enough.
    assert {key for key, row in rows.items() if row["ready"]} == {"vfx", "motion", "sfx", "ui"}
    assert "image" in rows["model_3d"]["accepts"] and "image" not in rows["vfx"]["accepts"]
    assert "masterOnly" in rows["model_3d"]["workflows"][0]["options"]
    # Every workshop has one workflow: it makes something new, and changes what the request names. A scene run works on the open scene.
    assert {key: [(f["id"], f["takesTarget"]) for f in row["workflows"]] for key, row in rows.items()} == {
        key: [(f"{key}.standard", key != "scene")] for key in rows}
    assert set(rows["vfx"]["workflows"][0]["options"]) == {"engines", "referenceChecks", "assembly", "profile", "modelIds"}
    assert set(rows["motion"]["workflows"][0]["options"]) == {"context"}
    assert "asset id" in rows["sfx"]["accepts"]["target"] and "asset id" not in rows["ui"]["accepts"]["target"]
    assert "target" not in rows["scene"]["accepts"] and not any("workflow" in row["accepts"] for row in rows.values())
    # Paid workflows are not on sale: nothing of them is listed.
    assert not any("paid" in f for row in rows.values() for f in row["workflows"])


def test_paid_workflows_that_cannot_be_read_are_counted_and_said(entry, monkeypatch) -> None:
    from core_daemon.presets import library

    call = entry[3]
    assert "paidWorkflowsError" not in call(action="list")["data"]
    monkeypatch.setattr(library, "listing", lambda family, **_: {"presets": [], "skipped": 2})
    assert "2 paid workflows" in call(action="list")["data"]["paidWorkflowsError"]


def test_a_change_that_needs_more_says_so_and_something_new_does_not_wait_for_it(entry) -> None:
    _store, svc, checks, call = entry
    checks["appWindow"] = {"ok": False, "detail": "No AssetStudio window is open."}
    svc.records.rows["vfx-1"] = _row("vfx-1", "vfx", "running")
    listed = {row["workshop"]: row for row in call(action="list")["data"]["workshops"]}["vfx"]["workflows"][0]
    assert listed["ready"] and [m["needs"] for m in listed["missingForTarget"]] == ["appWindow"]
    refused = call(action="run", workshop="vfx", prompt="蓝一点", target="item_3")
    assert refused["error"]["code"] == "NOT_READY" and not svc.runtime.started
    assert call(action="run", workshop="vfx", prompt="蓝一点")["ok"]


def test_a_workshop_that_is_not_ready_refuses_before_anything_starts(entry, tmp_path: Path) -> None:
    store, svc, checks, call = entry
    checks["agentCli"] = {"ok": False, "detail": "No agent command line is installed."}
    out = call(action="run", workshop="scene", prompt="广场", attachments=[str(_png(tmp_path / "a.png"))])
    assert not out["ok"] and out["error"]["code"] == "NOT_READY"
    assert "No agent command line" in out["error"]["message"]
    assert not svc.runtime.started
    assert not (store.exports / "agent_attachments").exists()  # nothing staged for a refused run


def test_vfx_workshop_passes_explicit_checks_and_component_request(entry, tmp_path: Path):
    store, svc, _checks, call = entry
    svc.records.rows["vfx-1"] = _row("vfx-1", "vfx", "running")
    ref = _png(tmp_path / "ref.png")
    options = {"referenceChecks": [{"type": "style", "picture": 1}],
               "profile": {"counts": [{"instances": 3}]}}
    assert call(action="run", workshop="vfx", prompt="Layers", options=options, attachments=[str(ref)])["ok"]
    workflow, data, _ = svc.runtime.started[0]
    assert workflow == "vfx.standard" and {k: data[k] for k in options} == options
    assert "assembly" not in data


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
    out = call(action="run", workshop="model_3d", image=str(ref),
               options={"engines": ["godot"], "platform": "mobile"})
    assert out["ok"], out
    _domain, data, title = svc.runtime.started[1]
    assert data["imageBase64"].startswith("data:image/png;base64,") and data["engines"] == ["godot"]
    assert "forceFourViews" not in data
    assert not call(action="run", workshop="model_3d", image=str(ref), options={"forceFourViews": False})["ok"]
    assert data["prompt"] == "" and title is None

    # Pictures and videos beside the slot arrive as files; what becomes of them is up to the workflow, as in the app.
    second = _png(tmp_path / "second.png", 90)
    svc.records.rows["model_3d-3"] = _row("model_3d-3", "model_3d", "queued")
    assert call(action="run", workshop="model_3d", prompt="a gate", attachments=[str(ref), str(second)],
                options={"masterOnly": True})["ok"]
    prepared = registry.get("model_3d.standard").prepare(store, svc.runtime.started[2][1])
    assert prepared["masterOnly"] is True
    assert prepared["inputKind"] == "concept" and len(prepared["pictures"]) == 1
    for path, given in ((prepared["conceptPath"], ref), (prepared["pictures"][0]["path"], second)):
        with Image.open(path) as taken, Image.open(given) as wanted:
            assert taken.convert("RGB").tobytes() == wanted.convert("RGB").tobytes()


@pytest.mark.parametrize("args, text", [
    ({"workshop": "vfx", "prompt": "x", "image": "a.png"}, "no image slot"),
    ({"workshop": "vfx", "prompt": "x", "options": {"cli": "codex"}}, "no option cli"),
    ({"workshop": "model_3d", "prompt": "x", "options": {"conceptPath": "/etc/passwd"}}, "no option conceptPath"),
    # Without our public key in the app no paid workflow is offered, and naming one says so.
    ({"workshop": "vfx", "prompt": "x", "workflow": "workflow.a"}, "公钥"),
    ({"workshop": "vfx", "prompt": "x", "workflow": "vfx.a"}, "it has: vfx.standard"),
    ({"workshop": "vfx", "prompt": "x", "expected_credits": 40}, "costs no credits"),
    ({"workshop": "vfx", "prompt": "x", "workflow": "model_3d.standard"}, "it has: vfx.standard"),
    ({"workshop": "scene", "prompt": "x", "target": "s1"}, "takes no target"),
    ({"workshop": "ui", "prompt": "x", "target": "ui_1/ab_2", "options": {"context": {"projectId": "ui_9"}}}, "cannot be given with a target"),
    ({"workshop": "vfx", "prompt": "x", "attachments": [__file__]}, "image or video files only"),
    ({"workshop": "vfx", "prompt": "x", "attachments": ["nope.png"]}, "nope.png"),
])
def test_run_refuses_what_the_input_box_does_not_have(entry, args, text) -> None:
    _store, svc, _checks, call = entry
    out = call(action="run", **args)
    assert not out["ok"] and text in out["error"]["message"], out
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
    # A board has no asset id; the result of its run names the document and the board. Without the board nothing is changed or made.
    assert call(action="run", workshop="ui", prompt="换配色", target="ui_1/ab_2")["ok"]
    assert call(action="run", workshop="scene", prompt="镜头拉远")["ok"]
    started = [(workflow, data.get("context")) for workflow, data, _title in svc.runtime.started]
    assert started == [("motion.standard", None), ("sfx.standard", {"assetId": "sfx_asset_7"}),
                       ("ui.standard", {"projectId": "ui_1", "artboardId": "ab_2"}), ("scene.standard", None)]
    assert svc.runtime.started[0][1]["attachments"][0]["kind"] == "video"


@pytest.mark.parametrize("workshop, target, missing", [
    ("ui", "ui_1", "artboardId"), ("ui", "/ab_2", "projectId"), ("ui", "", "projectId"), ("sfx", " ", "assetId"), ("vfx", "", "itemId")])
def test_a_target_that_names_nothing_is_refused_and_not_taken_for_something_new(entry, workshop, target, missing) -> None:
    _store, svc, _checks, call = entry
    out = call(action="run", workshop=workshop, prompt="换配色", target=target)
    assert not out["ok"] and missing in out["error"]["message"] and not svc.runtime.started, out


@pytest.mark.parametrize("workshop", ["vfx", "motion", "sfx", "ui", "scene"])
def test_the_files_that_an_input_box_says_it_takes_are_taken_by_its_workflow(entry, tmp_path: Path, workshop) -> None:
    store, svc, _checks, call = entry
    svc.runtime.start = lambda workflow, data, *, title=None: svc.runtime.started.append(registry.get(workflow).prepare(store, data)) or {"run_id": "r"}
    svc.records.rows["r"] = _row("r", workshop, "running")
    note = tmp_path / "brief.txt"
    note.write_text("a wooden gate", encoding="utf-8")
    files = {"image": _png(tmp_path / "ref.png"), "video": TESTS / "fixtures" / "clip.webm", "audio": tmp_path / "knock.wav", "document": note}
    with wave.open(str(tmp_path / "knock.wav"), "wb") as sound:
        sound.setparams((1, 2, 48000, 0, "NONE", ""))
        sound.writeframes(b"\x00\x10\x00\xf0" * 6000)
    said = mcp_workflows.WORKSHOPS[workshop]["attachments"]
    for kind, file in files.items():
        out = call(action="run", workshop=workshop, prompt="like this", attachments=[str(file)])
        assert out["ok"] == (said == "any" or kind in said), (kind, out)


def test_a_finished_run_says_what_it_made_and_what_is_wrong_with_it(entry) -> None:
    _store, svc, _checks, call = entry
    svc.records.rows["ui-1"] = _row("ui-1", "ui", "completed", output={"digest": {
        "reply": "背包做好了", "resultId": "ui_1/ab_2", "reasons": ["标题超出画板"], "notices": ["字体换过"],
        "summary": "背包做好了"}})
    told = call(action="status", run_id="ui-1")["data"]
    assert (told["reply"], told["resultId"], told["reasons"]) == ("背包做好了", "ui_1/ab_2", ["标题超出画板"])
    assert told["notices"] == ["字体换过"] and "results" not in told
    made = [{"id": "s1", "name": "Bell 1"}, {"id": "s2", "name": "Bell 2"}]
    svc.records.rows["sfx-1"] = _row("sfx-1", "sfx", "completed", output={"digest": {"resultId": "s1", "results": made, "summary": ""}})
    assert call(action="status", run_id="sfx-1")["data"]["results"] == made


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


def test_model_status_names_the_verified_master_without_exporting_local_paths(entry):
    _store, svc, _checks, call = entry
    review = {"passed": True, "modelSha256": "a" * 64, "parts": [{"id": "panel", "passed": True}]}
    svc.records.rows["model_3d-1"] = _row("model_3d-1", "model_3d", "completed", asset="model",
                                         output={"digest": {"masterReview": review, "master": {"path": "not public"}}})
    result = call(action="status", run_id="model_3d-1")["data"]
    assert result["assetId"] == "model" and result["masterReview"] == review and "master" not in result


def test_status_detail_shows_steps_parts_reviews_and_intermediate_files(entry, tmp_path: Path) -> None:
    _store, svc, _checks, call = entry
    run_id = "model_3d-9"
    svc.records.rows[run_id] = _row(run_id, "model_3d", "waiting_human",
                                    input={"cli": "codex", "prompt": "p"})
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
        {"kind": "doubt", "node_id": "build", "payload": {"what": "手肘角度", "nodeId": "build"}, "ts": 4.0},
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
        {"title": run_id, "files": [{"src": "views/sheet.png", "name": "sheet.png", "kind": "picture", "key": "sheet"},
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
        {"name": "sheet.png", "kind": "picture", "key": "sheet", "path": str((folder / "views" / "sheet.png").resolve())},
        {"name": "big.glb", "kind": "model", "key": "model", "path": None}]}]
    assert [line["text"] for line in d["feed"]] == ["started: 四视图", "画好了 4 张视图", "建模 failed: 轮廓不符", "手肘角度"]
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
    from core_daemon import blender
    from core_daemon.ai import channels

    store = Store(tmp_path / "data")
    installed(monkeypatch)
    with pytest.raises(Problem) as nobody:
        programs.resolve_cli(store)
    no_program = {"ok": False, "detail": str(nobody.value)}
    assert mcp_workflows.environment(store)["dialogueModel"] == {"ok": False, "detail": "No dialogue model is set up in AssetStudio's AI settings."}
    channels.configure_ai_provider(store, "own", capability="dialogue", protocol="openai", base_url="https://own.example.invalid/v1", model="m-1",
                                   api_key="sk-local-channel-test", enabled=True, set_active=True)
    monkeypatch.setattr(blender, "executable", lambda _store=None: tmp_path / "blender")
    checks = mcp_workflows.environment(store)
    assert checks["agentCli"] == no_program
    assert checks["dialogueModel"] == {"ok": True, "detail": "m-1"}
    assert checks["blender"]["ok"] is True and checks["appWindow"]["ok"] is False
    assert checks["modelWebsites"]["ok"] is False and "在线" in checks["modelWebsites"]["detail"]
    store.claim("window-1")  # the app window's command receiver polls
    assert mcp_workflows.environment(store)["appWindow"]["ok"] is True
    assert store.provider_worker()["online"] is False  # the window is not the desktop provider worker
    store.claim("desktop", consumer="provider")
    # The app is there now, a program that can work on a website is not.
    assert mcp_workflows.environment(store)["modelWebsites"] == no_program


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
