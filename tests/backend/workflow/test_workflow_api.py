from __future__ import annotations

import base64
import io
import json
import re
import sys
import threading
import time
import types
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import workflow_fixture as fx
from _workflow_model3d_helpers import answered
from glb_fixture import sample_glb, skinned_tube
from workflow_fixture import WebhookReceiver, wait_for
from core_daemon import ai
from core_daemon.ai import agent
from core_daemon.ai.work import Helper
from core_daemon.api import create_app
from core_daemon.store import Store
from core_daemon.workflow import api as workflow_api, gates, registry
from core_daemon.workflow.channels.webhook import sign

H = {"Authorization": "Bearer test-token"}
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _drawn():
    data = io.BytesIO()
    Image.new("RGB", (64, 48), (30, 140, 90)).save(data, "PNG")
    return data.getvalue()


SEEN = _drawn()  # what a person has in view, and how the page sends it
SHOWN = "data:image/png;base64," + base64.b64encode(SEEN).decode()


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name, value in (("WF_COUNTER", tmp_path / "c.log"), ("WF_PROVIDER", tmp_path / "p.log"),
                        ("WF_HOLD_DIR", tmp_path)):
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("WF_HOLD", raising=False)
    monkeypatch.delenv("WF_SLOW_PROC", raising=False)
    fx.hooks.clear()
    fx.register_demo()
    store = Store(tmp_path / "store")
    app = create_app(store, "test-token")
    yield types.SimpleNamespace(store=store, app=app, client=TestClient(app), svc=workflow_api.services(store))
    workflow_api.stop(store)
    registry.unregister(fx.WORKFLOW)


def start_run(env, **body):
    response = env.client.post("/workflow/runs", headers=H, json={"workflow": "demo.standard", "input": {}, **body})
    assert response.status_code == 200, response.text
    return response.json()["run"]


def run_to(env, run_id, status="completed"):
    return wait_for(lambda: env.client.get(f"/workflow/runs/{run_id}", headers=H).json()["run"]["status"] == status, 40)


def last_after_notice(env, run_id):
    """Sequence number of the finished run's last event: the notice in the app comes after the status."""
    return wait_for(lambda: [e["seq"] for e in env.svc.runtime.events(run_id) if e["payload"].get("level") == "notice"])[-1]


def pending(env, run_id):
    return env.client.get(f"/workflow/runs/{run_id}", headers=H).json()["run"]["interrupts"]


@pytest.fixture
def receiver():
    server = WebhookReceiver()
    yield server
    server.close()


# ------------------------------------------------------------------ auth

def test_every_route_but_the_callback_needs_the_token(env):
    routes = [r for top in env.app.routes for r in (top.original_router.routes if hasattr(top, "original_router")
                                                    else [top])]
    ours = {(method, r.path) for r in routes if hasattr(r, "methods")
            and (r.path.startswith("/workflow") or "/edits" in r.path) for method in r.methods if method != "HEAD"}
    callback = ("POST", "/workflow/webhooks/custom")
    assert callback in ours and len(ours) > 40
    for method, path in sorted(ours - {callback}):
        url = re.sub(r"\{[^}]+\}", "x", path)
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            assert env.client.request(method, url, json={}, headers=headers).status_code == 401, (method, path, headers)


# ------------------------------------------------------------- settings

def test_definitions_and_defaults(env):
    defs = env.client.get("/workflow/definitions", headers=H).json()["definitions"]
    demo = next(d for d in defs if d["domain"] == "demo")
    assert [n["id"] for n in demo["nodes"]] == ["plan", "assemble", "collect", "grind", "deliver", "draw", "check", "fin"]
    assert demo["keyStops"] == ["deliver"] and demo["everyStops"] == ["assemble", "deliver", "plan"]
    assert set(demo["nodes"][0]) == {"id", "label", "stage", "by", "saves", "redo", "canReview", "skills", "returnsTo", "nextNodes", "when", "hears", "exports"}
    assert {n["id"] for n in demo["nodes"] if n["canReview"]} == {"plan", "assemble", "deliver", "check"}
    assert env.client.get("/workflow/defaults", headers=H).json()["defaults"]["mode"] == "auto"
    saved = env.client.put("/workflow/defaults", headers=H, json={
        "mode": "key", "spendCap": {"tokens": 50}, "workflows": {"demo.standard": "every"}}).json()["defaults"]
    assert saved["mode"] == "key" and saved["workflows"] == {"demo.standard": "every"}
    assert env.client.get("/workflow/defaults", headers=H).json()["defaults"] == saved
    assert env.client.put("/workflow/defaults", headers=H, json={"mode": "custom"}).status_code == 422
    run = start_run(env)
    assert run["policy"]["mode"] == "every" and run["policy"]["spendCap"] == {"tokens": 50.0}
    assert {n["id"]: n["when"] for n in run["nodes"]} == {n["id"]: n["when"] for n in demo["nodes"]}


def test_channels_roundtrip_never_returns_the_secret_and_test_buttons(env, receiver):
    def put(**channels):
        return env.client.put("/workflow/channels", headers=H, json=channels)

    def press(channel):
        return env.client.post(f"/workflow/channels/{channel}/test", headers=H, json={})

    got = env.client.get("/workflow/channels", headers=H).json()["channels"]
    assert got["desktop"]["available"] is False and got["webhook"]["secretMasked"] is None
    hook = {"enabled": True, "url": receiver.url, "includePaths": False}
    saved = put(desktop={"enabled": True, "delaySeconds": 5}, webhook={**hook, "secret": "s3cret-value"}).json()["channels"]
    assert saved["desktop"]["delaySeconds"] == 5 and saved["webhook"]["secretMasked"]
    assert "s3cret-value" not in json.dumps(saved)
    assert put(webhook={"url": "ftp://x"}).status_code == 422
    assert put(webhook=hook).json()["channels"]["webhook"]["secretMasked"] == saved["webhook"]["secretMasked"]
    assert press("webhook").json() == {"ok": True}
    assert receiver.received[0]["headers"]["x-assetstudio-event"] == "test"
    assert press("desktop_os").json()["ok"] is False
    env.client.get("/workflow/desktop/pending", headers=H)
    assert press("desktop_os").json() == {"ok": True}
    assert press("in_app").status_code == 404
    receiver.answers = [(500, {})] * 3
    failed = press("webhook").json()
    assert failed["ok"] is False and failed["error"]


def test_presence_and_desktop_queue(env):
    assert env.client.post("/workflow/presence", headers=H, json={"focused": True}).json() == {"ok": True}
    assert env.svc.bus.is_focused()
    env.svc.desktop.send({"event": "test", "title": "hello"})
    messages = env.client.get("/workflow/desktop/pending?after=0", headers=H).json()["messages"]
    assert [m["title"] for m in messages] == ["hello"]
    again = env.client.get(f"/workflow/desktop/pending?after={messages[0]['id']}", headers=H).json()["messages"]
    assert again == []
    assert env.client.post(f"/workflow/desktop/{messages[0]['id']}/ack", headers=H, json={"clicked": True}
                           ).json() == {"ok": True}
    assert env.client.post(f"/workflow/desktop/{messages[0]['id']}/ack", headers=H, json={}).json() == {"ok": False}


# ----------------------------------------------------------------- runs

def test_local_list_has_the_rest_of_a_request_without_replacing_an_explicit_title(env):
    words = "依次试做" + "量" * 90 + "末尾"
    part = start_run(env, title=words[:27], input={"prompt": words})
    named = start_run(env, title="单独取名", input={"prompt": words})
    rows = {r["id"]: r for r in env.client.get("/workflow/runs", headers=H).json()["runs"]}
    assert rows[part["id"]]["title"] == words[:27]
    assert rows[part["id"]]["requestText"] == words
    assert "requestText" not in rows[named["id"]]
    assert rows[named["id"]]["title"] == "单独取名"


def test_run_lifecycle_over_http(env):
    run = start_run(env, title="my run", policy={"mode": "every"})
    run_id = run["id"]
    assert run["title"] == "my run" and run["policy"]["mode"] == "every"
    wait_for(lambda: pending(env, run_id))
    listed = env.client.get("/workflow/runs?domain=demo&limit=5", headers=H).json()["runs"]
    assert [r["id"] for r in listed] == [run_id] and listed[0]["pending"] == 1
    assert env.client.get("/workflow/runs?domain=vfx", headers=H).json()["runs"] == []
    assert env.client.get("/workflow/runs/nope", headers=H).status_code == 404
    assert env.client.delete(f"/workflow/runs/{run_id}", headers=H).status_code == 409
    env.client.put(f"/workflow/runs/{run_id}/policy", headers=H, json={
        "mode": "auto", "stops": {}, "maxRework": None, "spendCap": {}})
    run_to(env, run_id)
    outputs = env.client.get(f"/workflow/runs/{run_id}/outputs?nodes=plan,,nothing", headers=H).json()["outputs"]
    assert set(outputs) == {"plan", "nothing"} and outputs["nothing"]["items"] == []
    assert outputs["plan"]["items"][0]["runId"] == run_id
    assert env.client.delete(f"/workflow/runs/{run_id}", headers=H).json() == {"ok": True}
    assert env.client.get(f"/workflow/runs/{run_id}", headers=H).status_code == 404


def test_resume_stores_snips_as_png_and_conflicts_on_second_answer(env):
    run_id = start_run(env, policy={"mode": "every"})["id"]
    wait_for(lambda: pending(env, run_id))
    interrupt_id = pending(env, run_id)[0]["interruptId"]
    snip = "data:image/png;base64," + base64.b64encode(PNG).decode()

    def answer(snips):
        return env.client.post(f"/workflow/runs/{run_id}/resume", headers=H, json={
            "interruptId": interrupt_id, "action": "approve", "viewportSnips": snips}).status_code

    assert answer(["data:text/plain;base64,AA=="]) == 422
    assert answer([snip] * 9) == 200
    saved = env.svc.records.interrupt(interrupt_id)["decision"]["viewportSnips"]
    assert len(saved) == 9 and all(Path(p).read_bytes() == PNG for p in saved)
    assert answer([snip, snip]) == 409


def test_cancel_recover_rollback_over_http(env):
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    out = env.client.post(f"/workflow/runs/{run_id}/rollback", headers=H, json={"nodeId": "collect"})
    assert out.status_code == 200
    run_to(env, run_id)
    assert env.client.post(f"/workflow/runs/{run_id}/rollback", headers=H, json={"nodeId": "nope"}).status_code == 404
    # The state of a step is not the caller's to write, and words go only to a workflow that reads them.
    for refused in ({"values": {"job": "x"}}, {"said": {"text": "x"}}, {"said": {"note": "x", "items": [{"key": "a", "add": 1}]}}):
        assert env.client.post(f"/workflow/runs/{run_id}/rollback", headers=H, json={"nodeId": "collect", **refused}).status_code == 422
    out = env.client.post(f"/workflow/runs/{run_id}/rollback", headers=H, json={"nodeId": "collect", "said": {"note": "x"}})
    assert (out.status_code, out.json()["code"]) == (422, "WORKFLOW_SAID_UNREAD")
    assert env.svc.records.run(run_id)["status"] == "completed"
    entered, release = threading.Event(), threading.Event()
    fx.hooks["deliver"] = lambda r: (entered.set(), release.wait(20))
    env.client.post(f"/workflow/runs/{run_id}/rollback", headers=H, json={"nodeId": "deliver"})
    assert entered.wait(20)
    cancelled = env.client.post(f"/workflow/runs/{run_id}/cancel", headers=H, json={}).json()["run"]
    assert cancelled["status"] == "cancelled" and cancelled["recoverable"] is True
    release.set()
    fx.hooks.clear()
    wait_for(lambda: run_id not in env.svc.runtime._active)
    assert env.client.post(f"/workflow/runs/{run_id}/recover", headers=H, json={}).status_code == 200
    run_to(env, run_id)


# ---------------------------------------------------------------- files

def test_a_run_serves_its_own_files_and_its_recorded_inputs_only(env):
    root = Path(env.store.root)
    inputs = root / "workflow_inputs"
    inputs.mkdir(parents=True)
    concept, stranger = inputs / "concept.png", inputs / "other.png"
    for file in (concept, stranger):
        file.write_bytes(PNG)
    one, two = start_run(env, input={"concept": str(concept)})["id"], start_run(env)["id"]
    run_to(env, one)
    run_to(env, two)
    mine, other = env.svc.runtime.tree_dir(one), env.svc.runtime.tree_dir(two)
    (mine / "shots").mkdir(parents=True, exist_ok=True)
    (mine / "shots" / "a.png").write_bytes(PNG)
    secret, outside = other / "secret.txt", root / "outside.txt"
    secret.write_text("other run")
    outside.write_text("outside")

    def get(path):
        return env.client.get(f"/workflow/runs/{one}/files/{path}", headers=H)

    ok = get("shots/a.png")
    assert ok.status_code == 200 and ok.content == PNG and ok.headers["content-type"] == "image/png"
    assert get(quote(concept.as_posix(), safe="")).content == PNG
    for attempt in (
        "../outside.txt", "..%2F..%2Foutside.txt", "%2e%2e/%2e%2e/outside.txt", "shots/../../outside.txt",
        f"..%2F{other.name}%2Fsecret.txt", "%5C..%5Coutside.txt", "shots", "missing.png",
        secret.as_posix(), outside.as_posix(), "%2F" + secret.as_posix().lstrip("/").replace("/", "%2F"),
        quote(str(stranger), safe=""),
    ):
        response = get(attempt)
        assert response.status_code == 404, attempt
        assert b"outside" not in response.content and b"other run" not in response.content


# --------------------------------------------------------------- events

def test_long_poll_ends_only_on_an_event_the_caller_does_not_have(env, monkeypatch):
    runtime = env.svc.runtime
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    last = last_after_notice(env, run_id)
    assert env.client.get(f"/workflow/runs/{run_id}", headers=H).json()["run"]["lastSeq"] == last

    def poll(after, wait):
        started = time.monotonic()
        body = env.client.get(f"/workflow/runs/{run_id}/events?after={after}&wait={wait}",
                              headers={**H, "Accept": "application/json"}).json()
        return body, time.monotonic() - started

    threading.Timer(0.4, lambda: runtime._emit(run_id, "log", {"text": "hello"})).start()
    early, seconds = poll(last, 20)
    assert [e["payload"]["text"] for e in early["events"]] == ["hello"] and early["lastSeq"] == last + 1 and seconds < 8
    replay = env.client.get(f"/workflow/runs/{run_id}/events?after=0", headers=H).json()
    assert replay["events"][0]["kind"] == "run_status" and replay["lastSeq"] == last + 1
    assert set(replay["events"][0]) == {"seq", "runId", "rootRunId", "nodeId", "kind", "payload", "ts"}

    # The announcement of an event follows its record; a caller who read the record in between keeps waiting.
    announce = runtime._broadcast

    def late(stored):
        time.sleep(0.5)
        return announce(stored)

    monkeypatch.setattr(runtime, "_broadcast", late)
    threading.Thread(target=lambda: runtime._emit(run_id, "log", {"text": "known"})).start()
    known = wait_for(lambda: [e["seq"] for e in runtime.events(run_id, last + 1)])[0]
    quiet, seconds = poll(known, 1.5)
    assert quiet == {"events": [], "lastSeq": known} and 1.3 <= seconds < 6


def test_sse_replays_after_last_event_id_then_streams_live(env):
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    stored = env.client.get(f"/workflow/runs/{run_id}/events?after=0", headers=H).json()["events"]
    cut = stored[3]["seq"]
    seen: list[tuple[int, str]] = []
    headers = {**H, "Accept": "text/event-stream", "Last-Event-ID": str(cut)}
    with env.client.stream("GET", f"/workflow/runs/{run_id}/events", headers=headers) as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        ident = kind = None
        threading.Timer(0.5, lambda: env.svc.runtime._emit(run_id, "log", {"text": "live"})).start()
        for line in response.iter_lines():
            if line.startswith("id: "):
                ident = int(line[4:])
            elif line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                seen.append((ident, kind))
                if json.loads(line[6:])["payload"].get("text") == "live":
                    break
    # Everything the store holds after that id, in order and once. The runtime may add its own events after a run ended.
    stored = env.client.get(f"/workflow/runs/{run_id}/events?after={cut}", headers=H).json()["events"]
    assert seen == [(e["seq"], e["kind"]) for e in stored][:len(seen)] and stored[len(seen) - 1]["payload"].get("text") == "live"


# -------------------------------------------------------------- webhook

def test_webhook_callback_accepts_one_good_request_and_answers_every_failure_alike(env, receiver):
    secret = "callback-secret"
    env.client.put("/workflow/channels", headers=H, json={
        "webhook": {"enabled": True, "url": receiver.url, "secret": secret, "includePaths": False}})
    run_id = start_run(env, policy={"mode": "every"})["id"]
    wait_for(lambda: pending(env, run_id))
    sent = wait_for(lambda: [m for m in (json.loads(r["body"]) for r in receiver.received) if m.get("event") == "interrupt"], 20)
    message = sent[0]
    token, interrupt_id = message["actionToken"], message["interruptId"]
    assert interrupt_id == pending(env, run_id)[0]["interruptId"]

    def call(body: dict, *, secret_used: str = secret, ts: float | None = None):
        raw = json.dumps(body).encode()
        stamp = str(int(ts if ts is not None else time.time()))
        headers = {"X-AssetStudio-Timestamp": stamp, "Content-Type": "application/json",
                   "X-AssetStudio-Signature": sign(secret_used, stamp, raw)}
        return env.client.post("/workflow/webhooks/custom", content=raw, headers=headers)

    good = {"interruptId": interrupt_id, "actionToken": token, "action": "approve", "note": "from phone"}
    failures = [
        call(good, secret_used="wrong"),
        call(good, ts=time.time() - 3600),
        call({**good, "actionToken": "not-the-token"}),
        call({**good, "interruptId": "unknown"}),
        env.client.post("/workflow/webhooks/custom", content=b"{}"),
    ]
    env.client.put("/workflow/channels", headers=H, json={"webhook": {"secret": ""}})
    failures += [call(good), call(good, secret_used="")]
    env.client.put("/workflow/channels", headers=H, json={"webhook": {"secret": secret}})
    assert {r.status_code for r in failures} == {401}
    assert len({r.text for r in failures}) == 1
    assert env.svc.records.interrupt(interrupt_id)["status"] == "pending"
    sent_at = time.time()
    accepted = call(good, ts=sent_at)
    assert accepted.status_code == 200
    record = env.svc.records.interrupt(interrupt_id)
    assert record["status"] == "resolved" and record["resolved_channel"] == "webhook"
    assert record["decision"]["note"] == "from phone"
    assert call(good, ts=sent_at).status_code == 409
    wait_for(lambda: [r for r in pending(env, run_id) if r["nodeId"] == "assemble"])


# ---------------------------------------------------------------- edits

@pytest.fixture
def fake_edits(monkeypatch):
    module = types.ModuleType("core_daemon.workflow.edits")
    module.calls = []

    def clean_ops(raw, *, node_names, materials):
        module.calls.append(("clean", sorted(node_names), sorted(materials)))
        return [{**op, "status": "ok"} for op in raw]

    module.clean_ops = clean_ops
    module.rerun_from = lambda ops: "collect" if any(op.get("enabled", True) for op in ops) else None
    module.save_layer = lambda store, owner, data_url: str(Path(store.root) / "workflow_edits" / f"{owner}.png")
    import core_daemon.workflow as package

    monkeypatch.setitem(sys.modules, "core_daemon.workflow.edits", module)
    monkeypatch.setattr(package, "edits", module, raising=False)
    return module


def test_run_edit_routes_store_apply_by_rollback_and_propose(env, fake_edits, monkeypatch):
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    op = {"id": "e1", "tool": "part", "by": "user", "enabled": True, "label": "move", "target": {"part": "x"}}
    assert env.client.get(f"/workflow/runs/{run_id}/edits", headers=H).json() == {"edits": [], "rerunFrom": None}
    saved = env.client.put(f"/workflow/runs/{run_id}/edits", headers=H, json={"edits": [op]}).json()
    assert saved["rerunFrom"] == "collect" and saved["edits"][0]["status"] == "ok"
    assert env.client.get(f"/workflow/runs/{run_id}/edits", headers=H).json() == saved
    before = fx.node_counts(Path(env.store.root).parent / "c.log")
    applied = env.client.post(f"/workflow/runs/{run_id}/edits/apply", headers=H, json={})
    assert applied.status_code == 200 and applied.json()["rerunFrom"] == "collect"
    run_to(env, run_id)
    assert fx.node_counts(Path(env.store.root).parent / "c.log")["collect"] == before["collect"] + 1
    env.client.put(f"/workflow/runs/{run_id}/edits", headers=H, json={"edits": [{**op, "enabled": False}]})
    assert env.client.post(f"/workflow/runs/{run_id}/edits/apply", headers=H, json={}).status_code == 422
    layer = env.client.post("/workflow/edits/layer", headers=H, json={"dataUrl": "data:image/png;base64,AA==",
                                                                       "runId": run_id}).json()
    assert layer["layerPath"].endswith(f"{run_id}.png")

    def ask(ctx, instruction, check, *, files, agent):
        assert files == {"view.png": SEEN} and "view.png is the model as the person has it in view" in instruction
        assert agent and "make it taller" in instruction and ctx.run_id == run_id
        folder = ctx.new_dir()
        assert Path(env.svc.runtime.tree_dir(run_id)) in folder.parents
        ctx.spend("tokens", 7)
        return answered(check({"ops": [{"id": "a1", "tool": "part", "by": "user", "enabled": True, "label": "taller",
                                        "target": {"part": "x"}}]}))

    monkeypatch.setattr(ai, "ask", ask)
    proposal = env.client.post(f"/workflow/runs/{run_id}/edits/agent", headers=H,
                               json={"text": "make it taller", "selection": {"part": "x"}, "picture": SHOWN}).json()
    assert [(o["id"], o["by"]) for o in proposal["ops"]] == [("a1", "agent")]
    assert env.client.get(f"/workflow/runs/{run_id}/edits", headers=H).json()["edits"][0]["id"] == "e1"
    assert env.client.get(f"/workflow/runs/{run_id}", headers=H).json()["run"]["spent"]["tokens"] == 17.0


def test_library_agent_proposes_without_changing_the_asset_or_saved_edits(env, monkeypatch):
    asset_id = env.store.import_bytes(sample_glb(), "model.glb")["id"]
    url = f"/assets/{asset_id}/edits"
    folders = []

    def reply(ctx, instruction, work_dir, **kwargs):
        assert "Signal" in instruction and "Jade" in instruction and "move up" in instruction
        assert ctx.store is env.store and (work_dir / "view.png").read_bytes() == SEEN
        folders.append(work_dir)
        return agent.Said(json.dumps({"ops": [{"tool": "part", "label": "move up", "target": {"part": "Signal"},
                                               "params": {"translate": [0, 0.2, 0]}}]}), Helper("program", "claude", "Claude Code"))

    monkeypatch.setattr(agent, "run_session", reply)
    assert env.client.post(url + "/agent", headers=H, json={"text": " "}).status_code == 422
    blind = env.client.post(url + "/agent", headers=H, json={"text": "move up", "selection": ["Signal"]})
    assert blind.status_code == 422 and not folders, "nobody is asked about a model they cannot see"
    response = env.client.post(url + "/agent", headers=H, json={"text": "move up", "selection": ["Signal"], "picture": SHOWN})
    assert response.status_code == 200, response.text
    op, = response.json()["ops"]
    assert op["by"] == "agent" and op["status"] == "ok" and op["params"]["translate"] == [0, .2, 0]
    assert env.client.get(url, headers=H).json()["edits"] == []
    assert len(folders) == 1 and not folders[0].exists()

    saved, = env.client.put(url, headers=H, json={"edits": [op]}).json()["edits"]
    assert saved["id"] == op["id"] and env.client.get(url, headers=H).json()["edits"] == [saved]
    done = env.client.post(url + "/apply", headers=H, json={}).json()
    assert done["applied"] == [op["id"]] and done["assetId"] != asset_id
    assert env.client.get("/assets/missing/edits", headers=H).status_code == 404


def test_lifespan_starts_the_runtime_and_recovers_interrupted_runs(env):
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    entered, release = threading.Event(), threading.Event()
    fx.hooks["collect"] = lambda r: (entered.set(), release.wait(20))
    env.svc.runtime.rollback(run_id, node_id="collect")
    assert entered.wait(20)
    env.svc.runtime.cancel(run_id)
    release.set()
    fx.hooks.clear()
    wait_for(lambda: run_id not in env.svc.runtime._active)
    env.svc.records.set_status(run_id, "interrupted", expect=["cancelled"])
    with TestClient(env.app):
        wait_for(lambda: env.svc.records.run(run_id)["status"] == "completed", 40)


def test_a_saved_layer_is_served_and_nothing_else_is(env):
    folder = Path(env.store.root) / "workflow_edits" / "run1"
    folder.mkdir(parents=True)
    (folder / "layer_0123456789abcdef.png").write_bytes(PNG)
    (folder / "notes.png").write_bytes(PNG)
    ok = env.client.get("/workflow/edits/layers/run1/layer_0123456789abcdef.png", headers=H)
    assert ok.status_code == 200 and ok.content == PNG
    assert env.client.get("/workflow/edits/layers/run1/notes.png", headers=H).status_code == 404
    assert env.client.get("/workflow/edits/layers/..%2F..%2Fx/layer_0123456789abcdef.png", headers=H).status_code == 404


def test_the_bend_and_shape_tools_can_inspect_a_library_model(env):
    asset_id = env.store.import_bytes(skinned_tube(), "arm.glb")["id"]
    joints = env.client.get(f"/assets/{asset_id}/edits/inspect/bend", headers=H).json()["joints"]
    assert any(row["joint"] == "mid" and row["flagged"] for row in joints)
    fixes = env.client.post(f"/assets/{asset_id}/edits/inspect/bend/fixes", headers=H, json={"joint": "mid"}).json()
    assert fixes["fixes"] and all(f["previewDataUrl"].startswith("data:image/png;base64,") for f in fixes["fixes"])
    assert sum(f["recommended"] for f in fixes["fixes"]) == 1
    assert env.client.post(f"/assets/{asset_id}/edits/inspect/bend/fixes", headers=H, json={}).status_code == 422
    edges = env.client.get(f"/assets/{asset_id}/edits/inspect/edges", headers=H, params={"part": "nope"})
    assert edges.status_code == 200 and edges.json() == {"edges": []}
    assert env.client.get("/assets/missing/edits/inspect/bend", headers=H).status_code == 404


def test_the_model_websites_are_listed_with_what_is_known(env):
    sites = env.client.get("/workflow/providers", headers=H).json()["providers"]
    assert [(s["id"], s["loggedIn"], s["resting"]) for s in sites] == [("tripo", None, False), ("meshy", None, False)]
    assert env.client.post("/workflow/providers/meshy/check", headers=H).json()["providers"][1]["loggedIn"] is None
    assert env.client.post("/workflow/providers/zbrush/check", headers=H).status_code == 404
