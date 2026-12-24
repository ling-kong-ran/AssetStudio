from __future__ import annotations

import base64
import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import workflow_fixture as fx
from glb_fixture import sample_glb
from workflow_fixture import wait_for
from core_daemon.api import create_app
from core_daemon.store import Store
from core_daemon.workflow import api as workflow_api, gates, registry
from core_daemon.workflow.channels.webhook import sign

H = {"Authorization": "Bearer test-token"}
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


class Receiver:
    """A tiny HTTP server standing in for the user's webhook endpoint."""

    def __init__(self, status: int = 200) -> None:
        self.requests: list[tuple[dict, bytes]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                # HTTP header names are case-insensitive, including over a local proxy.
                outer.requests.append(({k.lower(): v for k, v in self.headers.items()}, body))
                self.send_response(status)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/hook"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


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


# ------------------------------------------------------------------ auth

ROUTES = [
    ("GET", "/workflow/media/google-flow"), ("PUT", "/workflow/media/google-flow"),
    ("POST", "/workflow/media/google-flow/login"), ("POST", "/workflow/media/google-flow/check"),
    ("GET", "/workflow/vfx/finished"),
    ("GET", "/workflow/providers"), ("POST", "/workflow/providers/tripo/check"),
    ("GET", "/workflow/definitions"), ("GET", "/workflow/defaults"), ("PUT", "/workflow/defaults"),
    ("GET", "/workflow/channels"), ("PUT", "/workflow/channels"), ("POST", "/workflow/channels/webhook/test"),
    ("POST", "/workflow/presence"), ("GET", "/workflow/desktop/pending"), ("POST", "/workflow/desktop/1/ack"),
    ("GET", "/workflow/definitions/demo.standard"),
    ("GET", "/workflow/runs"), ("POST", "/workflow/runs"), ("GET", "/workflow/runs/x"), ("DELETE", "/workflow/runs/x"),
    ("POST", "/workflow/runs/x/resume"), ("PUT", "/workflow/runs/x/policy"), ("POST", "/workflow/runs/x/recover"),
    ("POST", "/workflow/runs/x/cancel"), ("POST", "/workflow/runs/x/rollback"),
    ("GET", "/workflow/runs/x/files/a.png"), ("GET", "/workflow/runs/x/outputs"), ("GET", "/workflow/runs/x/events"), ("GET", "/workflow/runs/x/edits"),
    ("GET", "/workflow/runs/x/edits/model"),
    ("PUT", "/workflow/runs/x/edits"), ("POST", "/workflow/runs/x/edits/apply"),
    ("POST", "/workflow/runs/x/edits/agent"), ("POST", "/workflow/edits/layer"),
    ("GET", "/workflow/edits/layers/x/layer_0123456789abcdef.png"), ("GET", "/assets/a/edits"),
    ("PUT", "/assets/a/edits"), ("POST", "/assets/a/edits/apply"), ("POST", "/assets/a/edits/agent"),
    ("GET", "/workflow/runs/x/edits/inspect/edges"), ("GET", "/workflow/runs/x/edits/inspect/bend"),
    ("POST", "/workflow/runs/x/edits/inspect/bend/fixes"), ("GET", "/assets/a/edits/inspect/edges"),
    ("GET", "/assets/a/edits/inspect/bend"), ("POST", "/assets/a/edits/inspect/bend/fixes"),
]


@pytest.mark.parametrize("method,path", ROUTES)
def test_every_route_but_the_callback_needs_the_token(env, method, path):
    assert env.client.request(method, path, json={}).status_code == 401
    assert env.client.request(method, path, json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_every_workflow_route_is_in_the_auth_list(env):
    listed = {(m, p) for m, p in ROUTES}
    routes = [r for top in env.app.routes for r in (top.original_router.routes if hasattr(top, "original_router")
                                                      else [top])]
    shapes = {(m, r.path) for r in routes if hasattr(r, "methods")
              and (r.path.startswith("/workflow") or "/edits" in r.path) for m in r.methods if m != "HEAD"}
    callback = ("POST", "/workflow/webhooks/custom")
    assert callback in shapes
    for method, path in shapes - {callback}:
        probe = path.replace("{run_id}", "x").replace("{path:path}", "a.png").replace("{asset_id}", "a")
        probe = probe.replace("{channel}", "webhook").replace("{item_id}", "1").replace("{provider}", "tripo")
        probe = probe.replace("{workflow}", "demo.standard")
        probe = probe.replace("{owner}", "x").replace("{name}", "layer_0123456789abcdef.png")
        assert (method, probe) in listed, (method, path)


# ------------------------------------------------------------- settings

def test_definitions_and_defaults(env):
    defs = env.client.get("/workflow/definitions", headers=H).json()["definitions"]
    demo = next(d for d in defs if d["domain"] == "demo")
    assert [n["id"] for n in demo["nodes"]] == ["plan", "assemble", "collect", "grind", "deliver", "draw", "check", "fin"]
    assert demo["keyStops"] == ["deliver"] and demo["everyStops"] == ["assemble", "deliver", "plan"]
    assert set(demo["nodes"][0]) == {"id", "label", "stage", "by", "saves", "redo", "skills", "returnsTo", "nextNodes"}
    assert env.client.get("/workflow/defaults", headers=H).json()["defaults"]["mode"] == "auto"
    saved = env.client.put("/workflow/defaults", headers=H, json={
        "mode": "key", "spendCap": {"tokens": 50}, "workflows": {"demo.standard": "every"}}).json()["defaults"]
    assert saved["mode"] == "key" and saved["workflows"] == {"demo.standard": "every"}
    assert env.client.get("/workflow/defaults", headers=H).json()["defaults"] == saved
    assert env.client.put("/workflow/defaults", headers=H, json={"mode": "custom"}).status_code == 422
    run = start_run(env)
    assert run["policy"]["mode"] == "every" and run["policy"]["spendCap"] == {"tokens": 50.0}


def test_channels_roundtrip_never_returns_the_secret_and_test_buttons(env):
    receiver = Receiver()
    try:
        got = env.client.get("/workflow/channels", headers=H).json()["channels"]
        assert got["desktop"]["available"] is False and got["webhook"]["secretMasked"] is None
        saved = env.client.put("/workflow/channels", headers=H, json={
            "desktop": {"enabled": True, "delaySeconds": 5},
            "webhook": {"enabled": True, "url": receiver.url, "secret": "s3cret-value", "includePaths": False},
        }).json()["channels"]
        assert saved["desktop"]["delaySeconds"] == 5 and saved["webhook"]["secretMasked"]
        assert "s3cret-value" not in json.dumps(saved)
        assert env.client.put("/workflow/channels", headers=H, json={"webhook": {"url": "ftp://x"}}).status_code == 422
        keep = env.client.put("/workflow/channels", headers=H, json={"webhook": {"enabled": True, "url": receiver.url,
                              "includePaths": False}}).json()["channels"]
        assert keep["webhook"]["secretMasked"] == saved["webhook"]["secretMasked"]
        assert env.client.post("/workflow/channels/webhook/test", headers=H, json={}).json() == {"ok": True}
        assert receiver.requests and receiver.requests[0][0]["x-assetstudio-event"] == "test"
        assert env.client.post("/workflow/channels/desktop_os/test", headers=H, json={}).json()["ok"] is False
        env.client.get("/workflow/desktop/pending", headers=H)
        assert env.client.post("/workflow/channels/desktop_os/test", headers=H, json={}).json() == {"ok": True}
        assert env.client.post("/workflow/channels/in_app/test", headers=H, json={}).status_code == 404
    finally:
        receiver.close()
    dead = Receiver(status=500)
    try:
        env.client.put("/workflow/channels", headers=H, json={"webhook": {"enabled": True, "url": dead.url}})
        failed = env.client.post("/workflow/channels/webhook/test", headers=H, json={}).json()
        assert failed["ok"] is False and failed["error"]
    finally:
        dead.close()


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

def test_run_lifecycle_over_http(env, tmp_path):
    run = start_run(env, title="my run", policy={"mode": "every"})
    run_id = run["id"]
    assert run["title"] == "my run" and run["policy"]["mode"] == "every"
    wait_for(lambda: pending(env, run_id))
    listed = env.client.get("/workflow/runs?domain=demo&limit=5", headers=H).json()["runs"]
    assert [r["id"] for r in listed] == [run_id] and listed[0]["pending"] == 1
    assert env.client.get("/workflow/runs?domain=vfx", headers=H).json()["runs"] == []
    assert env.client.get("/workflow/runs/nope", headers=H).status_code == 404
    assert env.client.delete(f"/workflow/runs/{run_id}", headers=H).status_code == 409
    request = pending(env, run_id)[0]
    snip = "data:image/png;base64," + base64.b64encode(PNG).decode()
    bad = env.client.post(f"/workflow/runs/{run_id}/resume", headers=H, json={
        "interruptId": request["interruptId"], "action": "approve", "viewportSnips": ["data:text/plain;base64,AA=="]})
    assert bad.status_code == 422
    too_many = env.client.post(f"/workflow/runs/{run_id}/resume", headers=H, json={
        "interruptId": request["interruptId"], "action": "approve", "viewportSnips": [snip] * 9})
    assert too_many.status_code == 422
    env.client.put(f"/workflow/runs/{run_id}/policy", headers=H, json={
        "mode": "auto", "stops": {}, "maxRework": 2, "spendCap": {}})
    run_to(env, run_id)
    assert env.client.delete(f"/workflow/runs/{run_id}", headers=H).json() == {"ok": True}
    assert env.client.get(f"/workflow/runs/{run_id}", headers=H).status_code == 404


def test_resume_stores_snips_as_png_and_conflicts_on_second_answer(env):
    run_id = start_run(env, policy={"mode": "every"})["id"]
    wait_for(lambda: pending(env, run_id))
    request = pending(env, run_id)[0]
    snip = "data:image/png;base64," + base64.b64encode(PNG).decode()
    body = {"interruptId": request["interruptId"], "action": "approve", "viewportSnips": [snip, snip]}
    assert env.client.post(f"/workflow/runs/{run_id}/resume", headers=H, json=body).status_code == 200
    saved = env.svc.records.interrupt(request["interruptId"])["decision"]["viewportSnips"]
    assert len(saved) == 2 and all(Path(p).read_bytes() == PNG for p in saved)
    assert env.client.post(f"/workflow/runs/{run_id}/resume", headers=H, json=body).status_code == 409


def test_cancel_recover_rollback_over_http(env):
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    out = env.client.post(f"/workflow/runs/{run_id}/rollback", headers=H, json={"nodeId": "collect"})
    assert out.status_code == 200
    run_to(env, run_id)
    assert env.client.post(f"/workflow/runs/{run_id}/rollback", headers=H, json={"nodeId": "nope"}).status_code == 404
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

def test_files_inside_the_tree_only(env):
    one, two = start_run(env)["id"], start_run(env)["id"]
    run_to(env, one)
    run_to(env, two)
    mine = env.svc.runtime.tree_dir(one)
    other = env.svc.runtime.tree_dir(two)
    (mine / "shots").mkdir(parents=True, exist_ok=True)
    (mine / "shots" / "a.png").write_bytes(PNG)
    (other / "secret.txt").write_text("other run")
    (Path(env.store.root) / "outside.txt").write_text("outside")
    get = lambda p: env.client.get(f"/workflow/runs/{one}/files/{p}", headers=H)  # noqa: E731
    ok = get("shots/a.png")
    assert ok.status_code == 200 and ok.content == PNG and ok.headers["content-type"] == "image/png"
    for attempt in (
        "../outside.txt", "..%2F..%2Foutside.txt", "%2e%2e/%2e%2e/outside.txt", "shots/../../outside.txt",
        f"..%2F{other.name}%2Fsecret.txt", "%5C..%5Coutside.txt", "shots", "missing.png",
        str(other / "secret.txt").replace("\\", "/"), str(Path(env.store.root) / "outside.txt").replace("\\", "/"),
        "%2F" + str(other / "secret.txt").replace("\\", "/").lstrip("/").replace("/", "%2F"),
    ):
        response = get(attempt)
        assert response.status_code == 404, attempt
        assert b"outside" not in response.content and b"other run" not in response.content


def test_recorded_input_file_may_be_read_by_absolute_path_but_nothing_else(env):
    inputs = Path(env.store.root) / "workflow_inputs"
    inputs.mkdir(parents=True)
    concept, stranger = inputs / "concept.png", inputs / "other.png"
    concept.write_bytes(PNG)
    stranger.write_bytes(PNG)
    run_id = start_run(env, input={"concept": str(concept)})["id"]
    absolute = str(concept).replace("\\", "/")
    from urllib.parse import quote

    assert env.client.get(f"/workflow/runs/{run_id}/files/{quote(absolute, safe='')}", headers=H).content == PNG
    assert env.client.get(f"/workflow/runs/{run_id}/files/{quote(str(stranger), safe='')}",
                          headers=H).status_code == 404


# --------------------------------------------------------------- events

def test_long_poll_returns_early_on_an_event_and_after_wait_otherwise(env):
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    last = last_after_notice(env, run_id)
    assert env.client.get(f"/workflow/runs/{run_id}", headers=H).json()["run"]["lastSeq"] == last
    started = time.monotonic()
    quiet = env.client.get(f"/workflow/runs/{run_id}/events?after={last}&wait=1", headers={**H, "Accept": "application/json"})
    assert 0.8 <= time.monotonic() - started < 5
    assert quiet.json() == {"events": [], "lastSeq": last}
    threading.Timer(0.4, lambda: env.svc.runtime._emit(run_id, "log", {"text": "hello"})).start()
    started = time.monotonic()
    early = env.client.get(f"/workflow/runs/{run_id}/events?after={last}&wait=20", headers={**H, "Accept": "application/json"})
    assert time.monotonic() - started < 8
    body = early.json()
    assert [e["payload"]["text"] for e in body["events"]] == ["hello"] and body["lastSeq"] == last + 1
    replay = env.client.get(f"/workflow/runs/{run_id}/events?after=0", headers=H).json()
    assert replay["events"][0]["kind"] == "run_status" and replay["lastSeq"] == last + 1
    assert set(replay["events"][0]) == {"seq", "runId", "rootRunId", "nodeId", "kind", "payload", "ts"}


def test_long_poll_is_not_ended_by_an_event_the_caller_already_has(env, monkeypatch):
    """The announcement of an event follows its record; a caller who read the record in between keeps waiting."""
    runtime = env.svc.runtime
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    before = last_after_notice(env, run_id)
    announce = runtime._broadcast

    def late(stored):
        time.sleep(0.5)
        return announce(stored)

    monkeypatch.setattr(runtime, "_broadcast", late)
    threading.Thread(target=lambda: runtime._emit(run_id, "log", {"text": "known"})).start()
    known = wait_for(lambda: [e["seq"] for e in runtime.events(run_id, before)])[0]
    started = time.monotonic()
    quiet = env.client.get(f"/workflow/runs/{run_id}/events?after={known}&wait=1.5", headers={**H, "Accept": "application/json"})
    assert 1.3 <= time.monotonic() - started < 6
    assert quiet.json() == {"events": [], "lastSeq": known}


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

def test_webhook_callback_accepts_one_good_request_and_answers_every_failure_alike(env):
    receiver = Receiver()
    secret = "callback-secret"
    try:
        env.client.put("/workflow/channels", headers=H, json={
            "webhook": {"enabled": True, "url": receiver.url, "secret": secret, "includePaths": False}})
        run_id = start_run(env, policy={"mode": "every"})["id"]
        wait_for(lambda: pending(env, run_id))
        sent = wait_for(lambda: [json.loads(b) for _, b in receiver.requests if json.loads(b).get("event") == "interrupt"], 20)
        message = sent[0]
        token, interrupt_id = message["actionToken"], message["interruptId"]
        assert interrupt_id == pending(env, run_id)[0]["interruptId"]

        def call(body: dict, *, secret_used: str = secret, ts: float | None = None, sig: str | None = None):
            raw = json.dumps(body).encode()
            stamp = str(int(ts if ts is not None else time.time()))
            headers = {"X-AssetStudio-Timestamp": stamp, "Content-Type": "application/json",
                       "X-AssetStudio-Signature": sig or sign(secret_used, stamp, raw)}
            return env.client.post("/workflow/webhooks/custom", content=raw, headers=headers)

        good = {"interruptId": interrupt_id, "actionToken": token, "action": "approve", "note": "from phone"}
        failures = [
            call(good, secret_used="wrong"),
            call(good, ts=time.time() - 3600),
            call({**good, "actionToken": "not-the-token"}),
            call({**good, "interruptId": "unknown"}),
            env.client.post("/workflow/webhooks/custom", content=b"{}"),
        ]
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
    finally:
        receiver.close()


def test_webhook_callback_without_a_configured_secret_is_refused(env):
    raw = b'{"interruptId": "x", "actionToken": "y", "action": "approve"}'
    headers = {"X-AssetStudio-Timestamp": str(int(time.time())), "X-AssetStudio-Signature": sign("", "1", raw)}
    assert env.client.post("/workflow/webhooks/custom", content=raw, headers=headers).status_code == 401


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
    module.apply_to_asset = lambda store, asset_id, ops: {"assetId": asset_id + "-v2", "applied": [o["id"] for o in ops],
                                                          "reconfirm": [], "notes": []}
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

    from core_daemon.workflow.model3d import agent_step

    def ask_json(name, instruction, *, files={}, check, **kwargs):
        ctx = gates.context()
        assert name == "edit_agent" and "make it taller" in instruction and ctx.run_id == run_id
        folder = ctx.new_dir()
        assert Path(env.svc.runtime.tree_dir(run_id)) in folder.parents
        ctx.spend("tokens", 7)
        return check({"ops": [{"id": "a1", "tool": "part", "by": "user", "enabled": True, "label": "taller",
                               "target": {"part": "x"}}]})

    monkeypatch.setattr(agent_step, "ask_json", ask_json)
    proposal = env.client.post(f"/workflow/runs/{run_id}/edits/agent", headers=H,
                               json={"text": "make it taller", "selection": {"part": "x"}}).json()
    assert [(o["id"], o["by"]) for o in proposal["ops"]] == [("a1", "agent")]
    assert env.client.get(f"/workflow/runs/{run_id}/edits", headers=H).json()["edits"][0]["id"] == "e1"
    assert env.client.get(f"/workflow/runs/{run_id}", headers=H).json()["run"]["spent"]["tokens"] == 17.0


def test_asset_edit_routes(env, fake_edits):
    asset = env.store.import_bytes(sample_glb(), "model.glb")
    asset_id = asset["id"] if isinstance(asset, dict) else asset
    op = {"id": "e1", "tool": "part", "by": "user", "enabled": True, "label": "m", "target": {"part": "x"}}
    assert env.client.get(f"/assets/{asset_id}/edits", headers=H).json()["edits"] == []
    put = env.client.put(f"/assets/{asset_id}/edits", headers=H, json={"edits": [op]}).json()
    assert put["edits"][0]["id"] == "e1"
    done = env.client.post(f"/assets/{asset_id}/edits/apply", headers=H, json={}).json()
    assert done["assetId"] == asset_id + "-v2" and done["applied"] == ["e1"]
    assert env.client.get("/assets/missing/edits", headers=H).status_code == 404


def test_library_agent_proposes_without_changing_the_asset_or_saved_edits(env, monkeypatch):
    from core_daemon.ai import agent
    from core_daemon.ai.work import Helper

    asset_id = env.store.import_bytes(sample_glb(), "model.glb")["id"]
    url = f"/assets/{asset_id}/edits"
    folders = []

    def reply(ctx, instruction, work_dir, **kwargs):
        assert "Signal" in instruction and "Jade" in instruction and "move up" in instruction
        assert ctx.store is env.store
        folders.append(work_dir)
        return agent.Said(json.dumps({"ops": [{"tool": "part", "label": "move up", "target": {"part": "Signal"},
                                               "params": {"translate": [0, 0.2, 0]}}]}), Helper("program", "claude", "Claude Code"))

    monkeypatch.setattr(agent, "run_session", reply)
    assert env.client.post(url + "/agent", headers=H, json={"text": " "}).status_code == 422
    response = env.client.post(url + "/agent", headers=H, json={"text": "move up", "selection": ["Signal"]})
    assert response.status_code == 200, response.text
    op, = response.json()["ops"]
    assert op["by"] == "agent" and op["status"] == "ok" and op["params"]["translate"] == [0, .2, 0]
    assert env.client.get(url, headers=H).json()["edits"] == []
    assert len(folders) == 1 and not folders[0].exists()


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
    from test_workflow_bend import build_glb, hard_weights

    asset_id = env.store.import_bytes(build_glb(hard_weights), "arm.glb")["id"]
    joints = env.client.get(f"/assets/{asset_id}/edits/inspect/bend", headers=H).json()["joints"]
    assert any(row["joint"] == "mid" and row["flagged"] for row in joints)
    fixes = env.client.post(f"/assets/{asset_id}/edits/inspect/bend/fixes", headers=H, json={"joint": "mid"}).json()
    assert fixes["fixes"] and all(f["previewDataUrl"].startswith("data:image/png;base64,") for f in fixes["fixes"])
    assert sum(f["recommended"] for f in fixes["fixes"]) == 1
    assert env.client.post(f"/assets/{asset_id}/edits/inspect/bend/fixes", headers=H, json={}).status_code == 422
    edges = env.client.get(f"/assets/{asset_id}/edits/inspect/edges", headers=H, params={"part": "nope"})
    assert edges.status_code == 200 and edges.json() == {"edges": []}
    assert env.client.get("/assets/missing/edits/inspect/bend", headers=H).status_code == 404


def test_outputs_of_steps_are_read_by_name(env):
    run_id = start_run(env)["id"]
    run_to(env, run_id)
    body = env.client.get(f"/workflow/runs/{run_id}/outputs?nodes=plan,,nothing", headers=H).json()["outputs"]
    assert set(body) == {"plan", "nothing"} and body["nothing"]["items"] == []
    assert body["plan"]["items"] and body["plan"]["items"][0]["runId"] == run_id


def test_the_model_websites_are_listed_with_what_is_known(env):
    sites = env.client.get("/workflow/providers", headers=H).json()["providers"]
    assert [(s["id"], s["loggedIn"], s["resting"]) for s in sites] == [("tripo", None, False), ("meshy", None, False)]
    assert env.client.post("/workflow/providers/meshy/check", headers=H).json()["providers"][1]["loggedIn"] is None
    assert env.client.post("/workflow/providers/zbrush/check", headers=H).status_code == 404
