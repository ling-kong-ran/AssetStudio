"""The tool `provider_browser`: what the agent of a task on a model website sees over MCP, and nobody else."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import typing
import urllib.parse
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import provider_login, website_task
from core_daemon.ai import programs
from core_daemon.api import create_app
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store
from core_daemon.website_task import Task
from places import ROOT
from test_mcp_workshop_entry import HEADERS, _rpc, _session, _tool_names
from website_desktop import JPEG, Desktop, Page, model


@pytest.fixture
def store(tmp_path, monkeypatch) -> Store:
    monkeypatch.setattr(website_task, "POLL_S", 0.005)
    return Store(tmp_path / "data")


def app_url(store: Store, scope: str, work_dir: Path | None = None) -> str:
    url = programs.resolve_mcp_connection(store, scope=scope)[0].replace("http://127.0.0.1:4178", "")
    return url + (f"&workdir={urllib.parse.quote(str(work_dir), safe='')}" if work_dir else "")


@pytest.fixture
def client(store):
    with TestClient(create_app(store, "tok"), base_url="http://127.0.0.1:4178") as client:
        yield client


class Tool:
    def __init__(self, client, url):
        self.client, self.url, self.session = client, url, _session(client, url)

    def __call__(self, action, name="provider_browser", **fields):
        """(the answer, its pictures)"""
        out = _rpc(self.client, self.url, self.session, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": name, "arguments": {"action": action, **fields}}})["result"]
        texts = [c["text"] for c in out["content"] if c["type"] == "text"]
        assert len(texts) == 1 and (name != "provider_browser" or "structuredContent" not in out)  # said once: views are long
        return json.loads(texts[0]) if not out.get("isError") else texts[0], [c for c in out["content"] if c["type"] == "image"]


@pytest.fixture
def session(store):
    work_dir = Path(store.root) / "workflow_runs" / "run1" / "generate" / "1"
    task = Task("run1_bell_1_1", "meshy", None, "a bronze bell", "", "Bell")
    session = website_task.begin(store, task, work_dir, threading.Event(), lambda line: None)
    yield session
    website_task.close(session)


def test_the_agent_works_on_the_page_with_its_one_tool(store, client, session):
    with Desktop(store, page := Page()) as desktop:
        tool = Tool(client, app_url(store, "website", session.work_dir))
        brief, pictures = tool("task")
        assert brief["ok"] and brief["data"]["description"] == "a bronze bell" and pictures == []
        look, pictures = tool("look")
        assert look["data"]["elements"][2]["name"] == "Make it" and look["data"]["picture"] == {"width": 64, "height": 40}
        assert [(p["mimeType"], p["data"]) for p in pictures] == [("image/jpeg", JPEG)] and JPEG not in json.dumps(look)
        clicked, pictures = tool("click", view=look["data"]["view"], element=3)
        assert clicked["ok"] and clicked["data"]["sent"] is True and len(pictures) == 1
        page.answers["click"] = lambda command: page.refusal(command, "STALE_VIEW")
        refused, pictures = tool("click", view="v1", element=3)
        assert (refused["ok"], refused["error"]["code"]) == (False, "STALE_VIEW")
        assert refused["data"]["sent"] is False and refused["data"]["view"] and len(pictures) == 1  # with what the page shows now
        saved = client.post("/assets", params={"source": "meshy", "name": "bell.glb", "task": session.task.id}, content=model(),
                            headers={"Authorization": "Bearer tok"}).json()
        for wrong, code in (({"outcome": "model", "asset_id": "glb-0", "reason": "x"}, "MODEL_NOT_FILED"),
                            ({"outcome": "model", "reason": "x"}, "BAD_COMMAND")):
            assert tool("finish", **wrong)[0]["error"]["code"] == code
        assert tool("finish", outcome="model", asset_id=saved["id"], reason="20 credits")[0]["ok"]
        assert tool("look")[0]["error"]["code"] == "SESSION_OVER"
        website_task.close(session)
    assert desktop.actions() == ["look", "click", "click", "release"] and session.outcome.asset_id == saved["id"]


def test_the_steps_on_a_page_are_listed_but_not_announced(store, client, session):
    """The open window shows a notice for a call of an agent. On a website there is one every few seconds, over what the person works on."""
    def live(**since):
        return client.get("/mcp/live", params=since, headers={"Authorization": "Bearer tok"}).json()

    before = live()
    seen = []
    with Desktop(store, page := Page()):
        page.answers["look"] = lambda command: seen.append(live(since=before["seq"])) or {"ok": True, **page.view()}
        assert Tool(client, app_url(store, "website", session.work_dir))("look")[0]["ok"]
        website_task.close(session)  # later it would wait for an app that has gone
    for now in (*seen, live(since=before["seq"])):
        assert (now["seq"], now["changed"], now["active"], now["newEvents"]) == (before["seq"], False, [], [])
    listed = client.get("/mcp/activity", headers={"Authorization": "Bearer tok"}).json()["items"]
    assert [(row["tool"], row["action"]) for row in listed] == [("provider_browser", "look")]
    Tool(client, app_url(store, "model_3d"))("overview", name="studio_info")
    # Any other call is announced, with the workshop whose session made it: by that the window knows whether to follow.
    assert [(row["tool"], row["scope"]) for row in live(since=before["seq"])["newEvents"]] == [("studio_info", "model_3d")]


def test_a_file_from_a_site_belongs_to_its_task_or_to_the_person(store, client):
    site = "tripo"

    def upload(number, **query):
        return client.post("/assets", params={"name": f"m{number}.glb", **query}, content=model(number), headers={"Authorization": "Bearer tok"})

    task = Task("run1_bell_1_1", site, None, "", "", "Bell")
    theirs, mine = upload(1, source=site).json()["id"], upload(2, source=site, task=task.id).json()["id"]
    upload(3, source="local")
    assert [row["assetId"] for row in website_task.fetched(store, site, 0)] == [theirs]
    website_task.deliver(store, task, mine)
    refused = upload(4, source="elsewhere")
    assert refused.status_code == 422 and all(name in refused.json()["detail"] for name in ("local", "mcp", *provider_login.SITES))


def test_the_agent_of_a_page_sees_nothing_else(store, client, session):
    url = app_url(store, "website", session.work_dir)
    assert _tool_names(client, url) == ["provider_browser"]
    tool = Tool(client, url)
    for name, action in (("assets", "list"), ("studio_info", "overview"), ("model_3d", "list_presets")):
        assert tool(action, name=name)[0]["error"]["code"] == "TOOL_OUT_OF_SCOPE"
    listed = _rpc(client, url, tool.session, {"jsonrpc": "2.0", "id": 4, "method": "resources/list", "params": {}})
    assert listed["result"]["resources"] == []
    read = _rpc(client, url, tool.session, {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "assetstudio://guide"}})
    assert "error" in read


def test_nobody_else_sees_or_uses_the_page(store, client, session):
    for scope in ("all", "model_3d", "vfx"):
        url = app_url(store, scope, session.work_dir)
        assert "provider_browser" not in _tool_names(client, url)
    # A run without a session of its own does not get into the one that is open.
    elsewhere = Path(store.root) / "workflow_runs" / "run2"
    elsewhere.mkdir(parents=True)
    for work_dir in (None, elsewhere, Path(store.root) / "workflow_runs", Path(store.root).parent):
        answer = Tool(client, app_url(store, "website", work_dir))("look")[0]
        assert answer["error"]["code"] == "NO_WEBSITE_TASK"
    # And a program that is not the app's gets the tool `workflow` only, whatever scope it names.
    assert _tool_names(client, "/mcp?scope=website") == ["workflow"]


def test_an_unknown_scope_is_refused(store, client):
    """It used to become `all`, which has every tool."""
    start = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    for url, headers in ((app_url(store, "websites"), HEADERS), (app_url(store, "website"), {**HEADERS, "X-AssetStudio-Scope": "web"})):
        refused = client.post(url, headers=headers, json=start)
        assert refused.status_code == 400 and "website" in refused.json()["error"]


def test_the_tool_offers_what_the_session_understands(store):
    tool = next(t for t in create_compact_mcp(store)._tool_manager.list_tools() if t.name == "provider_browser")
    fields = tool.parameters["properties"]
    allowed = {name: next((kind["enum"] for kind in field.get("anyOf", [field]) if "enum" in kind), None) for name, field in fields.items()}
    assert tuple(allowed["action"]) == tuple(website_task.ACTIONS)
    assert tuple(allowed["key"]) == website_task.KEYS and tuple(allowed["direction"]) == website_task.DIRECTIONS
    assert tuple(allowed["outcome"]) == tuple(website_task.OUTCOMES) and tuple(allowed["what"]) == typing.get_args(website_task.What)
    assert set(fields) - {"action"} == {name for must, may in website_task.ACTIONS.values() for name in (*must, *may)}
    assert tool.parameters["required"] == ["action"]
    skill = Path("core_daemon/presets/bundled/skill/provider-browser-3d/SKILL.md")
    text = (ROOT / skill).read_text(encoding="utf-8")
    assert f"1-{website_task.WAIT_MAX_S}" in tool.description and f"Up to {website_task.WAIT_MAX_S} seconds" in text
    named = {name for row in re.findall(r"^\| (`.+?) \|", text, re.MULTILINE) for name in re.findall(r"`(\w+)`", row)}
    assert named == set(website_task.ACTIONS)


def test_a_call_without_mcp_has_no_task(store):
    blocks = asyncio.run(create_compact_mcp(store).call_tool("provider_browser", {"action": "look"}))
    assert json.loads(blocks[0].text)["error"]["code"] == "NO_WEBSITE_TASK"
