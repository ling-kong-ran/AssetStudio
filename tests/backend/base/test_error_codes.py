"""Stable error codes and review decisions: the desktop app reacts to these, never to message text."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import editors, publish
from core_daemon.presets import store as preset_store
from core_daemon.api import create_app
from core_daemon.mcp_compact import McpActivityLog
from core_daemon.mcp_review import review_options
from core_daemon.store import Problem, Store

TOKEN = "test-error-codes-token-1234567890"


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    store = Store(tmp_path / "core")
    client = TestClient(create_app(store, TOKEN), headers={"Authorization": f"Bearer {TOKEN}", "X-Studio-Locale": "de"})
    client.store = store
    return client


def test_a_missing_editor_has_a_code_in_every_language(client: TestClient, monkeypatch):
    monkeypatch.setattr(editors, "discover_editor", lambda kind, store=None, probe_version=False: {
        "available": False, "path": None, "detail": "已保存的 Godot 路径已失效，请重新定位或恢复自动探测"})
    with pytest.raises(Problem) as caught:
        editors.resolve_editor_path("godot")
    assert caught.value.code == "EDITOR_NOT_FOUND"

    def missing(target, store=None):
        raise caught.value

    monkeypatch.setattr(publish, "_resolve_gui_executable", missing)
    r = client.post("/assets/any/publish/blender", json={"openEngine": True})
    assert (r.status_code, r.json()["code"]) == (412, "EDITOR_NOT_FOUND")


def test_a_preset_picture_that_cannot_be_had_offline_says_so(client: TestClient, monkeypatch):
    def offline(_preset):
        raise Problem(503, "thumbnail offline", code="OFFLINE_NOT_CACHED")

    monkeypatch.setattr(client.store, "asset", lambda _id: {
        "id": "ast_1", "protected": True, "storageMode": "preset_ref", "originPresets": ["model.paid_chair"]})
    monkeypatch.setattr(preset_store, "thumbnail", offline)
    r = client.get("/assets/ast_1/thumbnail")
    assert (r.status_code, r.json()["code"]) == (503, "OFFLINE_NOT_CACHED")


def test_review_options_state_what_each_of_them_decides():
    assert review_options(None) == (["确认并继续", "打回重做"], ["approve", "reject"])
    for wrong in ([], [" ", ""], ["Approve", "Tweak lighting"], ["好", "打回"], [{"label": "Odd", "kind": "maybe"}]):
        with pytest.raises(Problem):
            review_options(wrong)
    # The kind counts, not the wording.
    options = [{"label": "Reject everything", "kind": "approve"}, {"label": "Approve unconditionally", "kind": "reject"},
               {"label": "Keep the handle", "kind": "option"}]
    labels, kinds = ["Reject everything", "Approve unconditionally", "Keep the handle"], ["approve", "reject", "option"]
    assert review_options(options) == (labels, kinds)
    record = McpActivityLog().create_review(title="Check " * 40, description="Look closely. " * 80, images=[], options=options)
    assert (record["title"], record["description"]) == ("Check " * 40, "Look closely. " * 80)
    assert (record["options"], record["optionKinds"]) == (labels, kinds)
    assert review_options([{"label": f"o{i}", "kind": "option"} for i in range(8)])[0] == [f"o{i}" for i in range(8)]
