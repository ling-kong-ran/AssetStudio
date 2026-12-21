"""Stable error codes and review decisions: the desktop app reacts to these, never to message text."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_daemon import editors, publish
from core_daemon.api import create_app
from core_daemon.mcp_compact import McpActivityLog
from core_daemon.mcp_review import review_options
from core_daemon.store import Problem, Store

TOKEN = "test-error-codes-token-1234567890"


def test_missing_editor_has_a_code(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(editors, "discover_editor", lambda kind, store=None, probe_version=False: {
        "available": False, "path": None, "detail": "已保存的 Godot 路径已失效，请重新定位或恢复自动探测"})
    with pytest.raises(Problem) as caught:
        editors.resolve_editor_path("godot")
    assert caught.value.code == "EDITOR_NOT_FOUND"


def test_publish_without_the_engine_sends_the_code(tmp_path: Path, monkeypatch):
    def missing(target, store=None):
        raise Problem(503, "未检测到本地 Blender", code="EDITOR_NOT_FOUND")

    monkeypatch.setattr(publish, "_resolve_gui_executable", missing)
    client = TestClient(create_app(Store(tmp_path / "core"), TOKEN))
    r = client.post("/assets/any/publish/blender", json={"openEngine": True},
                    headers={"Authorization": f"Bearer {TOKEN}", "X-Studio-Locale": "de"})
    assert r.status_code == 412
    assert r.json()["code"] == "EDITOR_NOT_FOUND"


def test_default_review_options_carry_their_decisions():
    assert review_options(None) == (["确认并继续", "打回重做"], ["approve", "reject"])
    assert review_options([" ", ""]) == (["确认并继续", "打回重做"], ["approve", "reject"])


def test_agent_option_text_is_read_as_before():
    assert review_options(["Approve", "Tweak lighting", "Reject and redo"]) == (
        ["Approve", "Tweak lighting", "Reject and redo"], ["approve", "option", "reject"])
    # Only the last option can reject, and only when it says so.
    assert review_options(["OK", "Cancel", "Later"])[1] == ["approve", "option", "option"]
    assert review_options(["好", "打回"])[1] == ["approve", "reject"]
    assert len(review_options([f"o{i}" for i in range(8)])[0]) == 5


def test_agents_can_state_the_decision():
    labels, kinds = review_options([
        {"label": "Ship it", "kind": "approve"},
        {"label": "Start over", "kind": "reject"},
        {"label": "Keep the handle", "kind": "option"},
        {"label": "Odd", "kind": "maybe"},
    ])
    assert labels == ["Ship it", "Start over", "Keep the handle", "Odd"]
    assert kinds == ["approve", "reject", "option", "option"]


def test_review_record_lists_option_kinds():
    rec = McpActivityLog().create_review(title="Check", description="", images=[], options=["Yes", "Cancel"])
    assert rec["options"] == ["Yes", "Cancel"]
    assert rec["optionKinds"] == ["approve", "reject"]
