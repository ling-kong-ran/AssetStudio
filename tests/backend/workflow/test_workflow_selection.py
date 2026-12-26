from types import SimpleNamespace
import threading

import pytest

from core_daemon import ai
from core_daemon.ai import channels, programs, selection
from core_daemon.store import Problem
from core_daemon.workflow import runtime


def test_saturated_queue_releases_worker_and_memory_is_independent(monkeypatch):
    q = runtime._TakeTurns(lambda: 1)
    monkeypatch.setattr(runtime, "available_memory_gb", lambda: None)
    q.put("one", lambda: 1)
    q.put("two", lambda: 2)
    assert q.get()() == 1
    assert q.snapshot() == {"active": 1, "limit": 1, "pending": 1, "availableGiB": None, "lowMemory": None}
    monkeypatch.setattr(runtime, "available_memory_gb", lambda: .8)
    q.done()
    assert q.snapshot()["availableGiB"] == .8 and q.snapshot()["lowMemory"]
    assert q.get()() == 2
    q.done()
    assert q.snapshot()["active"] == 0


@pytest.mark.parametrize("domain", ["model_3d", "motion", "sfx", "vfx"])
def test_queued_children_keep_program_and_model(domain, monkeypatch):
    monkeypatch.setattr(programs, "get_cli_settings", lambda _: {"preferredCli": "codex"})
    monkeypatch.setattr(programs, "codex_model", lambda: "explicit")
    monkeypatch.setattr(channels, "list_ai_providers", lambda _: {"providers": [], "activeLlm": None})
    saved = ai.selection_for_run(None, {})
    seen = []

    def read(key):
        seen.append(key)
        return {"input": {"_selection": saved}}

    monkeypatch.setattr(programs, "codex_model", lambda: "other")
    monkeypatch.setattr(programs, "get_cli_settings", lambda _: {"preferredCli": "claude"})
    rt = SimpleNamespace(store=None, records=SimpleNamespace(run=read))
    child = runtime.RunCtx(rt, {"run_id": "child", "root_run_id": "parent", "domain": domain,
                                "workflow_id": domain}, threading.Event())
    assert child.program == "codex" and child.models == {"codex": "explicit"}
    assert set(seen) == {"parent"}
    assert selection.channel_for(child, False) is None


def test_saved_channel_ignores_default_switch_but_rejects_endpoint_change(monkeypatch):
    provider = dict(id="a", shortName="A", protocol="gemini", model="one", baseUrl="https://example.org",
                    capability="dialogue", requiresKey=False, configured=True, enabled=True)
    listing = {"providers": [provider], "activeLlm": "a"}
    monkeypatch.setattr(channels, "list_ai_providers", lambda _: listing)
    monkeypatch.setattr(channels, "get_decrypted_key", lambda *_: "secret")
    ctx = SimpleNamespace(store=None, selection=ai.selection_for_run(None, {"cli": "auto"}))
    assert "secret" not in str(ctx.selection)
    listing["activeLlm"] = "b"
    assert selection.channel_for(ctx, True)["model"] == "one"
    provider["model"] = "two"
    with pytest.raises(Problem):
        selection.channel_for(ctx, False)
