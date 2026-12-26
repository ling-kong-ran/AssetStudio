from types import SimpleNamespace
import threading

import pytest

import workflow_fixture as fx
from core_daemon import ai
from core_daemon.ai import channels, programs, selection
from core_daemon.store import Problem
from core_daemon.workflow import runtime
from workflow_fixture import counter, finish, rt  # noqa: F401  (fixtures)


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


def _listed(monkeypatch, *rows, active="a"):
    listing = {"providers": [dict(id=i, shortName=i, protocol="gemini", model=m, baseUrl="https://example.org", capability="dialogue",
                                  requiresKey=False, configured=True, enabled=True) for i, m in rows], "activeLlm": active}
    monkeypatch.setattr(channels, "list_ai_providers", lambda _: listing)


@pytest.mark.parametrize("rows, active, cli, programs_now, answers", [
    ([("a", "one"), ("b", "two")], "b", "codex", "codex", "one"),  # what still works stays, whatever is the default now
    ([("a", "one"), ("b", "two")], "b", "claude", "claude", "one"),  # another program was selected
    ([("a", "changed")], "a", "codex", "codex", "changed"),  # the channel leads to another model
    ([("b", "two")], "b", "codex", "codex", "two"),  # the channel is gone
    ([], None, "codex", "codex", None),  # there is none any more: the program answers
])
def test_a_person_who_goes_on_with_a_run_confirms_who_works_on_it(rt, monkeypatch, tmp_path, rows, active, cli, programs_now, answers):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text('model = "gpt-6.3-astra"', encoding="utf-8")
    _listed(monkeypatch, ("a", "one"))
    given = {"other": 1, "cli": "codex", "cliModel": "gpt-6.3-astra"}
    pinned = ai.selection_for_run(rt.store, given)

    def boom(run_id):
        raise RuntimeError("it has no quota left")

    fx.hooks["collect"] = boom
    run_id = rt.start("demo.standard", given)["run_id"]
    finish(rt, run_id, "failed")
    fx.hooks.clear()
    rt.records.update_run(run_id, input={**rt.records.run(run_id)["input"], "_selection": pinned})
    _listed(monkeypatch, *rows, active=active)
    again = rt.start_again(run_id, cli)["run_id"]
    finish(rt, again)
    rt.recover(run_id, cli)
    finish(rt, run_id)
    for each in (run_id, again):
        saved = rt.records.run(each)["input"]
        assert saved["cli"] == saved["_selection"]["cli"] == programs_now, each
        assert (saved["_selection"]["answers"] or {}).get("model") == answers, each
        ctx = SimpleNamespace(store=rt.store, selection=saved["_selection"])
        monkeypatch.setattr(channels, "get_decrypted_key", lambda *_: "secret")
        assert (selection.channel_for(ctx, False) or {}).get("model") == answers, "it can be asked"
    said = [e["payload"]["text"] for e in rt.events(run_id, 0, 1000) if e["kind"] == "log" and "接下来由" in e["payload"].get("text", "")]
    assert len(said) == (saved["_selection"] != pinned), said
