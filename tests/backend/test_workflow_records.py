from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from core_daemon.store import Store
from core_daemon.workflow.records import Records


def _fake_store(tmp_path):
    return SimpleNamespace(root=tmp_path)


def test_constructor_accepts_store_and_duck_root_idempotent_wal_and_indexes(tmp_path):
    duck = _fake_store(tmp_path / "duck")
    rec1 = Records(duck)
    assert (duck.root / "workflows.db").is_file()

    rec1.create_run(run_id="r1", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d", title="Keep me")
    # Constructing a second instance on the same root must be idempotent and keep existing data.
    rec2 = Records(duck)
    assert rec2.run("r1")["title"] == "Keep me"

    with closing(rec2.connect()) as db:
        mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        def indexed_columns(table: str) -> set[tuple[str, ...]]:
            cols_sets: set[tuple[str, ...]] = set()
            for idx in db.execute(f"PRAGMA index_list({table})").fetchall():
                cols = tuple(
                    row["name"]
                    for row in db.execute(f"PRAGMA index_info({idx['name']})").fetchall()
                )
                cols_sets.add(cols)
            return cols_sets

        assert ("root_run_id", "seq") in indexed_columns("workflow_events")
        assert ("status",) in indexed_columns("workflow_interrupts")
        assert ("project_id", "updated_at") in indexed_columns("workflow_runs")
        assert ("parent_run_id",) in indexed_columns("workflow_runs")

    # Also works with a real Store instance.
    real_store = Store(tmp_path / "real_store")
    rec_real = Records(real_store)
    created = rec_real.create_run(run_id="r_real", workflow_id="vfx.standard", workflow_version=1, domain="vfx")
    assert created["run_id"] == "r_real"


def test_runs_crud_json_decoding_filters_and_hierarchy(tmp_path):
    rec = Records(_fake_store(tmp_path))

    t0 = 1000.0
    r1 = rec.create_run(
        run_id="r1",
        project_id="prj_a",
        workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
        title="Fortress",
        status="queued",
        policy={"mode": "key", "stops": {}, "maxRework": 2, "spendCap": {"tripoCredits": 50.0}},
        input={"prompt": "ice fortress", "views": [1, 2]},
        locale="zh-CN",
        created_at=t0,
        updated_at=t0,
    )
    assert r1["root_run_id"] == "r1"
    assert r1["policy"] == {"mode": "key", "stops": {}, "maxRework": 2, "spendCap": {"tripoCredits": 50.0}}
    assert r1["input"] == {"prompt": "ice fortress", "views": [1, 2]}
    assert r1["output"] is None
    assert "policy_json" not in r1
    assert "input_json" not in r1
    assert "output_json" not in r1

    r2 = rec.create_run(
        run_id="r2",
        project_id="prj_b",
        workflow_id="vfx.standard", workflow_version=1, domain="vfx",
        title="Sparks",
        created_at=t0 + 10,
        updated_at=t0 + 10,
    )
    child_a = rec.create_run(
        run_id="r1:build:citadel",
        project_id="prj_a",
        workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
        graph="build",
        title="Citadel",
        parent_run_id="r1",
        root_run_id="r1",
        parent_interrupt_id="int_wait_1",
        child_key="citadel",
        component_id="citadel",
        created_at=t0 + 20,
        updated_at=t0 + 20,
    )
    child_b = rec.create_run(
        run_id="r1:build:wall",
        project_id="prj_a",
        workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
        graph="build",
        title="Wall",
        parent_run_id="r1",
        parent_interrupt_id="int_wait_1",
        child_key="wall",
        component_id="wall",
        created_at=t0 + 25,
        updated_at=t0 + 25,
    )
    assert child_b["root_run_id"] == "r1"
    assert rec.run("missing") is None

    # Parent listing filters and ordering by updated_at DESC.
    all_parents = rec.runs()
    assert [r["run_id"] for r in all_parents] == ["r2", "r1"]
    assert [r["run_id"] for r in rec.runs(project="prj_a")] == ["r1"]
    assert [r["run_id"] for r in rec.runs(domain="vfx")] == ["r2"]
    assert [r["run_id"] for r in rec.runs(limit=1)] == ["r2"]
    assert len(rec.runs(parents_only=False)) == 4

    # Children & child lookup.
    assert [c["run_id"] for c in rec.children("r1")] == ["r1:build:citadel", "r1:build:wall"]
    assert rec.children("r2") == []
    found_child = rec.child("int_wait_1", "citadel")
    assert found_child is not None and found_child["run_id"] == child_a["run_id"]
    assert rec.child("int_wait_1", "missing") is None

    # update_run updates scalar & JSON columns and bumps updated_at.
    updated = rec.update_run(
        "r1",
        current_node="blueprint",
        output={"assetId": "glb-123"},
        final_asset_id="glb-123",
    )
    assert updated is not None
    assert updated["current_node"] == "blueprint"
    assert updated["output"] == {"assetId": "glb-123"}
    assert updated["final_asset_id"] == "glb-123"
    assert updated["updated_at"] > t0
    assert rec.update_run("nonexistent", title="Nope") is None


def test_unknown_columns_raise_value_error(tmp_path):
    rec = Records(_fake_store(tmp_path))
    rec.create_run(run_id="r1", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d", status="queued")

    bad_payloads = [
        {"nonexistent": 1},
        {"policy_json": "{}"},
        {"status='hacked' WHERE 1=1 --": "boom"},
    ]
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            rec.create_run(run_id="r_bad", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d", **bad)
        with pytest.raises(ValueError):
            rec.update_run("r1", **bad)
        with pytest.raises(ValueError):
            rec.set_status("r1", "running", expect=("queued",), **bad)

    # Row must remain completely unmodified.
    row = rec.run("r1")
    assert row is not None and row["status"] == "queued"
    assert rec.run("r_bad") is None


def test_set_status_atomic_compare_and_set(tmp_path):
    rec = Records(_fake_store(tmp_path))
    rec.create_run(run_id="r1", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d", status="queued")

    assert rec.set_status("r1", "running", expect=("waiting_human",)) is False
    assert rec.run("r1")["status"] == "queued"
    assert rec.set_status("r1", "running", expect=()) is False
    assert rec.run("r1")["status"] == "queued"

    assert rec.set_status("r1", "running", expect=("queued", "interrupted"), current_node="intake") is True
    r1 = rec.run("r1")
    assert r1["status"] == "running"
    assert r1["current_node"] == "intake"
    assert r1["finished_at"] is None

    assert rec.set_status("r1", "completed", expect=("running",), output={"ok": True}) is True
    r1_done = rec.run("r1")
    assert r1_done["status"] == "completed"
    assert r1_done["output"] == {"ok": True}
    assert r1_done["finished_at"] is not None

    assert rec.set_status("missing", "running") is False

    # Contention test: 16 threads race to claim queued -> running.
    rec.create_run(run_id="r_race", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d", status="queued")
    barrier = threading.Barrier(16)
    winners: list[bool] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait()
        ok = rec.set_status("r_race", "running", expect=("queued",), current_node=f"worker_{idx}")
        with lock:
            winners.append(ok)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert winners.count(True) == 1
    assert winners.count(False) == 15


def test_interrupts_idempotency_no_reopen_cancel_seen_and_tree_scope(tmp_path):
    rec = Records(_fake_store(tmp_path))
    rec.create_run(run_id="root1", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d")
    rec.create_run(run_id="root1:build:a", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d", parent_run_id="root1", root_run_id="root1")
    rec.create_run(run_id="root2", workflow_id="vfx.standard", workflow_version=1, domain="vfx")

    req1 = {
        "interruptId": "int_1",
        "runId": "root1",
        "domain": "model_3d",
        "nodeId": "blueprint",
        "kind": "gallery_review",
        "title": "Review sheets",
        "summary": "Check 4 views",
        "items": [{"id": "citadel", "label": "Citadel"}],
        "options": [{"action": "approve", "label": "OK"}],
        "createdAt": 2000.0,
    }
    req_child = {
        "interruptId": "int_child",
        "runId": "root1:build:a",
        "domain": "model_3d",
        "nodeId": "shape",
        "kind": "manual_action",
        "title": "Login needed",
        "createdAt": 2005.0,
    }
    req_other = {
        "interruptId": "int_other",
        "runId": "root2",
        "domain": "vfx",
        "nodeId": "preview",
        "kind": "viewport_review",
        "title": "Check VFX",
        "createdAt": 2010.0,
    }

    assert rec.add_interrupt(req1, "hash_v1") is True
    # Duplicate insert changes nothing and returns False.
    assert rec.add_interrupt({**req1, "title": "Tampered"}, "hash_v2") is False

    loaded = rec.interrupt("int_1")
    assert loaded is not None
    assert loaded["payload"]["title"] == "Review sheets"
    assert loaded["action_token_hash"] == "hash_v1"
    assert loaded["status"] == "pending"
    assert loaded["decision"] is None
    assert loaded["seen_at"] is None
    assert "payload_json" not in loaded
    assert "decision_json" not in loaded

    assert rec.mark_seen("int_1") is True
    seen_first = rec.interrupt("int_1")["seen_at"]
    assert seen_first is not None
    time.sleep(0.01)
    assert rec.mark_seen("int_1") is True
    assert rec.interrupt("int_1")["seen_at"] == seen_first
    assert rec.mark_seen("no_such_interrupt") is False

    assert rec.add_interrupt(req_child, "hash_c") is True
    assert rec.add_interrupt(req_other, "hash_o") is True

    assert [i["interrupt_id"] for i in rec.pending_interrupts()] == ["int_1", "int_child", "int_other"]
    assert [i["interrupt_id"] for i in rec.pending_interrupts("root1")] == ["int_1", "int_child"]
    assert [i["interrupt_id"] for i in rec.pending_interrupts("root2")] == ["int_other"]

    # Resolve int_1; re-adding the same id must return False and must NOT reopen it.
    assert rec.resolve_interrupt("int_1", {"action": "approve", "note": "good"}, "in_app") is True
    assert rec.resolve_interrupt("int_1", {"action": "abort"}, "webhook") is False
    assert rec.add_interrupt(req1, "hash_reopen") is False

    resolved = rec.interrupt("int_1")
    assert resolved["status"] == "resolved"
    assert resolved["decision"] == {"action": "approve", "note": "good"}
    assert resolved["resolved_channel"] == "in_app"
    assert resolved["resolved_at"] is not None
    assert resolved["action_token_hash"] == "hash_v1"

    # Cancelling interrupts for root1:build:a only cancels its pending ones.
    assert rec.cancel_interrupts("root1:build:a") == 1
    assert rec.interrupt("int_child")["status"] == "cancelled"
    assert rec.interrupt("int_1")["status"] == "resolved"
    assert rec.interrupt("int_other")["status"] == "pending"
    assert rec.pending_interrupts("root1") == []


def test_resolve_interrupt_16_threads_exactly_one_wins(tmp_path):
    rec = Records(_fake_store(tmp_path))
    rec.create_run(run_id="r1", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d")
    assert rec.add_interrupt(
        {
            "interruptId": "int_contended",
            "runId": "r1",
            "domain": "model_3d",
            "nodeId": "highpoly",
            "kind": "viewport_review",
            "title": "Final check",
        },
        "tok_hash",
    ) is True

    n_threads = 16
    barrier = threading.Barrier(n_threads)
    results: list[tuple[int, bool]] = []
    lock = threading.Lock()

    def resolver(idx: int) -> None:
        barrier.wait()
        won = rec.resolve_interrupt(
            "int_contended",
            {"action": "approve", "actor": f"user_{idx}"},
            f"channel_{idx}",
        )
        with lock:
            results.append((idx, won))

    threads = [threading.Thread(target=resolver, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    winners = [idx for idx, won in results if won]
    assert len(results) == n_threads
    assert len(winners) == 1
    winner = winners[0]

    row = rec.interrupt("int_contended")
    assert row["status"] == "resolved"
    assert row["decision"] == {"action": "approve", "actor": f"user_{winner}"}
    assert row["resolved_channel"] == f"channel_{winner}"


def test_events_ordered_by_seq_with_after_and_limit(tmp_path):
    rec = Records(_fake_store(tmp_path))
    e1 = rec.add_event("r1", "r1", "intake", "node_start", {"attempt": 1})
    e2 = rec.add_event("r1:build:a", "r1", "shape", "log", {"text": "building"})
    rec.add_event("r2", "r2", "intake", "node_start", {"other": True})
    e3 = rec.add_event("r1", "r1", None, "run_status", {"status": "completed"})

    assert e1["seq"] < e2["seq"] < e3["seq"]
    assert e1["payload"] == {"attempt": 1}
    assert "payload_json" not in e1

    all_r1 = rec.events("r1")
    assert [e["seq"] for e in all_r1] == [e1["seq"], e2["seq"], e3["seq"]]
    assert [e["kind"] for e in all_r1] == ["node_start", "log", "run_status"]
    assert all("payload_json" not in e for e in all_r1)

    after_e1 = rec.events("r1", after=e1["seq"])
    assert [e["seq"] for e in after_e1] == [e2["seq"], e3["seq"]]

    limited = rec.events("r1", after=0, limit=2)
    assert [e["seq"] for e in limited] == [e1["seq"], e2["seq"]]
    assert rec.timing_events("r1") == (e3["seq"], [e1])
    assert rec.timing_events("absent") == (0, [])


def test_dispatches_atomic_dedup_and_finish(tmp_path):
    rec = Records(_fake_store(tmp_path))

    d1 = rec.add_dispatch("int_1", "webhook", "interrupt")
    assert isinstance(d1, str) and len(d1) > 0
    assert rec.add_dispatch("int_1", "webhook", "interrupt") is None
    # Different channel or different event is allowed.
    d2 = rec.add_dispatch("int_1", "desktop_os", "interrupt")
    d3 = rec.add_dispatch("int_1", "webhook", "resolved")
    assert d2 is not None and d3 is not None and len({d1, d2, d3}) == 3

    assert rec.finish_dispatch(d1, "sent", external_id="ext_99", error=None) is True
    assert rec.finish_dispatch(d2, "failed", error="timeout") is True
    assert rec.finish_dispatch("unknown_dispatch", "sent") is False

    with closing(rec.connect()) as db:
        row1 = dict(db.execute("SELECT * FROM channel_dispatches WHERE dispatch_id=?", (d1,)).fetchone())
        row2 = dict(db.execute("SELECT * FROM channel_dispatches WHERE dispatch_id=?", (d2,)).fetchone())
    assert row1["status"] == "sent"
    assert row1["external_msg_id"] == "ext_99"
    assert row1["error"] is None
    assert row2["status"] == "failed"
    assert row2["error"] == "timeout"

    # Concurrent dedup test.
    barrier = threading.Barrier(12)
    got: list[str | None] = []
    lock = threading.Lock()

    def dispatcher() -> None:
        barrier.wait()
        did = rec.add_dispatch("int_race", "webhook", "interrupt")
        with lock:
            got.append(did)

    threads = [threading.Thread(target=dispatcher) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(1 for x in got if x is not None) == 1


def test_once_lifecycle_falsy_values_and_concurrency(tmp_path):
    rec = Records(_fake_store(tmp_path))
    assert rec.once_get("r1", "submit") is None

    assert rec.once_begin("r1", "submit") == "new"
    assert rec.once_get("r1", "submit") == {"state": "started", "value": None}
    assert rec.once_begin("r1", "submit") == "started"

    rec.once_done("r1", "submit", {"taskId": "tripo_42"})
    assert rec.once_begin("r1", "submit") == "done"
    assert rec.once_get("r1", "submit") == {"state": "done", "value": {"taskId": "tripo_42"}}

    # Scoped per run_id and key, and preserves falsy JSON values.
    assert rec.once_begin("r2", "submit") == "new"
    rec.once_done("r2", "submit", 0)
    assert rec.once_get("r2", "submit") == {"state": "done", "value": 0}
    rec.once_done("r2", "flag", False)
    assert rec.once_get("r2", "flag") == {"state": "done", "value": False}

    # 16 threads racing on once_begin: exactly one gets "new".
    barrier = threading.Barrier(16)
    states: list[str] = []
    lock = threading.Lock()

    def racer() -> None:
        barrier.wait()
        st = rec.once_begin("r_race", "paid_call")
        with lock:
            states.append(st)

    threads = [threading.Thread(target=racer) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert states.count("new") == 1
    assert states.count("started") == 15


def test_spend_sums_whole_tree_by_root_run_id(tmp_path):
    rec = Records(_fake_store(tmp_path))
    assert rec.spent("r1") == {}

    rec.add_spend("r1", "r1", "budget", "tokens", 1200)
    rec.add_spend("r1", "r1:build:a", "shape", "tripoCredits", 25.5)
    rec.add_spend("r1", "r1:build:b", "shape", "tripoCredits", 14.5)
    rec.add_spend("r1", "r1:build:b", "mat", "tokens", 800)
    rec.add_spend("r2", "r2", "budget", "tokens", 9999)

    assert rec.spent("r1") == {"tokens": 2000.0, "tripoCredits": 40.0}
    assert rec.spent("r2") == {"tokens": 9999.0}


def test_doubts_and_clear_doubts_json_extract(tmp_path):
    rec = Records(_fake_store(tmp_path))
    rec.add_doubt("r1", "r1", {"componentId": "wall", "nodeId": "blockout", "what": "ratio", "tried": 1})
    rec.add_doubt("r1", "r1", {"componentId": "door", "nodeId": "iface", "what": "gap", "tried": 2})
    rec.add_doubt("r1", "r1", {"componentId": "roof", "nodeId": "highpoly", "what": "seam", "tried": 1})
    rec.add_doubt("r1", "r1:build:a", {"componentId": "tower", "nodeId": "iface", "what": "child gap", "tried": 1})
    rec.add_doubt("r2", "r2", {"componentId": "fx", "nodeId": "iface", "what": "other tree", "tried": 1})

    assert len(rec.doubts("r1")) == 4
    assert rec.clear_doubts("r1", []) == 0
    assert len(rec.doubts("r1")) == 4

    # Only removes matching nodeIds of run_id="r1", keeping blockout and child's iface intact.
    removed = rec.clear_doubts("r1", ["iface", "highpoly"])
    assert removed == 2
    remaining_r1 = rec.doubts("r1")
    assert [(d["componentId"], d["nodeId"]) for d in remaining_r1] == [
        ("wall", "blockout"),
        ("tower", "iface"),
    ]
    assert len(rec.doubts("r2")) == 1


def test_procs_settings_edits_and_reopen_with_second_instance(tmp_path):
    store = _fake_store(tmp_path)
    rec1 = Records(store)

    rec1.create_run(
        run_id="r1",
        project_id="p1",
        workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
        title="Mech",
        policy={"mode": "auto", "stops": {}, "maxRework": 2, "spendCap": {"tokens": 5000.0}},
        input={"prompt": "mech"},
    )
    rec1.create_run(
        run_id="r1:build:arm",
        project_id="p1",
        workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
        graph="build",
        parent_run_id="r1",
        root_run_id="r1",
        parent_interrupt_id="wait_1",
        child_key="arm",
    )
    rec1.add_interrupt(
        {
            "interruptId": "int_pending",
            "runId": "r1",
            "domain": "model_3d",
            "nodeId": "blueprint",
            "kind": "gallery_review",
            "title": "Check",
        },
        "hash_p",
    )
    rec1.add_interrupt(
        {
            "interruptId": "int_done",
            "runId": "r1:build:arm",
            "domain": "model_3d",
            "nodeId": "shape",
            "kind": "manual_action",
            "title": "Login",
        },
        "hash_d",
    )
    rec1.resolve_interrupt("int_done", {"action": "approve"}, "desktop_os")
    ev = rec1.add_event("r1", "r1", "intake", "node_done", {"seconds": 1.25})
    did = rec1.add_dispatch("int_pending", "webhook", "interrupt")
    assert did is not None
    rec1.finish_dispatch(did, "sent", external_id="wh_1")
    assert rec1.once_begin("r1", "step_a") == "new"
    rec1.once_done("r1", "step_a", {"ok": True})
    assert rec1.once_begin("r1", "step_b") == "new"
    rec1.add_spend("r1", "r1:build:arm", "shape", "meshyCredits", 12.5)
    rec1.add_doubt("r1", "r1", {"componentId": "arm", "nodeId": "highpoly", "what": "back face"})
    rec1.add_proc(12345, 987654.25, "r1", "shape", "blender")
    rec1.put_setting("policy_defaults", {"mode": "key", "maxRework": 3, "spendCap": {}, "workflows": {}})
    rec1.put_setting("explicit_none", None)
    rec1.put_edits("r1", [{"id": "e1", "tool": "part", "enabled": True}])

    # Reopen the same SQLite file with a brand-new Records instance and verify everything reads back.
    rec2 = Records(store)

    r1 = rec2.run("r1")
    assert r1["title"] == "Mech"
    assert r1["policy"]["spendCap"] == {"tokens": 5000.0}
    assert r1["input"] == {"prompt": "mech"}
    assert [c["run_id"] for c in rec2.children("r1")] == ["r1:build:arm"]
    assert rec2.child("wait_1", "arm")["run_id"] == "r1:build:arm"

    assert [i["interrupt_id"] for i in rec2.pending_interrupts("r1")] == ["int_pending"]
    done_int = rec2.interrupt("int_done")
    assert done_int["status"] == "resolved"
    assert done_int["decision"] == {"action": "approve"}
    assert done_int["resolved_channel"] == "desktop_os"

    events = rec2.events("r1")
    assert len(events) == 1 and events[0]["seq"] == ev["seq"] and events[0]["payload"] == {"seconds": 1.25}
    assert rec2.add_dispatch("int_pending", "webhook", "interrupt") is None

    assert rec2.once_get("r1", "step_a") == {"state": "done", "value": {"ok": True}}
    assert rec2.once_get("r1", "step_b") == {"state": "started", "value": None}
    assert rec2.once_begin("r1", "step_a") == "done"
    assert rec2.once_begin("r1", "step_b") == "started"

    assert rec2.spent("r1") == {"meshyCredits": 12.5}
    assert rec2.doubts("r1") == [{"componentId": "arm", "nodeId": "highpoly", "what": "back face"}]

    procs = rec2.procs()
    assert procs == [{"pid": 12345, "started": 987654.25, "run_id": "r1", "node_id": "shape", "name": "blender"}]
    assert rec2.remove_proc(12345, 987654.25) is True
    assert rec2.procs() == []

    assert rec2.get_setting("policy_defaults")["mode"] == "key"
    assert rec2.get_setting("explicit_none", "fallback") is None
    assert rec2.get_setting("missing_key", "fallback") == "fallback"

    assert rec2.edits("r1") == [{"id": "e1", "tool": "part", "enabled": True}]
    assert rec2.edits("no_edits") == []


def test_one_child_per_parent_interrupt_and_key(tmp_path) -> None:
    records = Records(_fake_store(tmp_path))
    records.create_run(run_id="r", workflow_id="d.standard", workflow_version=1, domain="d")
    records.create_run(run_id="r:part:a", workflow_id="d.standard", workflow_version=1, domain="d", parent_run_id="r", parent_interrupt_id="i1", child_key="a")
    with pytest.raises(sqlite3.IntegrityError):
        records.create_run(run_id="r:part:a.2", workflow_id="d.standard", workflow_version=1, domain="d", parent_run_id="r", parent_interrupt_id="i1", child_key="a")
    records.create_run(run_id="r:part:a.2", workflow_id="d.standard", workflow_version=1, domain="d", parent_run_id="r", parent_interrupt_id="i2", child_key="a")
    assert records.child("i2", "a")["run_id"] == "r:part:a.2"


def test_leaving_a_final_status_clears_the_finish_time(tmp_path) -> None:
    records = Records(_fake_store(tmp_path))
    records.create_run(run_id="r", workflow_id="d.standard", workflow_version=1, domain="d")
    records.set_status("r", "failed")
    assert records.run("r")["finished_at"]
    records.set_status("r", "running")
    assert records.run("r")["finished_at"] is None


def test_once_can_be_retried_only_when_cleared_before_it_was_done(tmp_path) -> None:
    records = Records(_fake_store(tmp_path))
    assert records.once_begin("r", "k") == "new"
    records.once_clear("r", "k")
    assert records.once_begin("r", "k") == "new"
    records.once_done("r", "k", {"job": 1})
    records.once_clear("r", "k")
    assert records.once_begin("r", "k") == "done"


def test_delete_tree_leaves_other_runs_alone(tmp_path) -> None:
    records = Records(_fake_store(tmp_path))
    for root in ("a", "b"):
        records.create_run(run_id=root, workflow_id="d.standard", workflow_version=1, domain="d")
        records.create_run(run_id=root + ":c", workflow_id="d.standard", workflow_version=1, domain="d", parent_run_id=root, parent_interrupt_id="i" + root, child_key="c")
        records.add_interrupt({"interruptId": "q" + root, "runId": root + ":c", "nodeId": "n", "kind": "form_confirm"}, None)
        records.add_dispatch("q" + root, "webhook", "interrupt")
        records.add_dispatch(root, "webhook", "done")
        records.add_event(root, root, None, "log", {})
        records.add_spend(root, root, None, "tokens", 5)
    assert sorted(records.delete_tree("a")) == ["a", "a:c"]
    assert records.run("a") is None and records.children("a") == [] and records.events("a") == []
    assert records.interrupt("qa") is None and records.spent("a") == {}
    assert records.add_dispatch("a", "webhook", "done")
    assert records.run("b:c") and records.interrupt("qb") and records.spent("b") == {"tokens": 5.0}
    assert records.add_dispatch("b", "webhook", "done") is None


def test_failed_event_insert_does_not_expose_terminal_state(tmp_path, monkeypatch):
    rec = Records(_fake_store(tmp_path))
    rec.create_run(run_id="r", workflow_id="model_3d.standard", workflow_version=1, domain="model_3d", status="running")

    def fail(*_):
        assert rec.run("r")["status"] == "running"
        raise RuntimeError("no stream")

    with monkeypatch.context() as patch:
        patch.setattr(rec, "_insert_event", fail)
        with pytest.raises(RuntimeError, match="no stream"):
            rec.transition_event("r", "completed", expect=("running",))
    assert rec.run("r")["status"] == "running"
    assert not rec.events("r")
    assert not rec.transition_event("r", "completed", expect=("cancelled",))
    event = rec.transition_event("r", "failed", expect=("running",), error="message")
    assert event["payload"] == {"status": "failed", "error": "message"}
    assert rec.events("r")[-1]["seq"] == event["seq"]
