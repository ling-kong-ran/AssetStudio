"""Tests for workflow notification channels: HITLChannelBus, in-app, desktop OS, webhook and settings."""

from __future__ import annotations

import hashlib
import hmac
import http.server
import json
import logging
import socket
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from core_daemon.store import Problem
from core_daemon.workflow.channels import settings
from core_daemon.workflow.channels.base import (
    ChannelError,
    HITLChannelBus,
    check_token,
    failed_parts,
    hash_token,
    issue_token,
)
from core_daemon.workflow.channels.desktop_os import DesktopOSChannel
from core_daemon.workflow.channels.in_app import InAppChannel
from core_daemon.workflow.channels.webhook import DEFAULT_TIMEOUT_S, WebhookChannel, sign, verify
from core_daemon.workflow.records import Records


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.t = float(start)

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> float:
        self.t += float(seconds)
        return self.t


class RecordingChannel:
    def __init__(
        self,
        channel_id: str,
        *,
        is_ready: bool = True,
        fail_times: int = 0,
        error_text: str = "channel failed",
        retryable: bool = True,
        on_send: Any = None,
    ) -> None:
        self.id = channel_id
        self.is_ready = is_ready
        self.fail_times = fail_times
        self.error_text = error_text
        self.retryable = retryable
        self.on_send = on_send
        self.messages: list[dict[str, Any]] = []
        self.thread_ids: list[int] = []
        self.attempts = 0
        self._lock = threading.Lock()

    def ready(self) -> bool:
        return self.is_ready

    def send(self, message: dict[str, Any]) -> str | None:
        with self._lock:
            self.attempts += 1
            attempt = self.attempts
            self.thread_ids.append(threading.get_ident())
        if callable(self.on_send):
            self.on_send(message, attempt)
        if attempt <= self.fail_times:
            raise ChannelError(self.error_text, retryable=self.retryable)
        with self._lock:
            self.messages.append(dict(message))
            return f"ext_{self.id}_{len(self.messages)}"


def _make_store(tmp_path: Path) -> SimpleNamespace:
    root = tmp_path / "studio"
    root.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(root=root)


def _make_run(
    records: Records,
    run_id: str = "run_1",
    *,
    mode: str = "key",
    parent_run_id: str | None = None,
    title: str = "Ice Fortress",
    error: str | None = None,
    output: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return records.create_run(
        run_id=run_id,
        workflow_id="model_3d.standard", workflow_version=1, domain="model_3d",
        title=title,
        status="waiting_human",
        current_node="blueprint",
        parent_run_id=parent_run_id,
        root_run_id=parent_run_id or run_id,
        policy={"mode": mode, "stops": {}, "maxRework": 2, "spendCap": {}},
        error=error, output=output,
    )


def _make_request(
    run_id: str = "run_1",
    interrupt_id: str = "int_1",
    *,
    person_only: bool = False,
    created_at: float | None = None,
    items: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    req: dict[str, Any] = {
        "interruptId": interrupt_id,
        "runId": run_id,
        "domain": "model_3d",
        "nodeId": "blueprint",
        "kind": "gallery_review",
        "title": "Review blueprint",
        "summary": "Please check the 4 component sheets",
        "items": items if items is not None else [],
        "assetId": None,
        "options": [{"action": "approve", "label": "Approve", "style": "primary"}],
        "expiresAt": None,
    }
    if person_only:
        req["personOnly"] = True
    if created_at is not None:
        req["createdAt"] = created_at
    return req


def _dispatch_rows(records: Records) -> list[dict[str, Any]]:
    with closing(records.connect()) as db:
        rows = db.execute("SELECT * FROM channel_dispatches ORDER BY rowid ASC").fetchall()
    return [dict(r) for r in rows]


class _LocalWebhookServer:
    """Real local ThreadingHTTPServer capturing raw request bytes, headers and path."""

    def __init__(self, responses: list[tuple[int, dict[str, str], bytes]] | None = None) -> None:
        self.received: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self._responses = list(responses or [])
        self._default = (200, {"X-Request-Id": "srv_ok"}, b'{"ok":true}')
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with parent.lock:
                    parent.received.append({"path": self.path, "headers": hdrs, "body": raw_body})
                    status, resp_headers, resp_body = (
                        parent._responses.pop(0) if parent._responses else parent._default
                    )
                self.send_response(status)
                for key, value in resp_headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)

            def do_GET(self) -> None:  # noqa: N802
                with parent.lock:
                    parent.received.append({"path": self.path, "headers": dict(self.headers), "body": b""})
                self.send_response(200)
                self.end_headers()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/hook"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)


# ----------------------------------------------------------------------
# HITLChannelBus: escalation, presence, resolution, unattended, child runs
# ----------------------------------------------------------------------


def test_escalation_focused_delay_and_presence_expiry(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(1000.0)
    app_ch = RecordingChannel("in_app")
    desk_ch = RecordingChannel("desktop_os")
    hook_ch = RecordingChannel("webhook")

    bus = HITLChannelBus(records, [app_ch, desk_ch, hook_ch], now=clock, delay_s=lambda: 30.0)
    try:
        run = _make_run(records, "r1", mode="key")
        req = _make_request("r1", "int_1", created_at=clock())

        # Focused heartbeat keeps window in front for 5 seconds.
        bus.presence(True)
        assert bus.is_focused() is True
        bus.opened(run, req)
        bus.flush()

        # In-app fires immediately; outer channels wait for delaySeconds while focused.
        assert len(app_ch.messages) == 1
        assert app_ch.messages[0]["event"] == "interrupt"
        assert desk_ch.messages == []
        assert hook_ch.messages == []

        # Keep refreshing presence every 4s until 29s: outer channels still silent.
        for _ in range(7):
            clock.advance(4.0)
            bus.presence(True)
            bus.tick()
            bus.flush()
        assert clock() == 1028.0
        assert desk_ch.messages == []
        assert hook_ch.messages == []

        clock.advance(1.0)  # t = 1029.0 (delay 30s not yet reached)
        bus.presence(True)
        bus.tick()
        bus.flush()
        assert desk_ch.messages == []
        assert hook_ch.messages == []

        # At t = 1030.0 (30s elapsed), escalate even though still focused.
        clock.advance(1.0)
        bus.presence(True)
        bus.tick()
        bus.flush()
        assert len(desk_ch.messages) == 1
        assert len(hook_ch.messages) == 1

        # Subsequent ticks never duplicate.
        clock.advance(10.0)
        bus.tick()
        bus.flush()
        assert len(desk_ch.messages) == 1
        assert len(hook_ch.messages) == 1
    finally:
        bus.stop()


def test_presence_heartbeat_5s_window_and_immediate_blur(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(2000.0)
    app_ch = RecordingChannel("in_app")
    desk_ch = RecordingChannel("desktop_os")
    bus = HITLChannelBus(records, [app_ch, desk_ch], now=clock, delay_s=lambda: 30.0)
    try:
        run1 = _make_run(records, "r1", mode="key")
        req1 = _make_request("r1", "int_1", created_at=clock())
        bus.presence(True)
        bus.opened(run1, req1)
        bus.flush()
        assert desk_ch.messages == []

        # 4.9s later still considered in front.
        clock.advance(4.9)
        assert bus.is_focused() is True
        bus.tick()
        bus.flush()
        assert desk_ch.messages == []

        # At 5.0s since last heartbeat, window is no longer in front -> escalates at once.
        clock.advance(0.1)
        assert bus.is_focused() is False
        bus.tick()
        bus.flush()
        assert len(desk_ch.messages) == 1

        # focused=False ends focus immediately (even at 0s).
        run2 = _make_run(records, "r2", mode="key")
        req2 = _make_request("r2", "int_2", created_at=clock())
        bus.presence(True)
        assert bus.is_focused() is True
        bus.opened(run2, req2)
        bus.flush()
        assert len(desk_ch.messages) == 1

        bus.presence(False)
        assert bus.is_focused() is False
        bus.tick()
        bus.flush()
        assert len(desk_ch.messages) == 2
        assert desk_ch.messages[1]["interruptId"] == "int_2"
    finally:
        bus.stop()


def test_resolved_before_delay_sends_nothing_to_outer_channels(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(3000.0)
    app_ch = RecordingChannel("in_app")
    desk_ch = RecordingChannel("desktop_os")
    hook_ch = RecordingChannel("webhook")
    bus = HITLChannelBus(records, [app_ch, desk_ch, hook_ch], now=clock, delay_s=lambda: 30.0)
    try:
        run = _make_run(records, "r1", mode="every")
        req = _make_request("r1", "int_early", created_at=clock())
        bus.presence(True)
        bus.opened(run, req)
        bus.flush()
        assert [m["event"] for m in app_ch.messages] == ["interrupt"]
        assert desk_ch.messages == []
        assert hook_ch.messages == []

        clock.advance(3.0)
        assert records.resolve_interrupt("int_early", {"action": "approve"}, "in_app") is True
        bus.resolved(run, "int_early", "in_app")
        bus.flush()
        assert [m["event"] for m in app_ch.messages] == ["interrupt", "resolved"]

        # Advance well past delay and lose focus: outer channels must still receive nothing.
        clock.advance(60.0)
        bus.tick()
        bus.flush()
        assert [m["event"] for m in desk_ch.messages] == ["resolved"]
        assert hook_ch.messages == []

        # Also check cancelled interrupt in DB before delay.
        req2 = _make_request("r1", "int_cancelled", created_at=clock())
        bus.presence(True)
        bus.opened(run, req2)
        bus.flush()
        records.cancel_interrupts("r1")
        clock.advance(60.0)
        bus.tick()
        bus.flush()
        assert [m["event"] for m in desk_ch.messages] == ["resolved"]
        assert hook_ch.messages == []
    finally:
        bus.stop()


def test_at_most_once_across_two_buses_and_claims_before_send(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records1 = Records(store)
    records2 = Records(store)
    clock = FakeClock(4000.0)

    claimed_before_send: list[bool] = []

    def check_claimed_during_send(msg: dict[str, Any], _attempt: int) -> None:
        # Must already have a row in channel_dispatches BEFORE channel.send executes.
        rows = _dispatch_rows(records1)
        matched = [
            r for r in rows
            if r["interrupt_id"] == msg["interruptId"] and r["channel"] == "desktop_os" and r["event"] == "interrupt"
        ]
        claimed_before_send.append(len(matched) == 1 and matched[0]["status"] == "pending")

    app1 = RecordingChannel("in_app")
    desk1 = RecordingChannel("desktop_os", on_send=check_claimed_during_send)
    hook1 = RecordingChannel("webhook")

    app2 = RecordingChannel("in_app")
    desk2 = RecordingChannel("desktop_os")
    hook2 = RecordingChannel("webhook")

    bus1 = HITLChannelBus(records1, [app1, desk1, hook1], now=clock, delay_s=lambda: 30.0)
    bus2 = HITLChannelBus(records2, [app2, desk2, hook2], now=clock, delay_s=lambda: 30.0)
    try:
        run = _make_run(records1, "r_once", mode="key")
        req = _make_request("r_once", "int_once", created_at=clock())

        # Unfocused -> immediate dispatch across all channels on bus1.
        bus1.opened(run, req)
        bus1.flush()
        assert claimed_before_send == [True]
        assert len(app1.messages) == 1
        assert len(desk1.messages) == 1
        assert len(hook1.messages) == 1

        # Second bus on the same database sees the same interrupt & ticks: sends NOTHING.
        bus2.opened(run, req)
        bus2.tick()
        bus2.flush()
        assert app2.messages == []
        assert desk2.messages == []
        assert hook2.messages == []

        # Finished event is also at-most-once across two bus instances.
        bus1.finished(run, "done")
        bus1.flush()
        bus2.finished(run, "done")
        bus2.flush()
        assert [m["event"] for m in desk1.messages] == ["interrupt", "done"]
        assert desk2.messages == []
        assert len(hook1.messages) == 2
        assert hook2.messages == []
    finally:
        bus1.stop()
        bus2.stop()


def test_failed_send_recorded_and_capped_at_three_attempts(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(5000.0)

    # Always fails vs fails twice then recovers vs healthy sibling.
    bad_ch = RecordingChannel("webhook", fail_times=99, error_text="upstream unavailable")
    flaky_ch = RecordingChannel("desktop_os", fail_times=2, error_text="temp glitch")
    app_ch = RecordingChannel("in_app")

    bus = HITLChannelBus(records, [app_ch, flaky_ch, bad_ch], now=clock, delay_s=lambda: 30.0)
    try:
        run = _make_run(records, "r_fail", mode="key")
        req = _make_request("r_fail", "int_fail", created_at=clock())
        bus.opened(run, req)
        bus.flush()

        # Healthy sibling still succeeded immediately.
        assert len(app_ch.messages) == 1
        assert bad_ch.attempts == 1
        assert flaky_ch.attempts == 1

        # Failure recorded with error in DB.
        rows = {(r["channel"], r["event"]): r for r in _dispatch_rows(records)}
        assert rows[("webhook", "interrupt")]["status"] == "failed"
        assert "upstream unavailable" in rows[("webhook", "interrupt")]["error"]
        assert rows[("desktop_os", "interrupt")]["status"] == "failed"

        # Repeated ticks retry up to 3 total attempts and stop.
        for _ in range(8):
            clock.advance(1.0)
            bus.tick()
            bus.flush()

        assert bad_ch.attempts == 3
        assert flaky_ch.attempts == 3
        assert len(flaky_ch.messages) == 1

        rows = {(r["channel"], r["event"]): r for r in _dispatch_rows(records)}
        assert rows[("webhook", "interrupt")]["status"] == "failed"
        assert rows[("desktop_os", "interrupt")]["status"] == "sent"
        assert rows[("desktop_os", "interrupt")]["error"] is None
        assert rows[("desktop_os", "interrupt")]["external_msg_id"] == "ext_desktop_os_1"
    finally:
        bus.stop()


def test_unattended_mode_and_child_run_filtering(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(6000.0)
    app_ch = RecordingChannel("in_app")
    desk_ch = RecordingChannel("desktop_os")
    hook_ch = RecordingChannel("webhook")
    bus = HITLChannelBus(records, [app_ch, desk_ch, hook_ch], now=clock, delay_s=lambda: 10.0)
    try:
        auto_run = _make_run(records, "r_auto", mode="auto")
        normal_req = _make_request("r_auto", "int_normal", person_only=False, created_at=clock())
        person_req = _make_request("r_auto", "int_person", person_only=True, created_at=clock())

        # Unfocused + past delay: normal interrupt in auto mode stays in-app only.
        bus.opened(auto_run, normal_req)
        clock.advance(20.0)
        bus.tick()
        bus.flush()
        assert [m["interruptId"] for m in app_ch.messages] == ["int_normal"]
        assert desk_ch.messages == []
        assert hook_ch.messages == []

        # personOnly interrupt DOES reach desktop and webhook in auto mode.
        bus.opened(auto_run, person_req)
        bus.flush()
        assert [m["interruptId"] for m in desk_ch.messages] == ["int_person"]
        assert [m["interruptId"] for m in hook_ch.messages] == ["int_person"]

        # done / failed / spend_cap reach desktop and webhook on root run in auto mode.
        bus.finished(auto_run, "spend_cap")
        bus.finished(auto_run, "done")
        auto_fail = _make_run(records, "r_auto_fail", mode="auto", error="boom")
        bus.finished(auto_fail, "failed")
        bus.flush()
        assert [m["event"] for m in desk_ch.messages] == ["interrupt", "spend_cap", "done", "failed"]
        assert [m["event"] for m in hook_ch.messages] == ["interrupt", "spend_cap", "done", "failed"]

        # Child run NEVER sends done or failed (to any channel), but spend_cap still notifies.
        child = _make_run(records, "r_auto:build:tower", mode="auto", parent_run_id="r_auto")
        app_before = len(app_ch.messages)
        desk_before = len(desk_ch.messages)
        hook_before = len(hook_ch.messages)
        bus.finished(child, "done")
        bus.finished(child, "failed")
        bus.flush()
        assert len(app_ch.messages) == app_before
        assert len(desk_ch.messages) == desk_before
        assert len(hook_ch.messages) == hook_before

        # Root policy update to "key" applies to child interrupts as well.
        records.update_run("r_auto", policy={"mode": "key", "stops": {}, "maxRework": 2, "spendCap": {}})
        child_req = _make_request(child["run_id"], "int_child_key", person_only=False, created_at=clock())
        bus.opened(child, child_req)
        bus.flush()
        assert desk_ch.messages[-1]["interruptId"] == "int_child_key"
        assert hook_ch.messages[-1]["interruptId"] == "int_child_key"
    finally:
        bus.stop()


def test_a_failed_run_tells_which_parts_failed_and_why(tmp_path: Path) -> None:
    records = Records(_make_store(tmp_path))
    desk = RecordingChannel("desktop_os")
    bus = HITLChannelBus(records, [desk], now=FakeClock(6000.0), delay_s=lambda: 10.0)
    try:
        run = _make_run(records, "r", mode="auto", error="parts are missing",
                        output={"failedParts": ["tower-2", "wall", "unit"]})

        def part(run_id, key, status, error=None, parent="r", **cols):
            records.create_run(run_id=run_id, workflow_id="model_3d.standard", workflow_version=1, domain="model_3d", graph="build",
                               child_key=key, title=key.title(), status=status, parent_run_id=parent, root_run_id="r",
                               policy={}, error=error, **cols)

        part("tower-1", "tower", "failed", "an earlier try")
        part("tower-2", "tower", "failed", "Blender crashed")
        part("wall", "wall", "completed")  # by a retry since
        part("roof", "roof", "failed", "a rework that nothing depended on")
        part("unit", "unit", "failed", "a part of it failed", output={"failedParts": ["hatch"]})
        part("hatch", "hatch", "failed", "no picture", parent="unit")
        assert failed_parts(records, "r") == [
            {"title": "Tower", "error": "Blender crashed"}, {"title": "Hatch", "error": "no picture"}]
        bus.finished(run, "failed")
        bus.flush()
        (message,) = desk.messages
        assert message["summary"].splitlines() == ["parts are missing", "Tower：Blender crashed", "Hatch：no picture"]
    finally:
        bus.stop()


def test_one_worker_per_channel_a_slow_channel_blocks_no_other_and_stop_drains(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(7000.0)
    caller_tid = threading.get_ident()
    gate = threading.Event()
    started = threading.Event()

    def block_first(_msg: dict[str, Any], attempt: int) -> None:
        if attempt == 1:
            started.set()
            gate.wait(timeout=5.0)

    hook_ch = RecordingChannel("webhook", on_send=block_first)
    desk_ch = RecordingChannel("desktop_os")
    bus = HITLChannelBus(records, [desk_ch, hook_ch], now=clock, delay_s=lambda: 30.0)
    r1 = _make_run(records, "r1", mode="key")
    r2 = _make_run(records, "r2", mode="key")
    bus.finished(r1, "done")
    assert started.wait(timeout=5.0)
    bus.finished(r2, "done")
    # The webhook hangs on its first message; the desktop gets both notices meanwhile.
    for _ in range(300):
        if len(desk_ch.messages) == 2:
            break
        threading.Event().wait(0.01)
    assert [m["runId"] for m in desk_ch.messages] == ["r1", "r2"]
    assert hook_ch.messages == []

    workers = dict(bus._workers)
    assert set(workers) == {"desktop_os", "webhook"}
    release_thread = threading.Thread(target=gate.set, daemon=True)
    release_thread.start()
    bus.stop()
    release_thread.join(timeout=5.0)
    assert not any(worker.is_alive() for worker in workers.values())
    assert [m["runId"] for m in hook_ch.messages] == ["r1", "r2"]
    for channel in (desk_ch, hook_ch):
        assert len(set(channel.thread_ids)) == 1 and channel.thread_ids[0] != caller_tid
    assert desk_ch.thread_ids[0] != hook_ch.thread_ids[0]

    bus2 = HITLChannelBus(records, [desk_ch], now=clock, delay_s=lambda: 30.0)
    bus2.start()
    timer_ref = bus2._timer_thread
    assert timer_ref is not None and timer_ref.is_alive()
    bus2.finished(_make_run(records, "r3", mode="key"), "done")
    bus2.flush()
    worker2 = bus2._workers["desktop_os"]
    bus2.stop()
    assert not timer_ref.is_alive() and not worker2.is_alive()


def test_desktop_resolved_drops_an_unfetched_notice_and_ids_rise_across_restarts() -> None:
    clock = FakeClock(10_000.0)
    desk = DesktopOSChannel(now=clock)
    desk.pending()
    desk.send({"event": "interrupt", "runId": "r", "interruptId": "i1"})
    assert desk.send({"event": "resolved", "runId": "r", "interruptId": "i1"}) is None
    assert desk.pending() == []
    first = desk.send({"event": "interrupt", "runId": "r", "interruptId": "i2"})
    assert [m["event"] for m in desk.pending()] == ["interrupt"]
    desk.send({"event": "resolved", "runId": "r", "interruptId": "i2"})
    assert [m["event"] for m in desk.pending(after=first)] == ["resolved"]
    clock.advance(1.0)
    restarted = DesktopOSChannel(now=clock)
    assert int(restarted.send({"event": "done", "runId": "r"})) > int(first)


# ----------------------------------------------------------------------
# Tokens: sha256-only DB storage, constant-time validation, webhook-only travel
# ----------------------------------------------------------------------


def test_tokens_hashed_in_db_checked_and_isolated_to_webhook(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(8000.0)

    t1 = issue_token("r1", "i1")
    t2 = issue_token("r1", "i1")
    assert t1 != t2
    assert len(t1) >= 40

    emitted_events: list[dict[str, Any]] = []
    app_ch = InAppChannel(emitted_events.append)
    desk_ch = DesktopOSChannel(enabled=True, now=clock)
    desk_ch.pending()  # mark desktop online
    hook_ch = RecordingChannel("webhook")

    bus = HITLChannelBus(records, [app_ch, desk_ch, hook_ch], now=clock, delay_s=lambda: 30.0)
    try:
        run = _make_run(records, "r_tok", mode="key")
        req = _make_request("r_tok", "int_tok", created_at=clock())
        with caplog.at_level(logging.DEBUG):
            bus.opened(run, req)
            bus.flush()

        # Webhook received the raw action token.
        assert len(hook_ch.messages) == 1
        raw_token = hook_ch.messages[0].get("actionToken")
        assert isinstance(raw_token, str) and len(raw_token) >= 40

        # In-app, desktop_os and logs NEVER receive the token.
        assert len(emitted_events) == 1
        assert "actionToken" not in emitted_events[0]
        assert raw_token not in json.dumps(emitted_events[0])

        desk_msgs = desk_ch.pending()
        assert len(desk_msgs) == 1
        assert "actionToken" not in desk_msgs[0]
        assert raw_token not in json.dumps(desk_msgs[0])
        assert raw_token not in caplog.text

        # Database stores ONLY sha256 hex digest, never the raw token on disk.
        rec = records.interrupt("int_tok")
        assert rec is not None
        assert rec["action_token_hash"] == hash_token(raw_token)
        assert rec["action_token_hash"] != raw_token
        assert raw_token not in json.dumps(rec["payload"])
        db_bytes = (store.root / "workflows.db").read_bytes()
        assert raw_token.encode("utf-8") not in db_bytes

        # Valid while pending and fresh.
        assert check_token(records, "int_tok", raw_token, max_age_s=60, now=clock) is True
        assert check_token(records, "int_tok", raw_token + "x", max_age_s=60, now=clock) is False
        assert check_token(records, "int_tok", "", max_age_s=60, now=clock) is False
        assert check_token(records, "missing_id", raw_token, max_age_s=60, now=clock) is False

        # Invalid when older than max_age_s.
        assert check_token(records, "int_tok", raw_token, max_age_s=60, now=clock() + 61) is False

        # Invalid once resolved.
        assert records.resolve_interrupt("int_tok", {"action": "approve"}, "webhook") is True
        assert check_token(records, "int_tok", raw_token, max_age_s=60, now=clock) is False

        # Invalid once cancelled.
        req2 = _make_request("r_tok", "int_tok2", created_at=clock())
        bus.opened(run, req2)
        bus.flush()
        raw_token2 = hook_ch.messages[1]["actionToken"]
        assert check_token(records, "int_tok2", raw_token2, max_age_s=60, now=clock) is True
        records.cancel_interrupts("r_tok")
        assert check_token(records, "int_tok2", raw_token2, max_age_s=60, now=clock) is False
    finally:
        bus.stop()


def test_restart_before_webhook_escalation_still_issues_working_token(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records1 = Records(store)
    records2 = Records(store)
    clock = FakeClock(9000.0)

    # Simulate runtime.py calling add_interrupt(req, None) before bus.opened while focused.
    run = _make_run(records1, "r_restart", mode="key")
    req = _make_request("r_restart", "int_restart", created_at=clock())
    records1.add_interrupt(req, None)

    app1 = RecordingChannel("in_app")
    hook1 = RecordingChannel("webhook")
    bus1 = HITLChannelBus(records1, [app1, hook1], now=clock, delay_s=lambda: 30.0)
    bus1.presence(True)
    bus1.opened(run, req)
    bus1.flush()
    bus1.stop()
    assert len(app1.messages) == 1
    assert hook1.messages == []

    # After restart, bus2 has no in-memory tokens; tick escalates and mints a working token.
    hook2 = RecordingChannel("webhook")
    bus2 = HITLChannelBus(records2, [hook2], now=clock, delay_s=lambda: 30.0)
    try:
        clock.advance(35.0)
        bus2.tick()
        bus2.flush()
        assert len(hook2.messages) == 1
        token = hook2.messages[0]["actionToken"]
        assert check_token(records2, "int_restart", token, now=clock) is True
    finally:
        bus2.stop()


def test_senders_racing_for_a_token_all_get_the_one_that_works(tmp_path: Path, monkeypatch) -> None:
    """The opening dispatch and an escalation sweep may ask for the token at once; every message must carry the live one."""
    from core_daemon.workflow.channels import base

    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(9000.0)
    _make_run(records, "r_race", mode="key")
    records.add_interrupt(_make_request("r_race", "int_race", created_at=clock()), None)
    bus = HITLChannelBus(records, [RecordingChannel("webhook")], now=clock, delay_s=lambda: 30.0)
    gate = threading.Barrier(8)
    real_issue = base.issue_token

    def slow_issue(run_id: str, interrupt_id: str) -> str:
        token = real_issue(run_id, interrupt_id)
        threading.Event().wait(0.02)
        return token

    monkeypatch.setattr(base, "issue_token", slow_issue)
    got: list[str] = []

    def ask() -> None:
        gate.wait()
        got.append(bus._token_for_webhook("r_race", "int_race"))

    try:
        threads = [threading.Thread(target=ask) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        assert len(got) == 8 and len(set(got)) == 1
        assert check_token(records, "int_race", got[0], now=clock) is True
    finally:
        bus.stop()


# ----------------------------------------------------------------------
# WebhookChannel: real http.server, independent HMAC, redirects, retries, paths
# ----------------------------------------------------------------------


def test_webhook_real_http_server_signature_and_include_paths() -> None:
    clock = FakeClock(1_734_470_123.0)
    sleeps: list[float] = []
    secret = "whsec_live_test_secret_987654"
    srv = _LocalWebhookServer()
    try:
        # 1. includePaths=False strips imagePath and nested local paths.
        wh = WebhookChannel(
            url=srv.url,
            secret=secret,
            enabled=True,
            include_paths=False,
            now=clock,
            sleep=sleeps.append,
        )
        assert wh.ready() is True
        msg = {
            "event": "interrupt",
            "runId": "r_wh",
            "interruptId": "int_wh",
            "domain": "model_3d",
            "title": "Review sheets",
            "summary": "Check 2 items",
            "actionToken": "tok_secret_value",
            "imagePath": "C:/private/local/top.png",
            "items": [
                {
                    "id": "tower",
                    "label": "Tower",
                    "imageUrl": "/workflow/runs/r_wh/files/tower.png",
                    "imagePath": "C:/private/local/tower.png",
                }
            ],
            "data": {"localPath": "C:/private/dir", "reason": "review"},
        }
        ext_id = wh.send(msg)
        assert ext_id == "srv_ok"
        assert sleeps == []
        assert len(srv.received) == 1

        req = srv.received[0]
        raw_body: bytes = req["body"]
        ts = req["headers"]["x-assetstudio-timestamp"]
        sig = req["headers"]["x-assetstudio-signature"]
        ev = req["headers"]["x-assetstudio-event"]
        assert ts == "1734470123"
        assert ev == "interrupt"

        # Verify signature independently with stdlib hmac over exact bytes sent.
        expected_hex = hmac.new(
            secret.encode("utf-8"),
            f"{ts}.".encode("utf-8") + raw_body,
            hashlib.sha256,
        ).hexdigest()
        assert sig == f"sha256={expected_hex}"
        assert verify(secret, ts, raw_body, sig, now=clock()) is True

        decoded = json.loads(raw_body.decode("utf-8"))
        assert decoded["actionToken"] == "tok_secret_value"
        assert "imagePath" not in decoded
        assert "imagePath" not in decoded["items"][0]
        assert decoded["items"][0]["imageUrl"] == "/workflow/runs/r_wh/files/tower.png"
        assert "localPath" not in decoded["data"]
        assert decoded["data"]["reason"] == "review"

        # 2. includePaths=True keeps imagePath and nested local paths.
        wh_paths = WebhookChannel(
            url=srv.url,
            secret=secret,
            enabled=True,
            include_paths=True,
            now=clock,
            sleep=sleeps.append,
        )
        wh_paths.send(msg)
        req2 = srv.received[1]
        decoded2 = json.loads(req2["body"].decode("utf-8"))
        assert decoded2["imagePath"] == "C:/private/local/top.png"
        assert decoded2["items"][0]["imagePath"] == "C:/private/local/tower.png"
        assert decoded2["data"]["localPath"] == "C:/private/dir"
        assert verify(
            secret,
            req2["headers"]["x-assetstudio-timestamp"],
            req2["body"],
            req2["headers"]["x-assetstudio-signature"],
            now=clock(),
        ) is True
    finally:
        srv.close()


def test_webhook_no_redirects_no_retry_on_4xx_retry_on_5xx_and_network_error() -> None:
    clock = FakeClock(1_734_471_000.0)

    # 1. Redirect (302) must NOT be followed and must NOT be retried.
    redirect_srv = _LocalWebhookServer(
        responses=[(302, {"Location": "/redirected-target"}, b"")]
    )
    try:
        sleeps: list[float] = []
        wh = WebhookChannel(url=redirect_srv.url, secret="sec", now=clock, sleep=sleeps.append)
        with pytest.raises(ChannelError) as exc_info:
            wh.send({"event": "test", "runId": "r1"})
        assert exc_info.value.retryable is False
        assert sleeps == []
        assert [r["path"] for r in redirect_srv.received] == ["/hook"]
    finally:
        redirect_srv.close()

    # 2. 4xx must NOT be retried.
    client_err_srv = _LocalWebhookServer(responses=[(400, {}, b"bad request")])
    try:
        sleeps = []
        wh = WebhookChannel(url=client_err_srv.url, secret="sec", now=clock, sleep=sleeps.append)
        with pytest.raises(ChannelError) as exc_info:
            wh.send({"event": "test", "runId": "r1"})
        assert exc_info.value.retryable is False
        assert sleeps == []
        assert len(client_err_srv.received) == 1
    finally:
        client_err_srv.close()

    # 3. 5xx retries up to 3 attempts with injected sleep, succeeding on attempt 3.
    flaky_srv = _LocalWebhookServer(
        responses=[
            (503, {}, b"overloaded"),
            (500, {}, b"error"),
            (200, {"X-Request-Id": "recovered_3"}, b"ok"),
        ]
    )
    try:
        sleeps = []
        wh = WebhookChannel(url=flaky_srv.url, secret="sec", now=clock, sleep=sleeps.append)
        ext_id = wh.send({"event": "done", "runId": "r1"})
        assert ext_id == "recovered_3"
        assert len(flaky_srv.received) == 3
        assert len(sleeps) == 2
        assert sleeps[0] > 0 and sleeps[1] >= sleeps[0]
    finally:
        flaky_srv.close()

    # 4. Persistent 5xx fails after 3 attempts with 2 sleeps.
    down_srv = _LocalWebhookServer(
        responses=[(502, {}, b""), (502, {}, b""), (502, {}, b"")]
    )
    try:
        sleeps = []
        wh = WebhookChannel(url=down_srv.url, secret="sec", now=clock, sleep=sleeps.append)
        with pytest.raises(ChannelError) as exc_info:
            wh.send({"event": "failed", "runId": "r1"})
        assert exc_info.value.retryable is False
        assert len(down_srv.received) == 3
        assert len(sleeps) == 2
    finally:
        down_srv.close()

    # 5. Network error (connection refused on an unused local port) retries 3 times with 2 sleeps.
    assert DEFAULT_TIMEOUT_S == 10.0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]
    sleeps = []
    wh_net = WebhookChannel(
        url=f"http://127.0.0.1:{unused_port}/hook",
        secret="sec",
        now=clock,
        sleep=sleeps.append,
        timeout_s=0.3,
    )
    with pytest.raises(ChannelError) as exc_info:
        wh_net.send({"event": "test", "runId": "r1"})
    assert exc_info.value.retryable is False
    assert len(sleeps) == 2


def test_webhook_verify_rejects_bad_inputs_without_raising() -> None:
    secret = "whsec_verify_test"
    now = 1_734_470_000.0
    ts = str(int(now))
    body = b'{"interruptId":"i1","action":"approve"}'
    good_sig = sign(secret, ts, body)

    assert verify(secret, ts, body, good_sig, now=now) is True
    assert verify(secret, ts, body.decode("utf-8"), good_sig, now=now) is True

    # Old timestamp (> 300s) and far-future timestamp (> 300s).
    old_ts = str(int(now - 301))
    assert verify(secret, old_ts, body, sign(secret, old_ts, body), now=now, window_s=300) is False
    future_ts = str(int(now + 301))
    assert verify(secret, future_ts, body, sign(secret, future_ts, body), now=now, window_s=300) is False

    # Changed body.
    assert verify(secret, ts, b'{"interruptId":"i1","action":"abort"}', good_sig, now=now) is False

    # Non-numeric / malformed timestamps.
    for bad_ts in ("not-a-number", "", "   ", "NaN", "inf", "-100", "1_000", None, True):
        assert verify(secret, bad_ts, body, good_sig, now=now) is False  # type: ignore[arg-type]

    # Missing / malformed / wrong signatures.
    for bad_sig in (None, "", "sha256=", "md5=" + good_sig[7:], good_sig[:-1] + "0"):
        assert verify(secret, ts, body, bad_sig, now=now) is False

    # Missing secret or body.
    assert verify("", ts, body, good_sig, now=now) is False
    assert verify(None, ts, body, good_sig, now=now) is False
    assert verify(secret, ts, None, good_sig, now=now) is False


# ----------------------------------------------------------------------
# DesktopOSChannel: bounded thread-safe queue, increasing IDs, ack, ready()
# ----------------------------------------------------------------------


def test_desktop_os_queue_bounds_concurrency_ack_and_ready_window() -> None:
    clock = FakeClock(10_000.0)
    enabled_flag = True
    acked: list[tuple[int, bool]] = []
    desk = DesktopOSChannel(
        enabled=lambda: enabled_flag,
        now=clock,
        on_ack=lambda item, clicked: acked.append((item["id"], clicked)),
    )

    # Not ready until Electron polls.
    assert desk.ready() is False
    assert desk.pending() == []
    assert desk.ready() is True

    # Ready stays True within 10s, expires at 10s.
    clock.advance(9.9)
    assert desk.ready() is True
    clock.advance(0.1)
    assert desk.ready() is False

    # Polling again makes it ready; disabling overrides poll freshness.
    desk.pending()
    assert desk.ready() is True
    enabled_flag = False
    assert desk.ready() is False
    enabled_flag = True
    assert desk.ready() is True

    # Concurrent sends across threads keep strictly increasing IDs and cap at 100 items.
    def producer(worker_idx: int) -> None:
        for j in range(30):
            desk.send({
                "event": "interrupt",
                "runId": f"r_{worker_idx}_{j}",
                "title": f"Item {worker_idx}-{j}",
                "actionToken": "must_never_leak",
            })

    threads = [threading.Thread(target=producer, args=(i,)) for i in range(5)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=5.0)

    items = desk.pending(after=0)
    assert len(items) == 100
    ids = [item["id"] for item in items]
    base = int(10_000.0 * 1000)
    assert ids == list(range(base + 51, base + 151))
    assert all("actionToken" not in item for item in items)

    # `pending(after=...)` returns only newer items.
    tail = desk.pending(after=base + 145)
    assert [item["id"] for item in tail] == [base + n for n in (146, 147, 148, 149, 150)]

    # `ack` removes the item and is idempotent.
    assert desk.ack(base + 148, clicked=True) is True
    assert desk.ack(base + 148, clicked=True) is False
    assert acked == [(base + 148, True)]
    assert [item["id"] for item in desk.pending(after=base + 145)] == [base + n for n in (146, 147, 149, 150)]


# ----------------------------------------------------------------------
# Settings: encryption on disk, masking, absent keeps, "" clears, URL 422
# ----------------------------------------------------------------------


def test_settings_secret_protection_keep_clear_and_url_validation(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records = Records(store)

    # Default values before any save.
    initial = settings.load_channels(records)
    assert initial == {
        "desktop": {"enabled": True, "delaySeconds": 30},
        "webhook": {"enabled": False, "url": "", "secretMasked": None, "includePaths": False},
    }

    # Refuses non-http(s) URLs with Problem 422.
    for bad_url in ("ftp://example.com/hook", "file:///etc/passwd", "javascript:alert(1)", "http://", "not-a-url"):
        with pytest.raises(Problem) as exc_info:
            settings.save_channels(store, records, {"webhook": {"enabled": True, "url": bad_url}})
        assert exc_info.value.status == 422

    # Refuses invalid delaySeconds with Problem 422.
    with pytest.raises(Problem) as exc_info:
        settings.save_channels(store, records, {"desktop": {"delaySeconds": -5}})
    assert exc_info.value.status == 422

    # Save valid settings with a secret.
    secret = "whsec_super_confidential_998877"
    saved = settings.save_channels(
        store,
        records,
        {
            "desktop": {"enabled": True, "delaySeconds": 45},
            "webhook": {
                "enabled": True,
                "url": "https://hooks.example.com/assetstudio",
                "secret": secret,
                "includePaths": True,
            },
        },
    )
    assert saved["desktop"] == {"enabled": True, "delaySeconds": 45}
    assert saved["webhook"]["enabled"] is True
    assert saved["webhook"]["url"] == "https://hooks.example.com/assetstudio"
    assert saved["webhook"]["includePaths"] is True
    assert saved["webhook"]["secretMasked"] is not None
    assert secret not in json.dumps(saved)
    assert "secret" not in saved["webhook"]

    # Secret never appears in load_channels() or in clear text anywhere on disk.
    loaded = settings.load_channels(records)
    assert loaded == saved
    assert secret not in json.dumps(loaded)
    for file_path in store.root.rglob("*"):
        if file_path.is_file():
            assert secret.encode("utf-8") not in file_path.read_bytes()

    # Decrypted secret is retrievable internally for signing/verification.
    assert settings.webhook_secret(records) == secret

    # Absent secret keeps the old secret.
    updated = settings.save_channels(
        store,
        records,
        {"webhook": {"includePaths": False}},
    )
    assert updated["webhook"]["includePaths"] is False
    assert updated["webhook"]["secretMasked"] == saved["webhook"]["secretMasked"]
    assert settings.webhook_secret(records) == secret

    # Empty string "" clears the secret.
    cleared = settings.save_channels(
        store,
        records,
        {"webhook": {"secret": ""}},
    )
    assert cleared["webhook"]["secretMasked"] is None
    assert settings.webhook_secret(records) is None


# ----------------------------------------------------------------------
# End-to-end integration: settings + bus + all 3 real channels + http.server
# ----------------------------------------------------------------------


def test_end_to_end_bus_with_settings_and_real_webhook_server(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    records = Records(store)
    clock = FakeClock(1_734_480_000.0)
    sleeps: list[float] = []
    secret = "whsec_e2e_secret_123456"
    srv = _LocalWebhookServer()
    try:
        settings.save_channels(
            store,
            records,
            {
                "desktop": {"enabled": True, "delaySeconds": 20},
                "webhook": {"enabled": True, "url": srv.url, "secret": secret, "includePaths": False},
            },
        )

        app_events: list[dict[str, Any]] = []
        app_ch = InAppChannel(app_events.append)
        desk_ch = DesktopOSChannel(enabled=lambda: settings.desktop_config(records)["enabled"], now=clock)
        desk_ch.pending()  # Electron online
        hook_ch = WebhookChannel(lambda: settings.webhook_config(records), now=clock, sleep=sleeps.append)

        bus = HITLChannelBus(
            records,
            [app_ch, desk_ch, hook_ch],
            now=clock,
            delay_s=lambda: settings.desktop_config(records)["delaySeconds"],
        )
        try:
            run = _make_run(records, "r_e2e", mode="key")
            req = _make_request(
                "r_e2e",
                "int_e2e",
                created_at=clock(),
                items=[{"id": "p1", "label": "Turret", "imagePath": "C:/local/turret.png"}],
            )
            bus.presence(True)
            bus.opened(run, req)
            bus.flush()

            assert len(app_events) == 1
            assert desk_ch.pending() == []
            assert srv.received == []

            # Escalates after configured 20s delay (Electron polls within the 10s window).
            clock.advance(20.0)
            bus.presence(True)
            assert desk_ch.pending() == []  # keep Electron online within 10s poll window
            bus.tick()
            bus.flush()

            desk_items = desk_ch.pending()
            assert len(desk_items) == 1
            assert "actionToken" not in desk_items[0]

            assert len(srv.received) == 1
            wh_req = srv.received[0]
            assert verify(
                settings.webhook_secret(records),
                wh_req["headers"]["x-assetstudio-timestamp"],
                wh_req["body"],
                wh_req["headers"]["x-assetstudio-signature"],
                now=clock(),
            ) is True
            wh_payload = json.loads(wh_req["body"].decode("utf-8"))
            assert "imagePath" not in wh_payload["items"][0]
            token = wh_payload["actionToken"]
            assert check_token(records, "int_e2e", token, now=clock) is True

            # Resolving invalidates the token immediately.
            assert records.resolve_interrupt("int_e2e", {"action": "approve"}, "webhook") is True
            bus.resolved(run, "int_e2e", "webhook")
            bus.flush()
            assert check_token(records, "int_e2e", token, now=clock) is False
        finally:
            bus.stop()
    finally:
        srv.close()
