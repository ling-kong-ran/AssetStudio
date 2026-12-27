"""Notification channels of a workflow: the bus, the in-app, desktop and webhook channels, and their settings."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import socket
import threading
from contextlib import closing
from types import SimpleNamespace
from typing import Any

import pytest

from workflow_fixture import WebhookReceiver, wait_for
from core_daemon.store import Problem
from core_daemon.workflow.channels import base, settings
from core_daemon.workflow.channels.base import ChannelError, HITLChannelBus, check_token, failed_parts, hash_token, issue_token
from core_daemon.workflow.channels.desktop_os import DesktopOSChannel
from core_daemon.workflow.channels.in_app import InAppChannel
from core_daemon.workflow.channels.webhook import DEFAULT_TIMEOUT_S, WebhookChannel, sign, verify
from core_daemon.workflow.records import Records


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class RecordingChannel:
    def __init__(self, channel_id: str, *, fail_times: int = 0, error: str = "channel failed", on_send: Any = None) -> None:
        self.id = channel_id
        self.fail_times = fail_times
        self.error = error
        self.on_send = on_send
        self.messages: list[dict[str, Any]] = []
        self.thread_ids: list[int] = []
        self.attempts = 0

    def ready(self) -> bool:
        return True

    def send(self, message: dict[str, Any]) -> str | None:
        self.attempts += 1
        attempt = self.attempts
        self.thread_ids.append(threading.get_ident())
        if self.on_send:
            self.on_send(message, attempt)
        if attempt <= self.fail_times:
            raise ChannelError(self.error)
        self.messages.append(dict(message))
        return f"ext_{self.id}_{len(self.messages)}"

    def got(self, field: str = "event") -> list[Any]:
        return [message[field] for message in self.messages]


def three() -> list[RecordingChannel]:
    return [RecordingChannel(name) for name in ("in_app", "desktop_os", "webhook")]


@pytest.fixture
def hub(tmp_path):
    """The store and records of one app, a clock, and `bus(...)` for buses that are stopped after the test."""
    root = tmp_path / "studio"
    root.mkdir()
    store = SimpleNamespace(root=root)
    records, clock, buses = Records(store), FakeClock(), []

    def bus(*channels, records=records):
        buses.append(HITLChannelBus(records, list(channels), now=clock, delay_s=lambda: 30.0))
        return buses[-1]

    def run(run_id: str = "r1", mode: str = "key", parent: str | None = None, **columns: Any):
        return records.create_run(**{
            "run_id": run_id, "workflow_id": "model_3d.standard", "workflow_version": 1, "domain": "model_3d", "title": "Ice Fortress",
            "status": "waiting_human", "current_node": "blueprint", "parent_run_id": parent, "root_run_id": parent or run_id,
            "policy": {"mode": mode, "stops": {}, "maxRework": 2, "spendCap": {}}, **columns})

    def request(interrupt_id: str, run_id: str = "r1", **extra: Any):
        return {
            "interruptId": interrupt_id, "runId": run_id, "domain": "model_3d", "nodeId": "blueprint",
            "kind": "gallery_review", "title": "Review blueprint", "summary": "Please check the 4 component sheets",
            "items": [], "assetId": None, "options": [{"action": "approve", "label": "Approve", "style": "primary"}],
            "expiresAt": None, "createdAt": clock(), **extra}

    yield SimpleNamespace(store=store, records=records, clock=clock, bus=bus, run=run, request=request)
    for made in buses:
        made.stop()


def sweep(bus: HITLChannelBus) -> None:
    bus.tick()
    bus.flush()


def dispatches(records: Records) -> dict[tuple[str, str], dict[str, Any]]:
    with closing(records.connect()) as db:
        rows = db.execute("SELECT * FROM channel_dispatches ORDER BY rowid ASC").fetchall()
    return {(row["channel"], row["event"]): dict(row) for row in rows}


# ---------------------------------------------------------------- the bus


def test_a_focused_window_delays_the_outer_channels_and_nothing_is_sent_twice(hub):
    app, desktop, webhook = three()
    bus = hub.bus(app, desktop, webhook)
    bus.presence(True)
    bus.opened(hub.run(), hub.request("i1"))
    bus.flush()
    assert app.got() == ["interrupt"] and desktop.messages == webhook.messages == []

    # The heartbeat keeps the window in front until 1 s before the delay ends.
    for seconds in [4.0] * 7 + [1.0]:
        hub.clock.advance(seconds)
        bus.presence(True)
        sweep(bus)
        assert desktop.messages == webhook.messages == []
    hub.clock.advance(1.0)
    bus.presence(True)
    sweep(bus)
    assert len(desktop.messages) == len(webhook.messages) == 1
    hub.clock.advance(10.0)
    sweep(bus)
    assert len(desktop.messages) == len(webhook.messages) == 1


def test_a_window_leaves_the_front_5_seconds_after_its_heartbeat_or_at_once_when_it_says_so(hub):
    _, desktop, _ = three()
    bus = hub.bus(desktop)
    run = hub.run()
    bus.presence(True)
    bus.opened(run, hub.request("i1"))
    hub.clock.advance(4.9)
    assert bus.is_focused()
    sweep(bus)
    assert desktop.messages == []
    hub.clock.advance(0.1)
    assert not bus.is_focused()
    sweep(bus)
    assert desktop.got("interruptId") == ["i1"]

    bus.presence(True)
    bus.opened(run, hub.request("i2"))
    bus.flush()
    assert bus.is_focused() and len(desktop.messages) == 1
    bus.presence(False)
    assert not bus.is_focused()
    sweep(bus)
    assert desktop.got("interruptId") == ["i1", "i2"]


def test_a_question_settled_before_the_delay_never_reaches_the_outer_channels(hub):
    app, desktop, webhook = three()
    bus = hub.bus(app, desktop, webhook)
    run = hub.run(mode="every")
    bus.presence(True)
    bus.opened(run, hub.request("answered"))
    hub.clock.advance(3.0)
    assert hub.records.resolve_interrupt("answered", {"action": "approve"}, "in_app") is True
    bus.resolved(run, "answered", "in_app")
    bus.flush()
    assert app.got() == ["interrupt", "resolved"]
    bus.presence(True)
    bus.opened(run, hub.request("cancelled"))
    bus.flush()
    hub.records.cancel_interrupts("r1")

    hub.clock.advance(60.0)
    sweep(bus)
    assert desktop.got() == ["resolved"] and webhook.messages == []


def test_a_dispatch_is_claimed_before_it_is_sent_and_a_second_bus_sends_nothing(hub):
    claimed = []

    def look(message, attempt):
        claimed.append(dispatches(hub.records).get(("desktop_os", message["event"]), {}).get("status"))

    first = [RecordingChannel("in_app"), RecordingChannel("desktop_os", on_send=look), RecordingChannel("webhook")]
    second = three()
    bus, other = hub.bus(*first), hub.bus(*second, records=Records(hub.store))
    run, request = hub.run(), hub.request("i1")
    for one in (bus, other):
        one.opened(run, request)
        sweep(one)
    for one in (bus, other):
        one.finished(run, "done")
        one.flush()
    assert claimed == ["pending", "pending"]
    assert [channel.got() for channel in first] == [["interrupt", "done"]] * 3
    assert [channel.got() for channel in second] == [[]] * 3


def test_a_failed_send_is_recorded_and_tried_three_times_in_all(hub):
    app = RecordingChannel("in_app")
    flaky = RecordingChannel("desktop_os", fail_times=2)
    broken = RecordingChannel("webhook", fail_times=99, error="upstream unavailable")
    bus = hub.bus(app, flaky, broken)
    bus.opened(hub.run(), hub.request("i1"))
    bus.flush()
    assert (len(app.messages), flaky.attempts, broken.attempts) == (1, 1, 1)
    rows = dispatches(hub.records)
    assert rows["webhook", "interrupt"]["status"] == rows["desktop_os", "interrupt"]["status"] == "failed"
    assert "upstream unavailable" in rows["webhook", "interrupt"]["error"]

    for _ in range(8):
        hub.clock.advance(1.0)
        sweep(bus)
    assert (len(app.messages), flaky.attempts, broken.attempts, len(flaky.messages)) == (1, 3, 3, 1)
    rows = dispatches(hub.records)
    assert rows["webhook", "interrupt"]["status"] == "failed"
    sent = rows["desktop_os", "interrupt"]
    assert (sent["status"], sent["error"], sent["external_msg_id"]) == ("sent", None, "ext_desktop_os_1")


def test_an_unattended_run_and_its_children_only_notify_outside_when_a_person_is_needed(hub):
    app, desktop, webhook = three()
    bus = hub.bus(app, desktop, webhook)
    run = hub.run("auto", "auto")
    bus.opened(run, hub.request("normal", "auto"))
    hub.clock.advance(40.0)
    sweep(bus)
    assert app.got("interruptId") == ["normal"] and desktop.messages == webhook.messages == []

    bus.opened(run, hub.request("person", "auto", personOnly=True))
    bus.finished(run, "spend_cap")
    bus.finished(run, "done")
    bus.finished(hub.run("auto_fail", "auto", error="boom"), "failed")
    child = hub.run("auto:build:tower", "auto", parent="auto")
    bus.finished(child, "done")
    bus.finished(child, "failed")
    bus.flush()
    for outer in (desktop, webhook):
        assert outer.got() == ["interrupt", "spend_cap", "done", "failed"], outer.id
        assert outer.messages[0]["interruptId"] == "person" and outer.messages[-1]["runId"] == "auto_fail"
    assert len(app.messages) == 5

    # A new policy of the main run also counts for its children.
    hub.records.update_run("auto", policy={"mode": "key", "stops": {}, "maxRework": 2, "spendCap": {}})
    bus.opened(child, hub.request("child", child["run_id"]))
    bus.flush()
    assert desktop.messages[-1]["interruptId"] == webhook.messages[-1]["interruptId"] == "child"


def test_a_failed_run_tells_which_parts_failed_and_why(hub):
    desktop = RecordingChannel("desktop_os")
    bus = hub.bus(desktop)
    run = hub.run("r", "auto", error="parts are missing", output={"failedParts": ["tower-2", "wall", "unit"]})

    def part(run_id, key, status, error=None, parent="r", **columns):
        hub.run(run_id, "auto", parent, root_run_id="r", graph="build", child_key=key, title=key.title(), status=status,
                error=error, **columns)

    part("tower-1", "tower", "failed", "an earlier try")
    part("tower-2", "tower", "failed", "Blender crashed")
    part("wall", "wall", "completed")  # by a retry since
    part("roof", "roof", "failed", "a rework that nothing depended on")
    part("unit", "unit", "failed", "a part of it failed", output={"failedParts": ["hatch"]})
    part("hatch", "hatch", "failed", "no picture", parent="unit")
    assert failed_parts(hub.records, "r") == [
        {"title": "Tower", "error": "Blender crashed"}, {"title": "Hatch", "error": "no picture"}]
    bus.finished(run, "failed")
    bus.flush()
    (message,) = desktop.messages
    assert message["summary"].splitlines() == ["parts are missing", "Tower：Blender crashed", "Hatch：no picture"]


def test_one_worker_per_channel_a_slow_channel_blocks_no_other_and_stop_drains(hub):
    gate, started = threading.Event(), threading.Event()

    def block_first(message, attempt):
        if attempt == 1:
            started.set()
            gate.wait(timeout=5.0)

    webhook, desktop = RecordingChannel("webhook", on_send=block_first), RecordingChannel("desktop_os")
    bus = hub.bus(desktop, webhook)
    bus.start()
    timer = bus._timer_thread
    assert timer is not None and timer.is_alive()
    bus.finished(hub.run("r1"), "done")
    assert started.wait(timeout=5.0)
    bus.finished(hub.run("r2"), "done")
    # The webhook hangs on its first message; the desktop gets both notices meanwhile.
    wait_for(lambda: len(desktop.messages) == 2, 5)
    assert desktop.got("runId") == ["r1", "r2"] and webhook.messages == []

    workers = dict(bus._workers)
    assert set(workers) == {"desktop_os", "webhook"}
    threading.Timer(0.05, gate.set).start()
    bus.stop()
    assert not timer.is_alive() and not any(worker.is_alive() for worker in workers.values())
    assert webhook.got("runId") == ["r1", "r2"]
    assert [len(set(channel.thread_ids)) for channel in (desktop, webhook)] == [1, 1]
    assert len({threading.get_ident(), desktop.thread_ids[0], webhook.thread_ids[0]}) == 3


# ---------------------------------------------------------------- tokens


def test_the_action_token_reaches_only_the_webhook_and_is_stored_as_a_hash(hub, caplog):
    assert issue_token("r1", "i1") != issue_token("r1", "i1")
    in_app: list[dict[str, Any]] = []
    desktop, webhook = DesktopOSChannel(enabled=True, now=hub.clock), RecordingChannel("webhook")
    desktop.pending()  # a poll marks the desktop as there
    bus = hub.bus(InAppChannel(in_app.append), desktop, webhook)
    run = hub.run()
    with caplog.at_level(logging.DEBUG):
        bus.opened(run, hub.request("i1"))
        bus.flush()
    token = webhook.messages[0]["actionToken"]
    assert len(token) >= 40
    shown = desktop.pending()
    assert len(in_app) == len(shown) == 1
    assert token not in json.dumps([in_app, shown]) and "actionToken" not in {*in_app[0], *shown[0]}
    assert token not in caplog.text

    record = hub.records.interrupt("i1")
    assert record["action_token_hash"] == hash_token(token) != token
    assert token.encode() not in (hub.store.root / "workflows.db").read_bytes()

    def good(interrupt, given, now=hub.clock):
        return check_token(hub.records, interrupt, given, max_age_s=60, now=now)

    assert good("i1", token) is True
    assert not any((good("i1", token + "x"), good("i1", ""), good("missing", token), good("i1", token, hub.clock() + 61)))
    assert hub.records.resolve_interrupt("i1", {"action": "approve"}, "webhook") is True
    assert good("i1", token) is False
    bus.opened(run, hub.request("i2"))
    bus.flush()
    second = webhook.messages[1]["actionToken"]
    assert good("i2", second) is True
    hub.records.cancel_interrupts("r1")
    assert good("i2", second) is False


def test_restart_before_webhook_escalation_still_issues_a_working_token(hub):
    run, request = hub.run(), hub.request("i1")
    hub.records.add_interrupt(request, None)  # as the runtime does before it tells the bus
    app, _, webhook = three()
    bus = hub.bus(app, webhook)
    bus.presence(True)
    bus.opened(run, request)
    bus.stop()
    assert len(app.messages) == 1 and webhook.messages == []

    records = Records(hub.store)
    after = RecordingChannel("webhook")
    restarted = hub.bus(after, records=records)
    hub.clock.advance(35.0)
    sweep(restarted)
    assert len(after.messages) == 1
    assert check_token(records, "i1", after.messages[0]["actionToken"], now=hub.clock) is True


def test_senders_racing_for_a_token_all_get_the_one_that_works(hub, monkeypatch):
    """The opening dispatch and an escalation sweep may ask for the token at once; every message must carry the live one."""
    hub.run()
    hub.records.add_interrupt(hub.request("i1"), None)
    bus = hub.bus(RecordingChannel("webhook"))
    gate, got = threading.Barrier(8), []

    def slow_issue(run_id, interrupt_id):
        token = issue_token(run_id, interrupt_id)
        threading.Event().wait(0.02)
        return token

    def ask():
        gate.wait()
        got.append(bus._token_for_webhook("r1", "i1"))

    monkeypatch.setattr(base, "issue_token", slow_issue)
    threads = [threading.Thread(target=ask) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert len(got) == 8 and len(set(got)) == 1
    assert check_token(hub.records, "i1", got[0], now=hub.clock) is True


# ---------------------------------------------------------------- webhook


@pytest.fixture
def receiver():
    server = WebhookReceiver()
    yield server
    server.close()


@pytest.mark.parametrize("include_paths", [False, True])
def test_a_webhook_is_signed_over_its_exact_bytes_and_leaves_out_local_paths(receiver, include_paths):
    clock, sleeps, secret = FakeClock(1_734_470_123.0), [], "whsec_live_test_secret_987654"
    channel = WebhookChannel(url=receiver.url, secret=secret, enabled=True, include_paths=include_paths, now=clock,
                             sleep=sleeps.append)
    assert channel.ready() is True
    image = "/workflow/runs/r1/files/tower.png"
    assert channel.send({
        "event": "interrupt", "runId": "r1", "interruptId": "i1", "actionToken": "tok_secret_value",
        "imagePath": "C:/private/local/top.png",
        "items": [{"id": "tower", "imageUrl": image, "imagePath": "C:/private/local/tower.png"}],
        "data": {"localPath": "C:/private/dir", "reason": "review"},
    }) == "srv_ok"
    assert sleeps == []
    request, = receiver.received
    raw, headers = request["body"], request["headers"]
    assert headers["x-assetstudio-timestamp"] == "1734470123" and headers["x-assetstudio-event"] == "interrupt"
    expected = hmac.new(secret.encode(), b"1734470123." + raw, hashlib.sha256).hexdigest()
    assert headers["x-assetstudio-signature"] == f"sha256={expected}"
    assert verify(secret, "1734470123", raw, f"sha256={expected}", now=clock()) is True

    sent = json.loads(raw)
    assert sent["actionToken"] == "tok_secret_value"
    assert sent["items"][0]["imageUrl"] == image and sent["data"]["reason"] == "review"
    paths = (sent.get("imagePath"), sent["items"][0].get("imagePath"), sent["data"].get("localPath"))
    assert paths == (("C:/private/local/top.png", "C:/private/local/tower.png", "C:/private/dir") if include_paths
                     else (None, None, None))


@pytest.mark.parametrize("answers, tries, external_id", [
    pytest.param([(302, {"Location": "/redirected-target"})], 1, None, id="a-redirect-is-not-followed"),
    pytest.param([(400, {})], 1, None, id="a-refusal-is-final"),
    pytest.param([(503, {}), (500, {}), (200, {"X-Request-Id": "recovered_3"})], 3, "recovered_3", id="server-errors-are-retried"),
    pytest.param([(502, {})] * 3, 3, None, id="three-server-errors-are-the-end"),
])
def test_only_server_errors_are_sent_again(receiver, answers, tries, external_id):
    receiver.answers, sleeps = list(answers), []
    channel = WebhookChannel(url=receiver.url, secret="sec", now=FakeClock(), sleep=sleeps.append)
    message = {"event": "test", "runId": "r1"}
    if external_id:
        assert channel.send(message) == external_id
    else:
        with pytest.raises(ChannelError) as failed:
            channel.send(message)
        assert failed.value.retryable is False
    assert [r["path"] for r in receiver.received] == ["/hook"] * tries
    assert len(sleeps) == tries - 1 and sleeps == sorted(sleeps) and all(s > 0 for s in sleeps)


def test_an_unreachable_webhook_is_tried_three_times():
    assert DEFAULT_TIMEOUT_S == 10.0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]
    sleeps = []
    channel = WebhookChannel(url=f"http://127.0.0.1:{unused_port}/hook", secret="sec", sleep=sleeps.append, timeout_s=0.3)
    with pytest.raises(ChannelError) as failed:
        channel.send({"event": "test", "runId": "r1"})
    assert failed.value.retryable is False and len(sleeps) == 2


def test_webhook_verify_rejects_bad_inputs_without_raising():
    secret, now = "whsec_verify_test", 1_734_470_000.0
    ts, body = str(int(now)), b'{"interruptId":"i1","action":"approve"}'
    good = sign(secret, ts, body)
    assert verify(secret, ts, body, good, now=now) is True
    assert verify(secret, ts, body.decode(), good, now=now) is True
    for other in (str(int(now - 301)), str(int(now + 301))):
        assert verify(secret, other, body, sign(secret, other, body), now=now, window_s=300) is False, other
    for bad_ts in ("not-a-number", "", "   ", "NaN", "inf", "-100", "1_000", None, True):
        assert verify(secret, bad_ts, body, good, now=now) is False, bad_ts
    for bad_signature in (None, "", "sha256=", "md5=" + good[7:], good[:-1] + "0"):
        assert verify(secret, ts, body, bad_signature, now=now) is False, bad_signature
    for bad_secret in ("", None):
        assert verify(bad_secret, ts, body, good, now=now) is False, bad_secret
    for bad_body in (b'{"interruptId":"i1","action":"abort"}', None):
        assert verify(secret, ts, bad_body, good, now=now) is False, bad_body


# ---------------------------------------------------------------- desktop


def test_desktop_resolved_drops_an_unfetched_notice_and_ids_rise_across_restarts():
    clock = FakeClock()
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


def test_the_desktop_counts_as_there_for_10_seconds_after_a_poll_unless_it_is_off():
    clock, enabled = FakeClock(), [True]
    desk = DesktopOSChannel(enabled=lambda: enabled[0], now=clock)
    assert desk.ready() is False
    assert desk.pending() == []
    clock.advance(9.9)
    assert desk.ready() is True
    clock.advance(0.1)
    assert desk.ready() is False
    desk.pending()
    enabled[0] = False
    assert desk.ready() is False
    enabled[0] = True
    assert desk.ready() is True


def test_the_desktop_queue_keeps_the_newest_100_in_order_and_each_is_acknowledged_once():
    acked: list[tuple[int, bool]] = []
    desk = DesktopOSChannel(now=FakeClock(10_000.0), on_ack=lambda item, clicked: acked.append((item["id"], clicked)))

    def producer(worker):
        for j in range(30):
            desk.send({"event": "interrupt", "runId": f"r_{worker}_{j}", "actionToken": "must_never_leak"})

    threads = [threading.Thread(target=producer, args=(i,)) for i in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
    items = desk.pending(after=0)
    start = 10_000 * 1000
    assert [item["id"] for item in items] == list(range(start + 51, start + 151))
    assert all("actionToken" not in item for item in items)
    assert [item["id"] - start for item in desk.pending(after=start + 145)] == [146, 147, 148, 149, 150]
    assert desk.ack(start + 148, clicked=True) is True
    assert desk.ack(start + 148, clicked=True) is False
    assert acked == [(start + 148, True)]
    assert [item["id"] - start for item in desk.pending(after=start + 145)] == [146, 147, 149, 150]


# ---------------------------------------------------------------- settings


def test_the_webhook_secret_is_encrypted_kept_when_absent_and_cleared_when_empty(hub):
    records, secret = hub.records, "whsec_super_confidential_998877"
    assert settings.load_channels(records) == {
        "desktop": {"enabled": True, "delaySeconds": 30},
        "webhook": {"enabled": False, "url": "", "secretMasked": None, "includePaths": False},
    }
    saved = settings.save_channels(hub.store, records, {"webhook": {
        "enabled": True, "url": "https://hooks.example.com/assetstudio", "secret": secret, "includePaths": True}})
    assert settings.load_channels(records) == saved
    for file in hub.store.root.rglob("*"):
        assert not file.is_file() or secret.encode() not in file.read_bytes(), file.name
    assert settings.webhook_secret(records) == secret

    updated = settings.save_channels(hub.store, records, {"webhook": {"includePaths": False}})["webhook"]
    assert updated == {**saved["webhook"], "includePaths": False}
    assert settings.webhook_secret(records) == secret
    cleared = settings.save_channels(hub.store, records, {"webhook": {"secret": ""}})
    assert cleared["webhook"]["secretMasked"] is None and settings.webhook_secret(records) is None


def test_bad_channel_settings_are_refused(hub, subtests):
    for body in ({"desktop": {"delaySeconds": -5}}, *({"webhook": {"enabled": True, "url": url}} for url in (
            "ftp://example.com/hook", "file:///etc/passwd", "javascript:alert(1)", "http://", "not-a-url"))):
        with subtests.test(body), pytest.raises(Problem) as refused:
            settings.save_channels(hub.store, hub.records, body)
        assert refused.value.status == 422
