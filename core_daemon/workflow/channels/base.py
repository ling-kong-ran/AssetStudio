"""Notification channel protocol, one-time action tokens and the HITL escalation bus.

Design notes:
- Every channel has its own worker thread and FIFO queue: a slow webhook delays neither the run nor the
  notices of the other channels.
- Every `(interrupt_or_run_id, channel, event)` delivery is claimed in SQLite (`add_dispatch`)
  BEFORE invoking `channel.send`, guaranteeing at-most-once delivery even across multiple bus
  instances sharing the same database.
- Action tokens are generated as 32 random urlsafe bytes; only their SHA-256 hex digest is
  persisted, and the raw token is attached exclusively to outbound webhook interrupt messages.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import logging
import queue
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from ...i18n import tr, use_locale
from ..types import ChannelMessage

logger = logging.getLogger(__name__)

PRESENCE_TTL_S = 5.0
DEFAULT_DELAY_S = 30.0
MAX_DISPATCH_ATTEMPTS = 3
DEFAULT_TOKEN_MAX_AGE_S = 86400.0


class ChannelError(Exception):
    """Raised by a NotificationChannel when delivering a message fails."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@runtime_checkable
class NotificationChannel(Protocol):
    id: str  # "in_app" | "desktop_os" | "webhook"

    def ready(self) -> bool: ...

    def send(self, message: ChannelMessage) -> str | None: ...


def failed_parts(records: Any, run_id: str) -> list[dict[str, str]]:
    """The parts that made a run fail, each with its reason. The error of the run itself only names them. One that failed
    for parts of its own is replaced by those."""
    found: list[dict[str, str]] = []
    for part in ((records.run(run_id) or {}).get("output") or {}).get("failedParts") or []:
        child = records.run(part)
        if child and child["status"] == "failed":
            found += failed_parts(records, child["run_id"]) or [
                {"title": str(child["title"] or child["child_key"]), "error": str(child.get("error") or "")}]
    return found


def issue_token(run_id: str, interrupt_id: str) -> str:
    """Generate a random 32-byte urlsafe action token for one interrupt."""
    _ = (run_id, interrupt_id)
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    """Return the hex SHA-256 digest stored in `workflow_interrupts.action_token_hash`."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def check_token(
    records: Any,
    interrupt_id: str,
    token: str | None,
    max_age_s: float = DEFAULT_TOKEN_MAX_AGE_S,
    *,
    run_id: str | None = None,
    now: float | Callable[[], float] | None = None,
) -> bool:
    """Verify an interrupt action token in constant time; valid only while the interrupt is pending and fresh."""
    if not isinstance(interrupt_id, str) or not interrupt_id:
        return False
    if not isinstance(token, str) or not token:
        return False
    record = records.interrupt(interrupt_id)
    if record is None or record.get("status") != "pending":
        return False
    if run_id is not None and record.get("run_id") != run_id:
        return False
    stored_hash = record.get("action_token_hash")
    if not isinstance(stored_hash, str) or not stored_hash:
        return False
    created_at = record.get("created_at")
    if created_at is None:
        return False
    current = now() if callable(now) else (float(now) if now is not None else time.time())
    if current - float(created_at) > float(max_age_s):
        return False
    payload = record.get("payload")
    if isinstance(payload, Mapping):
        expires_at = payload.get("expiresAt")
        if expires_at is not None and current > float(expires_at):
            return False
    return hmac.compare_digest(stored_hash, hash_token(token))


@dataclass
class _PendingEntry:
    run: dict[str, Any]
    request: dict[str, Any]
    opened_at: float


@dataclass
class _FailedEntry:
    dispatch_id: str
    dispatch_key: str
    channel: NotificationChannel
    event: str
    run: dict[str, Any]
    request: dict[str, Any] | None
    interrupt_id: str | None
    source_channel: str | None
    attempts: int = 1
    in_flight: bool = False


@dataclass
class _DispatchTask:
    dispatch_key: str
    channel: NotificationChannel
    event: str
    run: dict[str, Any]
    request: dict[str, Any] | None = None
    interrupt_id: str | None = None
    source_channel: str | None = None
    retry_entry: _FailedEntry | None = None


@dataclass
class _Fence:
    event: threading.Event


_STOP = object()


class HITLChannelBus:
    """Routes workflow approval requests and completion notices across in-app, desktop and webhook channels."""

    def __init__(
        self,
        records: Any,
        channels: Sequence[NotificationChannel],
        *,
        now: Callable[[], float] = time.time,
        delay_s: Callable[[], float] | float | None = None,
        tick_interval_s: float = 1.0,
    ) -> None:
        self.records = records
        self._channels: list[NotificationChannel] = list(channels)
        self._channels_by_id: dict[str, NotificationChannel] = {ch.id: ch for ch in self._channels}
        self._now: Callable[[], float] = now
        self._delay_s = delay_s
        self._tick_interval_s = max(0.05, float(tick_interval_s))

        self._lock = threading.RLock()
        self._last_focused_at: float | None = None
        self._pending: dict[str, _PendingEntry] = {}
        self._resolved_ids: set[str] = set()
        self._tokens: dict[str, str] = {}
        self._failed: dict[tuple[str, str, str], _FailedEntry] = {}
        self._in_flight: set[tuple[str, str, str]] = set()
        self._settled: set[tuple[str, str, str]] = set()

        self._queues: dict[str, queue.Queue[Any]] = {ch.id: queue.Queue() for ch in self._channels}
        self._workers: dict[str, threading.Thread] = {}
        self._timer_thread: threading.Thread | None = None
        self._timer_stop = threading.Event()
        self._stopped = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _ensure_worker(self, channel_id: str) -> None:
        with self._lock:
            worker = self._workers.get(channel_id)
            if self._stopped or (worker is not None and worker.is_alive()):
                return
            worker = threading.Thread(
                target=self._worker_loop, args=(self._queues[channel_id],), name=f"workflow-channel-{channel_id}",
                daemon=True,
            )
            self._workers[channel_id] = worker
            worker.start()

    def start(self) -> None:
        """Start the periodic escalation timer; the senders start with their first message."""
        with self._lock:
            self._stopped = False
            self._timer_stop.clear()
            if self._timer_thread is None or not self._timer_thread.is_alive():
                self._timer_thread = threading.Thread(
                    target=self._timer_loop,
                    name="workflow-channel-ticker",
                    daemon=True,
                )
                self._timer_thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Stop the timer, drain all queued sends, and join the threads."""
        self._timer_stop.set()
        with self._lock:
            self._stopped = True
            timer = self._timer_thread
            workers = dict(self._workers)
        if timer is not None and timer.is_alive():
            timer.join(timeout=timeout)
        alive = {cid: worker for cid, worker in workers.items() if worker.is_alive()}
        for channel_id in alive:
            self._queues[channel_id].put(_STOP)
        for worker in alive.values():
            worker.join(timeout=timeout)

    def flush(self, timeout: float = 10.0) -> None:
        """Block until every send enqueued before this call has completed."""
        with self._lock:
            alive = [cid for cid, worker in self._workers.items() if worker.is_alive()]
        fences = []
        for channel_id in alive:
            fence = _Fence(threading.Event())
            self._queues[channel_id].put(fence)
            fences.append(fence)
        for fence in fences:
            fence.event.wait(timeout=timeout)

    def _timer_loop(self) -> None:
        while not self._timer_stop.wait(self._tick_interval_s):
            try:
                self.tick()
            except Exception:
                logger.exception("HITLChannelBus tick failed")

    def _worker_loop(self, tasks: queue.Queue[Any]) -> None:
        while True:
            item = tasks.get()
            try:
                if item is _STOP:
                    return
                if isinstance(item, _Fence):
                    item.event.set()
                    continue
                if isinstance(item, _DispatchTask):
                    self._execute_task(item)
            except Exception:
                logger.exception("HITLChannelBus worker crashed on task")
            finally:
                tasks.task_done()

    # ------------------------------------------------------------------
    # Presence & policy helpers
    # ------------------------------------------------------------------

    def presence(self, focused: bool) -> None:
        """Record app window focus state or heartbeat."""
        with self._lock:
            self._last_focused_at = self._now() if focused else None

    def is_focused(self) -> bool:
        """Whether a focused=True heartbeat arrived within the last 5 seconds."""
        with self._lock:
            last = self._last_focused_at
        if last is None:
            return False
        return (self._now() - last) < PRESENCE_TTL_S

    def _delay(self) -> float:
        if self._delay_s is None:
            return DEFAULT_DELAY_S
        value = self._delay_s() if callable(self._delay_s) else self._delay_s
        return max(0.0, float(value))

    def _is_unattended(self, run: Mapping[str, Any]) -> bool:
        root_id = run.get("root_run_id")
        if root_id and root_id != run.get("run_id"):
            root = self.records.run(str(root_id))
            if root and isinstance(root.get("policy"), Mapping):
                return root["policy"].get("mode") == "auto"
        policy = run.get("policy")
        return isinstance(policy, Mapping) and policy.get("mode") == "auto"

    def _allows_outer_interrupt(self, run: Mapping[str, Any], request: Mapping[str, Any]) -> bool:
        if self._is_unattended(run):
            return bool(request.get("personOnly"))
        return True

    # ------------------------------------------------------------------
    # Public events
    # ------------------------------------------------------------------

    def opened(self, run: Mapping[str, Any], request: Mapping[str, Any]) -> None:
        """Announce that a workflow run stopped for human input."""
        now = self._now()
        run_copy = dict(run)
        req_copy = copy.deepcopy(dict(request))
        req_copy.pop("actionToken", None)
        interrupt_id = str(req_copy["interruptId"])
        run_id = str(req_copy["runId"])
        req_copy.setdefault("runId", run_id)
        req_copy.setdefault("domain", str(run_copy.get("domain") or ""))
        req_copy.setdefault("createdAt", now)

        if not self._ensure_interrupt_record(run_id, interrupt_id, req_copy):
            return

        with self._lock:
            self._resolved_ids.discard(interrupt_id)
            self._pending[interrupt_id] = _PendingEntry(run=run_copy, request=req_copy, opened_at=now)

        # In-app always fires at once regardless of focus or unattended mode.
        in_app = self._channels_by_id.get("in_app")
        if in_app is not None and in_app.ready():
            self._enqueue(_DispatchTask(interrupt_id, in_app, "interrupt", run_copy, req_copy, interrupt_id))

        # Outer channels fire immediately only if allowed and window is not focused (or delay is 0).
        if self._allows_outer_interrupt(run_copy, req_copy) and (not self.is_focused() or self._delay() <= 0):
            for ch in self._channels:
                if ch.id == "in_app" or not ch.ready():
                    continue
                self._enqueue(_DispatchTask(interrupt_id, ch, "interrupt", run_copy, req_copy, interrupt_id))

    def resolved(self, run: Mapping[str, Any], interrupt_id: str, channel: str) -> None:
        """Mark an interrupt resolved, cancel its escalation, and tell the app and the desktop (which closes its notice)."""
        run_copy = dict(run)
        with self._lock:
            self._resolved_ids.add(interrupt_id)
            entry = self._pending.pop(interrupt_id, None)
            self._tokens.pop(interrupt_id, None)
            for key in [k for k in self._failed if k[0] == interrupt_id and k[2] == "interrupt"]:
                self._failed.pop(key, None)

        req = entry.request if entry is not None else None
        for channel_id in ("in_app", "desktop_os"):
            target = self._channels_by_id.get(channel_id)
            if target is not None and target.ready():
                self._enqueue(
                    _DispatchTask(interrupt_id, target, "resolved", run_copy, req, interrupt_id, source_channel=channel)
                )

    def finished(self, run: Mapping[str, Any], event: str) -> None:
        """Notify channels of a terminal/cap event: 'done', 'failed' or 'spend_cap'."""
        if run.get("parent_run_id") and event in ("done", "failed"):
            return
        run_copy = dict(run)
        run_id = str(run_copy["run_id"])
        for ch in self._channels:
            if not ch.ready():
                continue
            self._enqueue(_DispatchTask(run_id, ch, event, run_copy))

    def tick(self) -> None:
        """Run one escalation and retry pass (called periodically by the timer thread or directly in tests)."""
        now = self._now()
        focused = self.is_focused()
        delay = self._delay()

        self._tick_retries()

        # Combine in-memory pending interrupts with persisted pending interrupts (covers restarts).
        candidates: dict[str, tuple[dict[str, Any], dict[str, Any], float]] = {}
        db_pending: dict[str, dict[str, Any]] = {}
        for rec in self.records.pending_interrupts():
            db_pending[str(rec["interrupt_id"])] = rec

        with self._lock:
            mem_pending = dict(self._pending)
            resolved_ids = set(self._resolved_ids)

        for iid, entry in mem_pending.items():
            if iid in resolved_ids:
                continue
            rec = db_pending.get(iid)
            if rec is None:
                # Re-check DB directly: if resolved or cancelled outside the bus, drop from pending.
                latest = self.records.interrupt(iid)
                if latest is not None and latest.get("status") != "pending":
                    with self._lock:
                        self._pending.pop(iid, None)
                        self._tokens.pop(iid, None)
                    continue
            fresh_run = self.records.run(str(entry.run["run_id"])) or entry.run
            candidates[iid] = (fresh_run, entry.request, entry.opened_at)

        for iid, rec in db_pending.items():
            if iid in candidates or iid in resolved_ids:
                continue
            run = self.records.run(str(rec["run_id"]))
            if run is None:
                continue
            payload = rec.get("payload")
            if not isinstance(payload, Mapping):
                continue
            candidates[iid] = (run, dict(payload), float(rec["created_at"]))

        for iid, (run, request, opened_at) in candidates.items():
            if not self._allows_outer_interrupt(run, request):
                continue
            if focused and (now - opened_at) < delay:
                continue
            for ch in self._channels:
                if ch.id == "in_app" or not ch.ready():
                    continue
                key = (iid, ch.id, "interrupt")
                with self._lock:
                    if key in self._settled or key in self._failed or key in self._in_flight:
                        continue
                self._enqueue(_DispatchTask(iid, ch, "interrupt", run, request, iid))

    # ------------------------------------------------------------------
    # Internal dispatch, retry and token handling
    # ------------------------------------------------------------------

    def _ensure_interrupt_record(self, run_id: str, interrupt_id: str, request: dict[str, Any]) -> bool:
        """Ensure the interrupt row exists and has an action token hash if still pending."""
        existing = self.records.interrupt(interrupt_id)
        if existing is None:
            token = issue_token(run_id, interrupt_id)
            if self.records.add_interrupt(request, hash_token(token)):
                with self._lock:
                    self._tokens[interrupt_id] = token
                return True
            existing = self.records.interrupt(interrupt_id)
        if existing is None or existing.get("status") != "pending":
            return False
        if not existing.get("action_token_hash"):
            with self._lock:
                if interrupt_id in self._tokens:
                    return True
                token = issue_token(run_id, interrupt_id)
                with self.records.write() as db:
                    cur = db.execute(
                        "UPDATE workflow_interrupts SET action_token_hash=? "
                        "WHERE interrupt_id=? AND status='pending' AND action_token_hash IS NULL",
                        (hash_token(token), interrupt_id),
                    )
                if cur.rowcount == 1:
                    self._tokens[interrupt_id] = token
        return True

    def _token_for_webhook(self, run_id: str, interrupt_id: str) -> str:
        # Minting replaces the stored hash, so it is done under the lock: two senders racing (the opening dispatch
        # and an escalation sweep) would otherwise each mint, and the message sent first would carry a dead token.
        with self._lock:
            token = self._tokens.get(interrupt_id)
            if token is not None:
                return token
            # After a restart the raw token is gone: mint a fresh one and replace the hash.
            token = issue_token(run_id, interrupt_id)
            with self.records.write() as db:
                db.execute(
                    "UPDATE workflow_interrupts SET action_token_hash=? WHERE interrupt_id=? AND status='pending'",
                    (hash_token(token), interrupt_id),
                )
            self._tokens[interrupt_id] = token
            return token

    def _enqueue(self, task: _DispatchTask) -> None:
        key = (task.dispatch_key, task.channel.id, task.event)
        with self._lock:
            if self._stopped:
                return
            if task.retry_entry is None:
                if key in self._in_flight:
                    return
                self._in_flight.add(key)
        self._ensure_worker(task.channel.id)
        self._queues[task.channel.id].put(task)

    def _tick_retries(self) -> None:
        to_retry: list[_FailedEntry] = []
        with self._lock:
            for key, entry in list(self._failed.items()):
                if entry.in_flight or entry.attempts >= MAX_DISPATCH_ATTEMPTS:
                    continue
                if entry.event == "interrupt" and entry.interrupt_id in self._resolved_ids:
                    self._failed.pop(key, None)
                    continue
                to_retry.append(entry)

        for entry in to_retry:
            if entry.event == "interrupt" and entry.interrupt_id is not None:
                rec = self.records.interrupt(entry.interrupt_id)
                if rec is not None and rec.get("status") != "pending":
                    with self._lock:
                        self._failed.pop((entry.dispatch_key, entry.channel.id, entry.event), None)
                    continue
            if not entry.channel.ready():
                continue
            with self._lock:
                if entry.in_flight or entry.attempts >= MAX_DISPATCH_ATTEMPTS:
                    continue
                entry.in_flight = True
            self._enqueue(
                _DispatchTask(
                    entry.dispatch_key,
                    entry.channel,
                    entry.event,
                    entry.run,
                    entry.request,
                    entry.interrupt_id,
                    entry.source_channel,
                    retry_entry=entry,
                )
            )

    def _execute_task(self, task: _DispatchTask) -> None:
        key = (task.dispatch_key, task.channel.id, task.event)
        try:
            self._run_dispatch(task, key)
        finally:
            if task.retry_entry is None:
                with self._lock:
                    self._in_flight.discard(key)

    def _run_dispatch(self, task: _DispatchTask, key: tuple[str, str, str]) -> None:
        if task.event == "interrupt" and task.channel.id != "in_app" and task.interrupt_id is not None:
            with self._lock:
                if task.interrupt_id in self._resolved_ids:
                    if task.retry_entry is not None:
                        self._failed.pop(key, None)
                    return
            rec = self.records.interrupt(task.interrupt_id)
            if rec is not None and rec.get("status") != "pending":
                with self._lock:
                    self._pending.pop(task.interrupt_id, None)
                    self._tokens.pop(task.interrupt_id, None)
                    self._failed.pop(key, None)
                return

        if not task.channel.ready():
            if task.retry_entry is not None:
                with self._lock:
                    task.retry_entry.in_flight = False
            return

        if task.retry_entry is not None:
            dispatch_id = task.retry_entry.dispatch_id
            attempt_no = task.retry_entry.attempts + 1
        else:
            dispatch_id = self.records.add_dispatch(task.dispatch_key, task.channel.id, task.event)
            if dispatch_id is None:
                with self._lock:
                    if key not in self._failed:
                        self._settled.add(key)
                return
            attempt_no = 1

        try:
            with use_locale(task.run.get("locale")):
                message = self._build_message(task)
            external_id = task.channel.send(message)
        except Exception as exc:
            error_text = str(exc).strip() or type(exc).__name__
            retryable = exc.retryable if isinstance(exc, ChannelError) else True
            logger.warning(
                "Channel %s failed for %s (%s) on attempt %d: %s",
                task.channel.id,
                task.dispatch_key,
                task.event,
                attempt_no,
                error_text,
            )
            self.records.finish_dispatch(dispatch_id, "failed", error=error_text[:500])
            with self._lock:
                if retryable and attempt_no < MAX_DISPATCH_ATTEMPTS:
                    if task.retry_entry is not None:
                        task.retry_entry.attempts = attempt_no
                        task.retry_entry.in_flight = False
                    else:
                        self._failed[key] = _FailedEntry(
                            dispatch_id=dispatch_id,
                            dispatch_key=task.dispatch_key,
                            channel=task.channel,
                            event=task.event,
                            run=task.run,
                            request=task.request,
                            interrupt_id=task.interrupt_id,
                            source_channel=task.source_channel,
                            attempts=attempt_no,
                            in_flight=False,
                        )
                else:
                    self._failed.pop(key, None)
                    self._settled.add(key)
            return

        self.records.finish_dispatch(dispatch_id, "sent", external_id=external_id, error=None)
        with self._lock:
            self._failed.pop(key, None)
            self._settled.add(key)

    def _build_message(self, task: _DispatchTask) -> ChannelMessage:
        run = task.run
        run_id = str(run["run_id"])
        domain = str(run.get("domain") or "")
        link = f"/workflow/runs/{run_id}"
        now = self._now()

        if task.event == "interrupt":
            req = task.request or {}
            interrupt_id = task.interrupt_id or str(req.get("interruptId") or "")
            msg: dict[str, Any] = {
                "event": "interrupt",
                "runId": run_id,
                "interruptId": interrupt_id,
                "domain": str(req.get("domain") or domain),
                "nodeId": req.get("nodeId") or run.get("current_node"),
                "title": str(req.get("title") or run.get("title") or ""),
                "summary": "\n".join(str(text) for text in (req.get("problem"), req.get("summary")) if text),
                "link": link,
                "createdAt": float(req.get("createdAt") or now),
            }
            if req.get("items") is not None:
                msg["items"] = copy.deepcopy(req["items"])
            if req.get("options") is not None:
                msg["options"] = copy.deepcopy(req["options"])
            if req.get("kind") is not None:
                msg["kind"] = req["kind"]
            if req.get("personOnly"):
                msg["personOnly"] = True
            if isinstance(req.get("data"), Mapping):
                msg["data"] = copy.deepcopy(dict(req["data"]))
            # The action token travels ONLY in the outbound webhook message.
            if task.channel.id == "webhook" and interrupt_id:
                msg["actionToken"] = self._token_for_webhook(run_id, interrupt_id)
            return msg  # type: ignore[return-value]

        if task.event == "resolved":
            req = task.request or {}
            msg = {
                "event": "resolved",
                "runId": run_id,
                "interruptId": task.interrupt_id,
                "domain": domain,
                "nodeId": req.get("nodeId") or run.get("current_node"),
                "title": str(req.get("title") or run.get("title") or ""),
                "summary": "",
                "link": link,
                "createdAt": now,
            }
            if task.source_channel:
                msg["sourceChannel"] = task.source_channel
            return msg  # type: ignore[return-value]

        run_title = str(run.get("title") or run_id)
        if task.event == "done":
            title = tr("已完成：{title}", title=run_title)
            output = run.get("output")
            digest = output.get("digest") if isinstance(output, Mapping) else None
            summary = str(digest.get("summary") or "") if isinstance(digest, Mapping) else ""
            if not summary:
                summary = tr("工作流运行已完成")
        elif task.event == "failed":
            title = tr("运行失败：{title}", title=run_title)
            parts = [f"{part['title']}：{part['error'][:200]}" for part in failed_parts(self.records, run_id)]
            summary = "\n".join([str(run.get("error") or tr("工作流执行出错")), *parts[:4], *(["…"] if len(parts) > 4 else [])])
        elif task.event == "spend_cap":
            title = tr("已达到花费上限：{title}", title=run_title)
            summary = tr("已达到设定的花费上限，等待确认")
        else:
            title = run_title
            summary = ""

        return {
            "event": task.event,
            "runId": run_id,
            "interruptId": None,
            "domain": domain,
            "nodeId": run.get("current_node"),
            "title": title,
            "summary": summary,
            "link": link,
            "createdAt": now,
        }
