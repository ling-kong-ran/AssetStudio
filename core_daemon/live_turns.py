"""The records of agent sessions a person follows: what they were asked, how they go on, how they ended.

A record is kept on disk with the session's folder, so a session that broke off can be tried again after a restart.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import agent_files, damaged_files, turn_work
from .i18n import tr
from .store import Problem, Store
from .workflow.types import Cancelled

_LOCK = threading.Lock()
_TURNS: dict[str, dict[str, Any]] = {}
_CANCELS: dict[str, threading.Event] = {}
_MAX_TURNS = 120
_MAX_PERSISTED_COMPLETED = 80
_MAX_EVENTS = 240
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _persist_locked(turn: dict[str, Any]) -> None:
    store_root = turn.get("_storeRoot")
    if not store_root:
        return
    tdir = Path(store_root) / "agent_turns" / turn["id"]
    serializable = {k: v for k, v in turn.items() if not k.startswith("_")}
    tmp = tdir / "turn.json.tmp"
    dst = tdir / "turn.json"
    text = json.dumps(serializable, ensure_ascii=False, indent=2)
    try:
        tdir.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, dst)
                break
            except PermissionError:   # Windows: a scanner or a reader holds the file for a moment
                if attempt == 3:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except OSError as exc:
        # The record on disk is a copy: the running turn, and what it has already made, must not end because of it.
        if not turn.get("_persistFailed"):
            turn["_persistFailed"] = True
            events = turn["events"]
            events.append({
                "seq": len(events) + 1, "ts": round(time.time(), 3), "kind": "status",
                "text": tr("会话记录没能写入磁盘（{exc}）。任务会继续，但重启应用后可能看不到这次会话。", exc=exc),
            })
    else:
        turn.pop("_persistFailed", None)


def _prune_persisted_completed(store: Store) -> None:
    root = agent_files.turns_root(store)
    completed: list[tuple[float, Path, str]] = []
    for sub in root.iterdir():
        if not sub.is_dir() or not agent_files.TURN_ID.fullmatch(sub.name):
            continue
        jp = sub / "turn.json"
        if not jp.is_file():
            continue
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("status") == "completed":
            completed.append((float(data.get("updatedAt") or data.get("startedAt") or 0.0), sub, sub.name))
    if len(completed) <= _MAX_PERSISTED_COMPLETED:
        return
    completed.sort(key=lambda item: item[0], reverse=True)
    for _ts, sub, tid in completed[_MAX_PERSISTED_COMPLETED:]:
        shutil.rmtree(sub, ignore_errors=True)
        with _LOCK:
            _TURNS.pop(tid, None)
        turn_work.forget(store, tid)


def _load_locked(store: Store, turn_id: str) -> dict[str, Any] | None:
    if not agent_files.TURN_ID.fullmatch(str(turn_id or "")):
        return None
    existing = _TURNS.get(turn_id)
    if existing is not None and existing.get("_storeRoot") in (None, str(store.root)):
        return existing
    jp = store.root / "agent_turns" / turn_id / "turn.json"
    if not jp.is_file():
        return None
    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Problem(500, tr("无法读取会话记录 {turn_id}：{exc}", turn_id=turn_id, exc=exc)) from exc
    if not isinstance(data, dict) or data.get("id") != turn_id:
        raise Problem(500, tr("会话记录格式无效：{turn_id}", turn_id=turn_id))
    data["_storeRoot"] = str(store.root)
    if data.get("workDir"):
        data["workDir"] = str(store.resolve(data["workDir"]))
    if data.get("status") == "running" and turn_id not in _CANCELS:
        now = round(time.time(), 3)
        msg = tr("服务重启导致本次执行中断，已保留上下文，可点击重试继续")
        data["status"] = "failed"
        data["finishedAt"] = data.get("updatedAt") or now
        data["updatedAt"] = now
        data["error"] = msg
        evs = list(data.get("events") or [])
        evs.append({"seq": len(evs) + 1, "ts": now, "kind": "error", "text": msg})
        data["events"] = evs[-_MAX_EVENTS:]
        _persist_locked(data)
    _TURNS[turn_id] = data
    return data


def _sync_locked(store: Store) -> list[dict[str, Any]]:
    """Every readable turn of the store; a damaged record is reported through damaged_files."""
    root = agent_files.turns_root(store)
    found: dict[str, dict[str, Any]] = {}
    for tid, t in list(_TURNS.items()):
        if t.get("_storeRoot") == str(store.root):
            found[tid] = t
    for sub in root.iterdir():
        if not sub.is_dir() or not agent_files.TURN_ID.fullmatch(sub.name):
            continue
        if sub.name in found:
            continue
        try:
            loaded = _load_locked(store, sub.name)
        except Problem as exc:
            damaged_files.skipped(store, sub / "turn.json", exc)
            continue
        if loaded is not None:
            found[sub.name] = loaded
    items = list(found.values())
    items.sort(key=lambda t: float(t.get("updatedAt") or t.get("startedAt") or 0.0), reverse=True)
    return items


# The kinds of `retrySpec` that can go on, and from which outcomes: the general assistant's turns, and those of a
# workflow step (its run is continued, so there is nothing to repeat once the step is done).
RETRYABLE = {"global_assistant": ("completed", "failed", "cancelled"), "workflow": ("failed", "cancelled")}


def create(
    prompt: str,
    *,
    store: Store | None = None,
    scope: str = "all",
    cli: str | None = None,
    label: str | None = None,
    meta: dict[str, Any] | None = None,
    retry_spec: dict[str, Any] | None = None,
    allocate_work_dir: bool = False,
    turn_id: str | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, Any], threading.Event]:
    """Register a live streaming Agent turn (persisted on disk when `store` is given). A workflow step gives its own
    `turn_id`, by which it finds the turn again, and the `cancel_event` of its run, so stopping either stops both."""
    turn_id = turn_id or f"turn_{uuid.uuid4().hex[:12]}"
    now = round(time.time(), 3)
    cancel_ev = cancel_event or threading.Event()
    work_dir_str: str | None = None
    if store is not None and allocate_work_dir:
        wdir = agent_files.turn_folder(store, turn_id) / "work"
        wdir.mkdir(parents=True, exist_ok=True)
        work_dir_str = str(wdir)
    turn: dict[str, Any] = {
        "id": turn_id,
        "status": "running",
        "scope": scope,
        "cli": cli or "",
        "label": label or cli or "Agent",
        "prompt": str(prompt or "").strip(),
        "meta": dict(meta or {}),
        "startedAt": now,
        "updatedAt": now,
        "finishedAt": None,
        "events": [],
        "reply": "",
        "toolLogs": [],
        "assetId": None,
        "createdNewAsset": False,
        "result": None,
        "error": None,
        "resumeId": None,
        "workDir": work_dir_str,
        "retrySpec": dict(retry_spec) if retry_spec else None,
        "retryCount": 0,
        "_storeRoot": str(store.root) if store is not None else None,
    }
    with _LOCK:
        while len(_TURNS) >= _MAX_TURNS:
            oldest = next((k for k, v in _TURNS.items() if v.get("status") != "running"), None)
            if oldest is None:
                break
            _TURNS.pop(oldest, None)
            _CANCELS.pop(oldest, None)
        _TURNS[turn_id] = turn
        _CANCELS[turn_id] = cancel_ev
        _persist_locked(turn)
    return _snapshot(turn), cancel_ev


def _snapshot(turn: dict[str, Any]) -> dict[str, Any]:
    now = time.time()
    end = turn.get("finishedAt") or now
    elapsed = max(0.0, round(float(end) - float(turn.get("startedAt") or now), 1))
    work_dir = turn.get("workDir")
    has_work = bool(work_dir and Path(str(work_dir)).is_dir())
    resume_id = turn.get("resumeId") or None
    return {
        "id": turn["id"],
        "status": turn["status"],
        "scope": turn["scope"],
        "cli": turn["cli"],
        "label": turn["label"],
        "prompt": turn["prompt"],
        "meta": dict(turn.get("meta") or {}),
        "startedAt": turn["startedAt"],
        "updatedAt": turn["updatedAt"],
        "finishedAt": turn["finishedAt"],
        "elapsedSec": elapsed,
        "events": [dict(e) for e in turn["events"]],
        "reply": turn["reply"],
        "toolLogs": [dict(x) for x in turn["toolLogs"]],
        "assetId": turn["assetId"],
        "createdNewAsset": bool(turn["createdNewAsset"]),
        "result": turn["result"],
        "error": turn["error"],
        "resumeId": resume_id,
        "hasContext": bool(resume_id or has_work),
        "canRetry": turn["status"] in RETRYABLE.get((turn.get("retrySpec") or {}).get("kind"), ()),
        "retryCount": int(turn.get("retryCount") or 0),
        "mediaCalls": list(turn.get("mediaCalls") or []),
    }


def append_event(
    turn_id: str,
    kind: str,
    text: str,
    *,
    tool: str | None = None,
    ok: bool | None = None,
    append: bool = False,
    reason: str = "",
) -> None:
    """Append or coalesce a live event into an active Agent turn. `reason`: why a tool failed, whole; `text` is one row."""
    clean_text = ANSI.sub("", str(text or "")).replace("\r", "")
    if not clean_text or (not append and not clean_text.strip()):
        return
    now = round(time.time(), 3)
    why = {"reason": reason} if reason else {}
    with _LOCK:
        turn = _TURNS.get(turn_id)
        if turn is None:
            return
        events: list[dict[str, Any]] = turn["events"]
        # Update an in-flight tool start row when the same tool completes
        if kind == "tool" and tool and ok is not None:
            for idx in range(len(events) - 1, -1, -1):
                prev = events[idx]
                if prev.get("kind") == "tool" and prev.get("tool") == tool and prev.get("ok") is None:
                    prev.update({"text": clean_text.strip()[:400], "ok": ok, "ts": now, **why})
                    turn["updatedAt"] = now
                    _persist_locked(turn)
                    return
        # Coalesce streaming text/thought deltas into the latest matching bubble
        if append and events and events[-1].get("kind") == kind and kind in ("message", "thought"):
            merged = events[-1]["text"] + clean_text
            events[-1]["text"] = merged[-6000:]
            events[-1]["ts"] = now
            turn["updatedAt"] = now
            return
        if not clean_text.strip():
            return
        # Deduplicate consecutive identical tool/status/message events
        trimmed = clean_text.strip()[:4000]
        if events and events[-1].get("kind") == kind and str(events[-1].get("text") or "").strip() == trimmed and events[-1].get("ok") == ok:
            return
        ev: dict[str, Any] = {
            "seq": len(events) + 1,
            "ts": now,
            "kind": kind,
            "text": trimmed,
            **why,
        }
        if tool:
            ev["tool"] = tool
        if ok is not None:
            ev["ok"] = ok
        events.append(ev)
        if len(events) > _MAX_EVENTS:
            del events[: len(events) - _MAX_EVENTS]
        turn["updatedAt"] = now
        if not append:
            _persist_locked(turn)


def note_media_call(turn_id: str, call: dict[str, Any], path: str | None = None) -> None:
    """Keep what a turn asked studio_media for, in the arguments of that tool, and the file that came of it. The session
    of a retry is a new one and knows of both only from here."""
    with _LOCK:
        turn = _TURNS.get(turn_id)
        if turn is not None:
            others = [row for row in turn.get("mediaCalls") or [] if row["call"] != call]
            turn["mediaCalls"] = [*others, {"call": call, "path": path}]
            _persist_locked(turn)


def work_folders() -> set[str]:
    """The folders of the turns in memory. Nobody else may clear them away."""
    with _LOCK:
        return {str(Path(t["workDir"]).resolve()) for t in _TURNS.values() if t.get("workDir")}


def set_cli(turn_id: str, cli: str, label: str) -> None:
    with _LOCK:
        turn = _TURNS.get(turn_id)
        if turn is not None:
            turn["cli"] = cli
            turn["label"] = label
            turn["updatedAt"] = round(time.time(), 3)
            _persist_locked(turn)


def set_resume_id(turn_id: str, resume_id: str) -> None:
    rid = str(resume_id or "").strip()
    if not rid:
        return
    with _LOCK:
        turn = _TURNS.get(turn_id)
        if turn is not None and turn.get("resumeId") != rid:
            turn["resumeId"] = rid
            turn["updatedAt"] = round(time.time(), 3)
            _persist_locked(turn)


def finish(
    turn_id: str,
    *,
    status: str,
    reply: str | None = None,
    tool_logs: list[dict[str, Any]] | None = None,
    asset_id: str | None = None,
    created_new_asset: bool = False,
    result: dict[str, Any] | None = None,
    error: str | None = None,
    cleanup_work_on_success: bool = True,
) -> dict[str, Any] | None:
    now = round(time.time(), 3)
    store_root_for_prune: Path | None = None
    broken_off: Path | None = None
    # A completed turn's scratch directory goes first, so nobody can see "completed" while its job files are
    # still on disk. The record keeps pointing at the directory until it is really gone.
    work_dir: Path | None = None
    if status == "completed" and cleanup_work_on_success:
        with _LOCK:
            known = _TURNS.get(turn_id)
            if known is None:
                return None
            work_dir = Path(str(known["workDir"])) if known.get("workDir") else None
        if work_dir is not None:
            agent_files.remove_work_dir(work_dir)
    with _LOCK:
        turn = _TURNS.get(turn_id)
        if turn is None:
            return None
        turn["status"] = status
        turn["updatedAt"] = now
        turn["finishedAt"] = now
        if reply is not None:
            turn["reply"] = reply
        if tool_logs is not None:
            turn["toolLogs"] = list(tool_logs)
        if asset_id is not None:
            turn["assetId"] = asset_id
        turn["createdNewAsset"] = bool(created_new_asset)
        if result is not None:
            turn["result"] = result
        if error is not None:
            turn["error"] = error
        _CANCELS.pop(turn_id, None)
        # Keep failed/cancelled context intact for restart recovery & retry; clean up work dir only on success
        if work_dir is not None and not work_dir.exists():
            turn["workDir"] = None
        if turn.get("_storeRoot"):
            root = Path(str(turn["_storeRoot"]))
            store_root_for_prune, broken_off = (root, None) if status == "completed" else (None, root)
        _persist_locked(turn)
        snap = _snapshot(turn)
    if store_root_for_prune is not None:
        try:
            _prune_persisted_completed(Store(store_root_for_prune))
        except Exception:
            pass
    if broken_off is not None:
        # What its tools have asked of the app window and nobody has taken yet is not wanted any more.
        store = Store(broken_off)
        for command in turn_work.of(store, turn_id, "command"):
            store.withdraw(command, "the session that asked for it is over")
    return snap


def get(turn_id: str, *, store: Store | None = None) -> dict[str, Any] | None:
    tid = str(turn_id or "").strip()
    with _LOCK:
        turn = _TURNS.get(tid)
        if turn is None and store is not None:
            turn = _load_locked(store, tid)
        return _snapshot(turn) if turn is not None else None


def list_turns(
    store: Store,
    *,
    scope: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    clean_scope = str(scope or "").strip().lower()
    cap = max(1, min(100, int(limit or 50)))
    with _LOCK:
        items = _sync_locked(store)
        if clean_scope and clean_scope != "any":
            items = [t for t in items if str(t.get("scope") or "").lower() == clean_scope]
        return [_snapshot(t) for t in items[:cap]]


def running(store: Store) -> list[dict[str, Any]]:
    """The turns that work in this store now, and those that belong to no store."""
    with _LOCK:
        return [_snapshot(t) for t in _TURNS.values()
                if t.get("status") == "running" and t.get("_storeRoot") in (None, str(store.root))]


def reopen(
    store: Store,
    turn_id: str,
    *,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, Any], dict[str, Any], threading.Event]:
    """Re-activate a failed or cancelled turn, preserving its `workDir` and `resumeId`."""
    tid = str(turn_id or "").strip()
    now = round(time.time(), 3)
    with _LOCK:
        turn = _load_locked(store, tid)
        if turn is None:
            raise Problem(404, tr("未找到该 Agent 会话记录"))
        if turn.get("status") == "running":
            raise Problem(409, tr("该 Agent 会话正在运行中，请先停止或等待完成"))
        spec = turn.get("retrySpec")
        if not isinstance(spec, dict):
            raise Problem(422, tr("该历史会话缺少可重试参数，请重新发送指令"))
        cancel_ev = cancel_event or threading.Event()
        turn["status"] = "running"
        turn["error"] = None
        turn["finishedAt"] = None
        turn["startedAt"] = now
        turn["updatedAt"] = now
        turn["retryCount"] = int(turn.get("retryCount") or 0) + 1
        has_ctx = bool(turn.get("resumeId") or (turn.get("workDir") and Path(str(turn["workDir"])).is_dir()))
        note = tr("已恢复上次上下文，开始第 {n} 次重试…", n=turn["retryCount"]) if has_ctx else tr("开始第 {n} 次重试…", n=turn["retryCount"])
        evs = list(turn.get("events") or [])
        evs.append({"seq": len(evs) + 1, "ts": now, "kind": "status", "text": note})
        turn["events"] = evs[-_MAX_EVENTS:]
        _CANCELS[tid] = cancel_ev
        _persist_locked(turn)
        raw_ctx = {
            "id": tid,
            "scope": turn["scope"],
            "cli": turn.get("cli") or None,
            "workDir": turn.get("workDir"),
            "resumeId": turn.get("resumeId"),
            "retrySpec": dict(spec),
        }
        return _snapshot(turn), raw_ctx, cancel_ev


def cancel(turn_id: str, *, store: Store | None = None) -> dict[str, Any] | None:
    tid = str(turn_id or "").strip()
    with _LOCK:
        ev = _CANCELS.get(tid)
        turn = _TURNS.get(tid)
        if turn is None and store is not None:
            turn = _load_locked(store, tid)
        if turn is None:
            return None
        if ev is not None:
            ev.set()
        if turn["status"] == "running":
            turn["status"] = "cancelled"
            turn["updatedAt"] = round(time.time(), 3)
            turn["finishedAt"] = turn["updatedAt"]
            turn["error"] = tr("已手动停止本次 Agent 执行")
            turn["events"].append({
                "seq": len(turn["events"]) + 1,
                "ts": turn["updatedAt"],
                "kind": "status",
                "text": tr("已手动停止本次 Agent 执行"),
            })
            _persist_locked(turn)
        return _snapshot(turn)


def delete(store: Store, turn_id: str) -> bool:
    """Permanently delete a turn's history record and any preserved work context."""
    tid = str(turn_id or "").strip()
    tdir = agent_files.turn_folder(store, tid)
    with _LOCK:
        ev = _CANCELS.pop(tid, None)
        if ev is not None:
            ev.set()
        removed = _TURNS.pop(tid, None) is not None
    if tdir.exists():
        shutil.rmtree(tdir, ignore_errors=True)
        removed = True
    turn_work.forget(store, tid)
    return removed


def clear_completed(store: Store) -> int:
    """Delete all completed turn records for `store`, keeping failed/cancelled/running records intact."""
    removed = 0
    with _LOCK:
        items = _sync_locked(store)
        completed_ids = [t["id"] for t in items if t.get("status") == "completed"]
        for tid in completed_ids:
            _TURNS.pop(tid, None)
            _CANCELS.pop(tid, None)
    for tid in completed_ids:
        tdir = store.root / "agent_turns" / tid
        if tdir.exists():
            shutil.rmtree(tdir, ignore_errors=True)
        turn_work.forget(store, tid)
        removed += 1
    return removed


def carry_out(turn_id: str, cancel_ev: threading.Event, work: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run `work` as the body of a live turn and close the turn's record with its outcome. A failure or a stop is raised again."""
    try:
        res = work()
    except BaseException as exc:
        stopped = cancel_ev.is_set() or isinstance(exc, Cancelled) or (isinstance(exc, Problem) and exc.code == "TURN_CANCELLED")
        text = str(exc) or (tr("任务已取消") if stopped else tr("Agent 执行异常"))
        append_event(turn_id, "status" if stopped else "error", text)
        finish(turn_id, status="cancelled" if stopped else "failed", error=text, cleanup_work_on_success=False)
        raise
    finish(
        turn_id, status="completed", reply=res["reply"], tool_logs=res.get("toolLogs") or [],
        asset_id=res.get("assetId"), created_new_asset=bool(res.get("createdNewAsset")), result=res,
    )
    return res
