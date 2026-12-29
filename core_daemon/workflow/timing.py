"""Elapsed time of a tree, measured on one clock even when many children or sessions run together."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from math import isfinite
from typing import Any, Iterable

from ..i18n import tr
from ..store import Problem

# Names of measured operations. Each can overlap with other operations or with another of its kind.
_MEASURED = ("agent", "channel", "tool", "renderQueue", "render", "blender", "retry", "backoff")


def loops(graphs, events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Count a return only when an observed transition closes a path in this exact run.

    A resumed wait may emit many starts. Only a completed node followed by the first
    start of a declared successor can close a loop. Erase that cycle before continuing
    so its forward path isn't counted again. Keep nested cycles and parallel runs apart.
    """
    specs = {name: {node.id: node for node in graph.nodes} for name, graph in graphs.items()}
    paths: dict[str, list[str]] = defaultdict(list)
    ended: dict[str, str] = {}
    counts: Counter = Counter()
    for event in events:
        owner, graph, target = event["run_id"], event["graph"], event["node_id"]
        nodes = specs.get(graph, {})
        path = paths[owner]
        if target not in nodes:
            path.clear()
            ended.pop(owner, None)
        elif event["kind"] == "node_done":
            ended[owner] = target
            path.append(target)
        elif event["kind"] == "node_start" and (source := ended.pop(owner, None)):
            node = nodes[source]
            if target != node.next and target not in node.routes:
                path.clear()  # a manual jump, not a declared transition
            elif target in path:
                counts[graph, source, target] += 1
                del path[path.index(target):]
    return [{"graph": graph, "from": a, "to": b, "fromLabel": specs[graph][a].label,
             "toLabel": specs[graph][b].label, "count": count}
            for (graph, a, b), count in counts.most_common()]


def branch(runs: Iterable[Any], run_id: str) -> list[Any]:
    """A component and its descendants, by stored parent links. Never infer ancestry from IDs."""
    children = defaultdict(list)
    records = {}
    for row in runs:
        records[row["run_id"]] = row
        children[row["parent_run_id"]].append(row["run_id"])
    selected = []
    pending = [run_id]
    while pending:
        key = pending.pop()
        if (found := records.pop(key, None)) is not None:
            selected.append(found)
            pending.extend(children[key])
    return selected


def report(root: str, runs: Iterable[Any], events: Iterable[Any], now: float) -> dict[str, Any]:
    """The mutually exclusive clock answers what was holding up the tree. The other clocks measure occupancy,
    not CPU time or provider inference. In-flight calls are unknown until their end event arrives."""
    records = {run["run_id"]: run for run in runs}
    if root not in records:
        raise Problem(404, tr("找不到这个工作流运行"), code="WORKFLOW_RUN_NOT_FOUND")
    start = records[root]["created_at"]
    finished = records[root]["finished_at"]
    end = max(start, finished if finished is not None else now)
    timeline = list(events)
    result = _period(records, timeline, start, end)
    # Only an explicit return in the selected run starts a new clock. Child retries and
    # automatic correction loops are real work and must stay in the measured interval.
    since = next((event["ts"] for event in reversed(timeline)
                  if event["kind"] == "rollback" and event["run_id"] == root), None)
    if since is not None and start <= since <= end:
        result["sinceRollback"] = _period(records, timeline, since, end)
    return result


def _steps(totals):
    """A completed step may reuse evidence, start several agents, or call a channel directly."""
    from . import registry

    labels = {}
    result = []
    for (workflow, graph, node), counts in totals.items():
        if workflow not in labels:
            spec = registry.find(workflow)
            labels[workflow] = {(name, item.id): item.label for name, branch in spec.graphs.items()
                                for item in branch.nodes} if spec else {}
        result.append({"workflow": workflow, "graph": graph, "node": node,
                       "label": labels[workflow].get((graph, node), node), "done": counts["node_done"],
                       "agent": counts["agent"], "channel": counts["channel"]})
    return sorted(result, key=lambda row: -(row["agent"] + row["channel"]))


def _period(records, events, start, end):
    """Replay status and in-flight tool boundaries, clipping every duration to the selected window."""
    marks: list[tuple[float, str, int]] = []
    counts: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    steps = defaultdict(Counter)
    pending: dict[tuple[str, str], deque[float]] = defaultdict(deque)
    states: dict[str, tuple[str, float]] = {k: ("queued", v["created_at"]) for k, v in records.items()}
    unmatched = 0

    def interval(name: str, a: float, b: float) -> None:
        if a < b and a < end and b > start:
            marks.append((max(a, start), name, 1))
            marks.append((min(b, end), name, -1))

    def change(owner: str, status: str, ts: float) -> None:
        nonlocal unmatched
        previous, at = states[owner]
        if previous == status:
            return
        if previous in ("running", "waiting_human", "queued"):
            interval(previous, at, ts)
        if previous == "running":
            for key in [key for key in pending if key[0] == owner]:
                count = len(pending.pop(key))
                if ts >= start:
                    unmatched += count
        states[owner] = status, ts

    for event in events:
        owner, ts = event["run_id"], event["ts"]
        if owner not in states or event["kind"] == "rollback":
            continue
        if event["kind"] == "run_status":
            change(owner, event["status"], ts)
            continue
        if start <= ts <= end and event["kind"] in ("node_done", "activity") and "node_id" in event.keys():
            record = records[owner]
            kind = "node_done" if event["kind"] == "node_done" else event["activity"]
            if event["node_id"] and kind in ("node_done", "agent", "channel"):
                steps[record["workflow_id"], record["graph"], event["node_id"]][kind] += 1
        if event["kind"] == "node_done":
            continue
        if event["kind"] == "tool":
            # Some clients send only completions. They have no measurable duration.
            key = (owner, event["name"])
            if event["ok"] is None:
                pending[key].append(ts)
                continue
            began = pending[key].popleft() if pending.get(key) else None
            if ts < start:
                continue
            seconds = event["seconds"]
            # Start and end messages can arrive in the same buffered read. Use a structured duration when supplied.
            if seconds is not None and isinstance(seconds, (int, float)) and isfinite(seconds) and seconds >= 0:
                began = max(states[owner][1], ts - seconds)
            if began is None:
                unmatched += 1
                continue
            name, a, b = "tool", began, ts
        else:
            if ts < start:
                continue
            name, a, seconds = event["activity"], event["start"], event["seconds"]
            if name not in _MEASURED or not all(isinstance(v, (float, int)) and isfinite(v) for v in (a, seconds)) or seconds < 0:
                unmatched += 1
                continue
            b = a + seconds
        interval(name, a, b)
        counts[name] += 1
        if event["ok"] == 0:
            failed[name] += 1
    for owner, record in records.items():
        change(owner, "end", end if record["finished_at"] is None else min(record["finished_at"], end))

    # Every interval ends before the next one begins at the same timestamp. Only positive spans affect peaks.
    occupied: Counter[str] = Counter()
    durations: Counter[str] = Counter()
    peak_workers = peak_sessions = 0
    last = start
    marks.append((end, "", 0))
    for at, name, delta in sorted(marks):
        seconds = at - last
        if seconds > 0:
            workers = occupied["running"]
            sessions = occupied["agent"] + occupied["channel"]
            peak_workers = max(peak_workers, workers)
            peak_sessions = max(peak_sessions, sessions)
            bucket = next((k for k in ("running", "queued", "waiting_human") if occupied[k]), "other")
            durations[bucket] += seconds
            if workers > 1:
                durations["parallel"] += seconds
            if sessions > 1:
                durations["parallelSessions"] += seconds
            for activity in _MEASURED:
                if occupied[activity]:
                    durations[activity] += seconds
            if sessions and not any(occupied[k] for k in ("tool", "render", "renderQueue", "blender")):
                durations["sessionsAlone"] += seconds
        occupied[name] += delta
        last = at
    return {
        "elapsed": end - start, "peakWorkers": peak_workers, "peakSessions": peak_sessions,
        "seconds": {k: durations[k] for k in ("running", "queued", "waiting_human", "other", "parallel", "parallelSessions")},
        "sessionsAlone": durations["sessionsAlone"] if counts["agent"] or counts["channel"] else None,
        "activities": {k: {"seconds": durations[k], "count": counts[k], "failed": failed[k]} for k in _MEASURED if counts[k]},
        "unmatched": unmatched,
        "steps": _steps(steps),
    }
