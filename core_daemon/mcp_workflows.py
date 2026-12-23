"""What an agent the user connects over MCP can do: what a person can do at each workshop's input box, and what the
person sees of the runs it starts.

The workshops' own tools (modelling steps, effect layers, Blender scripts, review gates) are for the agents the
app starts itself behind those input boxes. They are recognised by `run=app` plus this process's `runKey` in
their MCP url (`agent_cli.resolve_mcp_connection` adds both). Every other client, local, remote or stdio, gets
only the `workflow` tool below.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import secrets
import time
from pathlib import Path
from typing import Any

from .store import Problem

# Not persisted: an app-started CLI lives no longer than the daemon that started it.
APP_RUN_KEY = secrets.token_urlsafe(24)

PUBLIC_TOOLS = frozenset({"workflow"})

PUBLIC_INSTRUCTIONS = (
    "AssetStudio is a local game-asset workstation. Its workshops are reached the way a person reaches them: "
    "through each workshop's input box. Call workflow(action='list') for the workshops, whether each is ready and "
    "what its input box accepts; workflow(action='run') to submit a request (runs may go on in parallel); "
    "workflow(action='runs') for every run, also those started in the app; workflow(action='status', detail=true) "
    "for a run's steps, parts, review questions and intermediate files; workflow(action='cancel') to stop one. "
    "Reviews that a run stops for are answered by the person in the AssetStudio app."
)

MAX_WAIT_SECONDS = 30.0
FEED_LINES = 40

# Each workshop's input box. `entry` is what a new request starts: the workshop's workflow run, or a scoped agent
# turn where the workshop has no text-driven workflow. `new` is the context the box sends for a new request,
# `target` the context key under which it names the asset an edit is about (None: the box edits a selection in the
# app window, which an outside agent has no hold on). `options` are the box's other controls. `needs` lists what
# must be set up, each entry a group of which any one will do.
WORKSHOPS: dict[str, dict[str, Any]] = {
    "model_3d": {
        "name": "3D models", "entry": "workflow", "image": True, "attachments": {"max": 6, "kinds": "any"},
        "options": {
            "engines": "Delivery targets, any of generic, godot, unity, unreal (default generic).",
            "platform": "pc or mobile (default pc).",
        },
        "new": {}, "target": None, "needs": (("agentCli",), ("blender",)),
    },
    "vfx": {
        "name": "Visual effects", "entry": "workflow", "image": False, "attachments": {"max": 8, "kinds": ("image", "video")},
        "prompt": "What to make. May be left out when an attached picture or video shows it; a video is split into its telling moments.",
        "options": {"engines": "List of engines to build packages for, any of godot, unity, unreal. The editable effect is always delivered."}, "new": {}, "target": None, "needs": (("agentCli", "dialogueModel"),),
    },
    "motion": {
        "name": "Motion", "entry": "agent", "image": False, "attachments": {"max": 6, "kinds": "any"},
        "options": {}, "new": {"createNew": True}, "target": "assetId", "needs": (("agentCli",),),
    },
    "sfx": {
        "name": "Sound effects", "entry": "agent", "image": False, "attachments": {"max": 6, "kinds": "any"},
        "options": {}, "new": {"createNew": True}, "target": "assetId", "needs": (("agentCli",),),
    },
    "ui": {
        "name": "Game UI", "entry": "agent", "image": False, "attachments": {"max": 6, "kinds": "any"},
        "options": {}, "new": {"createNew": True}, "target": None, "needs": (("agentCli",),),
    },
    "scene": {
        "name": "Scene director", "entry": "agent", "image": False, "attachments": {"max": 6, "kinds": "any"},
        "options": {}, "new": {}, "target": None, "needs": (("agentCli",),),
    },
}


class NotReady(Exception):
    def __init__(self, workshop: str, missing: list[dict[str, Any]]):
        self.missing = missing
        super().__init__(f"{workshop} is not ready: " + "; ".join(m["detail"] for m in missing))


def app_run_params() -> dict[str, str]:
    return {"run": "app", "runKey": APP_RUN_KEY}


def is_app_run_query(run: str, key: str) -> bool:
    return run == "app" and bool(key) and hmac.compare_digest(key.encode(), APP_RUN_KEY.encode())


def is_app_run(info: dict[str, Any] | None) -> bool:
    return bool((info or {}).get("appRun"))


def visible(name: str, info: dict[str, Any] | None) -> bool:
    """Whether a tool is part of the surface this client sees."""
    return (name not in PUBLIC_TOOLS) if is_app_run(info) else (name in PUBLIC_TOOLS)


# ------------------------------------------------------------------ readiness

def environment(store) -> dict[str, dict[str, Any]]:
    """What the workshops depend on, each {ok, detail}, read from the same settings the app uses."""
    from . import agent_cli, preset_store, vfx_model
    from .component_sheets import resolve_image_backend
    from .production import ProductionError, find_blender_executable

    checks: dict[str, dict[str, Any]] = {}
    try:
        name, _exe = agent_cli.resolve_cli(store)
        checks["agentCli"] = {"ok": True, "detail": agent_cli.active_cli_label(store, name)}
    except Problem as exc:
        checks["agentCli"] = {"ok": False, "detail": str(exc)}
    model = vfx_model.active(store)
    checks["dialogueModel"] = {"ok": bool(model), "detail": model["model"] if model
                               else "No dialogue model is set up in AssetStudio's AI settings."}
    try:
        backend = resolve_image_backend(store)
        checks["imageChannel"] = {"ok": backend is not None, "detail": backend["model"] if backend
                                  else "No image channel is set up; steps that draw images cannot run."}
    except Problem as exc:
        checks["imageChannel"] = {"ok": False, "detail": str(exc)}
    try:
        checks["blender"] = {"ok": True, "detail": str(find_blender_executable(store))}
    except ProductionError as exc:
        checks["blender"] = {"ok": False, "detail": str(exc)}
    window = store.workspace_window()
    checks["appWindow"] = {"ok": window["online"], "detail": "An AssetStudio window is open." if window["online"] else
                           "No AssetStudio window is open; results that go into the app's viewport wait for one."}
    signed = preset_store.signed_in()
    checks["signedIn"] = {"ok": signed, "detail": "Signed in." if signed else
                          "Not signed in; paid workflow packs and cloud presets are unavailable."}
    return checks


def missing(workshop: str, checks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for group in WORKSHOPS[workshop]["needs"]:
        if not any(checks[name]["ok"] for name in group):
            out.append({"needs": " or ".join(group), "detail": " / ".join(checks[name]["detail"] for name in group)})
    return out


def listing(checks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for key, spec in WORKSHOPS.items():
        accepts: dict[str, str] = {"prompt": spec.get("prompt") or "What to make or change, as typed into the input box."}
        if spec["image"]:
            accepts["image"] = "Path of a concept image on this machine (the box's picture slot)."
        limit = spec["attachments"]
        accepts["attachments"] = (f"Up to {limit['max']} paths of files on this machine dropped onto the box"
                                  + ("." if limit["kinds"] == "any" else f" ({' or '.join(limit['kinds'])} files only)."))
        accepts.update({f"options.{k}": v for k, v in spec["options"].items()})
        if spec["entry"] == "workflow":
            accepts["workflow_pack"] = "Optional id of a workflow pack from workflowPacks that adapts this workshop."
        if spec["target"]:
            accepts["target"] = "Optional asset id (from a finished run) to change instead of making a new one."
        gaps = missing(key, checks)
        out.append({"workshop": key, "name": spec["name"], "ready": not gaps, "missing": gaps, "accepts": accepts})
    return out


PACK_FIELDS = ("id", "name", "tier", "price", "access", "state")


def pack_listing() -> list[dict[str, Any]]:
    """The workflow packs this account can see, as the catalogue lists them (never their content)."""
    from .workflow import packs

    return [{k: row[k] for k in PACK_FIELDS if k in row} for row in packs.catalog()]


# ------------------------------------------------------------------ run

def _stage(store, paths: list[str] | None, limit: dict[str, Any]) -> list[dict[str, Any]]:
    from .production import stage_attachment

    if not paths:
        return []
    if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
        raise ValueError("attachments must be a list of file paths")
    if len(paths) > limit["max"]:
        raise ValueError(f"at most {limit['max']} attachments")
    staged = [stage_attachment(store, Path(p).expanduser()) for p in paths]
    if limit["kinds"] != "any" and any(item["kind"] not in limit["kinds"] for item in staged):
        raise ValueError(f"this workshop's input box takes {' or '.join(limit['kinds'])} files only")
    return staged


def _image_data(path: str) -> str:
    source = Path(path).expanduser()
    if not source.is_file():
        raise ValueError(f"image not found: {path}")
    return "data:image/png;base64," + base64.b64encode(source.read_bytes()).decode("ascii")


def _services(store):
    from .workflow import api as workflow_api

    return workflow_api.services(store)


def run(store, workshop: str, prompt: str | None, attachments: list[str] | None, image: str | None,
        options: dict[str, Any] | None, workflow_pack: str | None = None, target: str | None = None,
        checks: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    spec = WORKSHOPS.get(workshop)
    if spec is None:
        raise ValueError(f"unknown workshop: {workshop}")
    options = dict(options or {})
    unknown = sorted(set(options) - set(spec["options"]))
    if unknown:
        raise ValueError(f"the {workshop} input box has no option {', '.join(unknown)}")
    if image and not spec["image"]:
        raise ValueError(f"the {workshop} input box has no image slot; pass the file in attachments")
    if workflow_pack is not None and spec["entry"] != "workflow":
        raise ValueError(f"the {workshop} input box takes no workflow pack")
    if target is not None and not spec["target"]:
        raise ValueError(f"the {workshop} input box changes a selection in the app window, not an asset id")
    gaps = missing(workshop, checks if checks is not None else environment(store))
    if gaps:
        raise NotReady(workshop, gaps)
    text = str(prompt or "").strip()
    staged = _stage(store, attachments, spec["attachments"])
    if spec["entry"] == "workflow":
        data: dict[str, Any] = {"prompt": text, "attachments": staged, **options}
        if image:
            data["imageBase64"] = _image_data(image)
        if workflow_pack is not None:
            # The runtime checks the entitlement and that the pack adapts this workshop.
            from .workflow import packs

            data[packs.INPUT_KEY] = workflow_pack
        started = _services(store).runtime.start(workshop, data, title=text[:40] or None)
        return status(store, started["run_id"])
    from . import agent_cli

    context: dict[str, Any] = {spec["target"]: target} if target is not None else dict(spec["new"])
    if staged:
        context["attachments"] = staged
    return _turn_status(agent_cli.start_workshop_turn(store, scope=workshop, prompt=text, context=context))


# ------------------------------------------------------------------ runs, status, detail, cancel

def _workflow_status(svc, record: dict[str, Any]) -> dict[str, Any]:
    summary = svc.runtime.summary(record)
    raw = summary["status"]
    state = "running" if raw in ("queued", "running", "waiting_children") else (
        "waiting_for_person" if raw == "waiting_human" else raw)
    out: dict[str, Any] = {
        "runId": record["run_id"], "workshop": record["domain"], "title": record["title"], "status": state,
        "step": summary["currentLabel"], "assetId": summary["assetId"], "error": summary["error"],
        "startedAt": record["created_at"],
    }
    if summary["passed"] is not None:
        out["passed"] = summary["passed"]
    pending = svc.records.pending_interrupts(record["root_run_id"] or record["run_id"])
    if pending:
        out["waitingFor"] = [{"title": (p.get("payload") or {}).get("title") or "",
                              "summary": (p.get("payload") or {}).get("summary") or ""} for p in pending]
    if state == "interrupted":
        out["error"] = out["error"] or "The run was interrupted; it can be resumed in the AssetStudio app."
    return out


def _turn_status(turn: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "runId": turn["id"], "workshop": turn["scope"], "title": turn.get("prompt") or "",
        "status": turn["status"], "assetId": turn.get("assetId"), "error": turn.get("error"),
        "startedAt": turn.get("startedAt"),
    }
    if turn["status"] != "running" and turn.get("reply"):
        out["reply"] = turn["reply"]
    return out


def _find(store, run_id: str) -> tuple[str, dict[str, Any]]:
    """("workflow", run record) or ("turn", turn snapshot); a 404 when neither knows the id."""
    from . import agent_cli

    record = _services(store).records.run(run_id)
    if record is not None:
        return "workflow", record
    turn = agent_cli.get_live_turn(run_id, store=store)
    if turn is not None and turn.get("scope") in WORKSHOPS:
        return "turn", turn
    raise Problem(404, f"no run {run_id}")


def status(store, run_id: str) -> dict[str, Any]:
    kind, found = _find(store, run_id)
    return _workflow_status(_services(store), found) if kind == "workflow" else _turn_status(found)


def runs(store, workshop: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
    """Every run the workshops know of, newest first: workflow runs (in the open project) and agent turns."""
    from . import agent_cli, projects

    if workshop is not None and workshop not in WORKSHOPS:
        raise ValueError(f"unknown workshop: {workshop}")
    cap = max(1, min(int(limit), 100))
    svc = _services(store)
    rows = [_workflow_status(svc, record) for record in svc.records.runs(
        project=projects.resolve_read_project(store), domain=workshop, limit=cap)]
    rows += [_turn_status(turn) for turn in agent_cli.list_live_turns(store, scope=workshop, limit=cap)
             if turn.get("scope") in WORKSHOPS]
    rows.sort(key=lambda row: row.get("startedAt") or 0, reverse=True)
    return rows[:cap]


def _feed_line(event: dict[str, Any], labels: dict[str, str]) -> dict[str, Any] | None:
    """One line of the run page's live feed (src/workflow/LiveFeed.tsx)."""
    label = labels.get(event.get("node_id") or "", "")
    payload = event.get("payload") or {}
    msg = next((v for v in (payload.get("message"), payload.get("text"), payload.get("msg"))
                if isinstance(v, str) and v), "")
    kind = event["kind"]
    if kind in ("node_start", "node_done"):
        text = f"{'started' if kind == 'node_start' else 'finished'}: {label}" if label else ""
    elif kind == "node_error":
        text = f"{label} failed" + (f": {msg}" if msg else "")
    elif kind == "interrupt":
        text = "stopped for the person to review"
    elif kind == "interrupt_resolved":
        text = "review answered, continuing"
    elif kind == "rollback":
        text = "went back to this step to run it again"
    elif kind in ("doubt", "log", "tool"):
        text = msg
    else:
        text = ""
    return {"at": event.get("ts"), "text": text, "failed": kind == "node_error"} if text else None


def _files(resolve, refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for ref in refs:
        path = resolve(ref.get("src"))
        out.append({"name": ref.get("name"), "kind": ref.get("kind"), "key": ref.get("key"), "path": path})
    return out


def _workflow_detail(store, record: dict[str, Any]) -> dict[str, Any]:
    from .workflow.api import resolve_run_file

    svc = _services(store)
    run_id = record["run_id"]
    d = svc.runtime.detail(run_id)

    unresolved_files: list[dict[str, str]] = []

    def resolve(ref: Any) -> str | None:
        if not isinstance(ref, str) or not ref:
            return None
        try:
            return str(resolve_run_file(svc, record, ref))
        except Problem as exc:
            unresolved_files.append({"ref": ref, "error": str(exc)})
            return None

    labels = {node["id"]: node["label"] for node in d["nodes"]}
    stages = []
    for stage in d["stages"]:
        steps = [{"label": n["label"], "status": n["status"], "by": n["by"], "seconds": n["seconds"],
                  "times": n["times"], **({"parts": n["progress"]} if n["progress"] else {})}
                 for n in d["nodes"] if n["stage"] == stage["id"]]
        stages.append({"label": stage["label"], "seconds": stage["seconds"], "steps": steps})
    parts = [{"title": c["title"], "status": c["status"], "step": c["currentLabel"], "error": c["error"],
              "picture": resolve(c.get("preview"))} for c in d["children"]]
    reviews = [{"title": r.get("title") or "", "summary": r.get("summary") or "",
                "items": [{"label": item.get("label") or "", "status": item.get("status"),
                           "picture": resolve(item.get("imageUrl"))} for item in r.get("items") or []]}
               for r in d["interrupts"]]
    done = [n["id"] for n in d["nodes"] if n["status"] in ("done", "running", "waiting", "failed")]
    outputs = []
    for node_id, found in svc.runtime.node_outputs(run_id, done).items():
        for item in found["items"]:
            entry = {"step": found["label"], "part": item["title"], "files": _files(resolve, item["files"])}
            if item.get("evaluation"):
                entry["evaluation"] = item["evaluation"]
            elif item.get("values"):
                entry["values"] = item["values"]
            if entry["files"] or len(entry) > 3:
                outputs.append(entry)
    root = record["root_run_id"] or run_id
    events = svc.records.events(root, after=max(0, int(d["lastSeq"]) - 400), limit=400)
    feed = [line for line in (_feed_line(e, labels) for e in events) if line][-FEED_LINES:]
    return {
        **_workflow_status(svc, record),
        "inputPicture": resolve(d.get("inputPicture")),
        "stages": stages, "parts": parts, "reviews": reviews, "outputs": outputs,
        "doubts": [{"what": x.get("what"), "tried": x.get("tried"), "part": x.get("componentId")} for x in d["doubts"]],
        "spent": d["spent"], "digest": d.get("digest"), "feed": feed,
        **({"unresolvedFiles": unresolved_files, "warnings": [f"unresolved file {u['ref']}: {u['error']}" for u in unresolved_files]} if unresolved_files else {}),
    }


def _turn_detail(turn: dict[str, Any]) -> dict[str, Any]:
    feed = [{"at": e.get("ts") or e.get("at"), "text": e.get("text") or "", "failed": e.get("ok") is False}
            for e in turn.get("events") or [] if e.get("text")]
    return {**_turn_status(turn), "elapsedSec": turn.get("elapsedSec"), "feed": feed[-FEED_LINES:]}


def detail(store, run_id: str) -> dict[str, Any]:
    kind, found = _find(store, run_id)
    return _workflow_detail(store, found) if kind == "workflow" else _turn_detail(found)


def cancel(store, run_id: str) -> dict[str, Any]:
    from . import agent_cli

    kind, found = _find(store, run_id)
    if kind == "workflow":
        _services(store).runtime.cancel(run_id)
    else:
        agent_cli.cancel_live_turn(run_id, store=store)
    return status(store, run_id)


async def wait_status(store, run_id: str, wait_seconds: float, *, full: bool = False) -> dict[str, Any]:
    """The run's status (or detail), waiting up to `wait_seconds` while it is still running."""
    deadline = time.monotonic() + max(0.0, min(float(wait_seconds), MAX_WAIT_SECONDS))
    while True:
        current = await asyncio.to_thread(status, store, run_id)
        if current["status"] != "running" or time.monotonic() >= deadline:
            return await asyncio.to_thread(detail, store, run_id) if full else current
        await asyncio.sleep(1.0)
