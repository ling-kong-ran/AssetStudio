"""What an agent the user connects over MCP can do: what a person can do at each workshop's input box.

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
    "through each workshop's input box. Call workflow(action='list') for the workshops and what their input box "
    "accepts, workflow(action='run') to submit a request, and workflow(action='status') to follow it. Reviews "
    "that a run stops for are answered by the person in the AssetStudio app."
)

MAX_WAIT_SECONDS = 30.0

# A new request at each workshop's input box. `entry` is what the box starts: the workshop's workflow run, or a
# scoped agent turn where the workshop has no text-driven workflow. `options` are the box's other controls.
WORKSHOPS: dict[str, dict[str, Any]] = {
    "model_3d": {
        "name": "3D models",
        "entry": "workflow",
        "image": True,
        "attachments": {"max": 6, "kinds": "any"},
        "options": {
            "engines": "Delivery targets, any of generic, godot, unity, unreal (default generic).",
            "platform": "pc or mobile (default pc).",
        },
    },
    "vfx": {
        "name": "Visual effects",
        "entry": "workflow",
        "image": False,
        "attachments": {"max": 8, "kinds": "image"},
        "options": {},
    },
    "motion": {"name": "Motion", "entry": "agent", "image": False, "attachments": {"max": 6, "kinds": "any"},
               "options": {}},
    "sfx": {"name": "Sound effects", "entry": "agent", "image": False, "attachments": {"max": 6, "kinds": "any"},
            "options": {}},
    "ui": {"name": "Game UI", "entry": "agent", "image": False, "attachments": {"max": 6, "kinds": "any"},
           "options": {}},
    "scene": {"name": "Scene director", "entry": "agent", "image": False, "attachments": {"max": 6, "kinds": "any"},
              "options": {}},
}


def app_run_params() -> dict[str, str]:
    return {"run": "app", "runKey": APP_RUN_KEY}


def is_app_run_query(run: str, key: str) -> bool:
    return run == "app" and bool(key) and hmac.compare_digest(key.encode(), APP_RUN_KEY.encode())


def is_app_run(info: dict[str, Any] | None) -> bool:
    return bool((info or {}).get("appRun"))


def visible(name: str, info: dict[str, Any] | None) -> bool:
    """Whether a tool is part of the surface this client sees."""
    return (name not in PUBLIC_TOOLS) if is_app_run(info) else (name in PUBLIC_TOOLS)


def listing() -> list[dict[str, Any]]:
    out = []
    for key, spec in WORKSHOPS.items():
        accepts: dict[str, str] = {"prompt": "What to make, as typed into the input box."}
        if spec["image"]:
            accepts["image"] = "Path of a concept image on this machine (the box's picture slot)."
        limit = spec["attachments"]
        accepts["attachments"] = (f"Up to {limit['max']} paths of files on this machine dropped onto the box"
                                  + (" (images only)." if limit["kinds"] == "image" else "."))
        accepts.update({f"options.{k}": v for k, v in spec["options"].items()})
        if spec["entry"] == "workflow":
            accepts["workflow_pack"] = "Optional id of a workflow pack from workflowPacks that adapts this workshop."
        out.append({"workshop": key, "name": spec["name"], "accepts": accepts})
    return out


PACK_FIELDS = ("id", "name", "tier", "price", "access", "state")


def pack_listing() -> list[dict[str, Any]]:
    """The workflow packs this account can see, as the catalogue lists them (never their content)."""
    from .workflow import packs

    return [{k: row[k] for k in PACK_FIELDS if k in row} for row in packs.catalog()]


def _stage(store, paths: list[str] | None, limit: dict[str, Any]) -> list[dict[str, Any]]:
    from .production import stage_attachment

    if not paths:
        return []
    if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
        raise ValueError("attachments must be a list of file paths")
    if len(paths) > limit["max"]:
        raise ValueError(f"at most {limit['max']} attachments")
    staged = [stage_attachment(store, Path(p).expanduser()) for p in paths]
    if limit["kinds"] == "image" and any(item["kind"] != "image" for item in staged):
        raise ValueError("this workshop's input box takes images only")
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
        options: dict[str, Any] | None, workflow_pack: str | None = None) -> dict[str, Any]:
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
        return status(store, workshop, started["run_id"])
    from . import agent_cli

    turn = agent_cli.start_workshop_turn(store, scope=workshop, prompt=text,
                                        context={"attachments": staged} if staged else {})
    return _turn_status(turn)


def _workflow_status(store, run_id: str) -> dict[str, Any]:
    svc = _services(store)
    record = svc.records.run(run_id)
    summary = svc.runtime.summary(record)
    raw = summary["status"]
    if raw in ("queued", "running", "waiting_children"):
        state = "running"
    elif raw == "waiting_human":
        state = "waiting_for_person"
    else:
        state = raw
    out: dict[str, Any] = {
        "runId": run_id, "workshop": record["domain"], "status": state, "step": summary["currentLabel"],
        "assetId": summary["assetId"], "error": summary["error"],
    }
    if summary["passed"] is not None:
        out["passed"] = summary["passed"]
    pending = svc.records.pending_interrupts(record["root_run_id"] or run_id)
    if pending:
        out["waitingFor"] = [{"title": (p.get("payload") or {}).get("title") or "",
                              "summary": (p.get("payload") or {}).get("summary") or ""} for p in pending]
    if state == "interrupted":
        out["error"] = out["error"] or "The run was interrupted; it can be resumed in the AssetStudio app."
    return out


def _turn_status(turn: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "runId": turn["id"], "workshop": turn["scope"],
        "status": "running" if turn["status"] == "running" else turn["status"],
        "assetId": turn.get("assetId"), "error": turn.get("error"),
    }
    if turn["status"] != "running" and turn.get("reply"):
        out["reply"] = turn["reply"]
    return out


def status(store, workshop: str, run_id: str) -> dict[str, Any]:
    spec = WORKSHOPS.get(workshop)
    if spec is None:
        raise ValueError(f"unknown workshop: {workshop}")
    if spec["entry"] == "workflow":
        found = _services(store).records.run(run_id)
        if found is None or found["domain"] != workshop:
            raise Problem(404, f"no {workshop} run {run_id}")
        return _workflow_status(store, run_id)
    from . import agent_cli

    turn = agent_cli.get_live_turn(run_id, store=store)
    if turn is None or turn.get("scope") != workshop:
        raise Problem(404, f"no {workshop} run {run_id}")
    return _turn_status(turn)


async def wait_status(store, workshop: str, run_id: str, wait_seconds: float) -> dict[str, Any]:
    """The run's status, waiting up to `wait_seconds` while it is still running."""
    deadline = time.monotonic() + max(0.0, min(float(wait_seconds), MAX_WAIT_SECONDS))
    while True:
        current = await asyncio.to_thread(status, store, workshop, run_id)
        if current["status"] != "running" or time.monotonic() >= deadline:
            return current
        await asyncio.sleep(1.0)
