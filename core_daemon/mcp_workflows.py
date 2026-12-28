"""What an agent the user connects over MCP can do: what a person can do at each workshop's input box, and what the
person sees of the runs it starts.

The workshops' own tools (modelling steps, effect layers, Blender scripts, review gates) are for the agents the
app starts itself behind those input boxes. They are recognised by `run=app` plus this process's `runKey` in
their MCP url (`ai.programs.resolve_mcp_connection` adds both). Every other client, local, remote or stdio, gets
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

# Each workshop's input box. The workflow behind it comes from the registry (`_flow`), with its options and needs. It makes something
# new, or changes the target; the same holds for the paid ones of the workshop.
WORKSHOPS: dict[str, dict[str, Any]] = {
    "model_3d": {
        "name": "3D models", "image": True, "attachments": "any",
        "prompt": "What to make or change. For a new model it may be left out when the image or an attached picture or video shows it.",
        "files": "For a new model: pictures and videos only, which every step sees beside the concept image. Without an image the first picture is "
                 "the concept image. For a change (with a target): any files.",
    },
    "vfx": {
        "name": "Visual effects", "image": False, "attachments": ("image", "video"),
        "prompt": "What to make. May be left out when an attached picture or video shows it. A video is split into its telling moments. "
                  "Use modelIds for existing library meshes that must appear in a new design.",
    },
    "motion": {
        "name": "Motion", "image": False, "attachments": ("image", "video"),
        "prompt": "What to make or change. For a new motion it may be left out when an attached picture or video shows it. The movement of the person in a video is read from it.",
    },
    "sfx": {
        "name": "Sound effects", "image": False, "attachments": ("image", "video", "audio"),
        "prompt": "What is heard. May be left out when an attached recording, picture or video shows it.",
    },
    "ui": {
        "name": "Game UI", "image": False, "attachments": ("image", "video"),
        "prompt": "Which screens, what a player does on them and what they look like. May be left out when an attached picture or video shows it. "
                  "A picture that is to stand on a screen, such as a logo, is attached too.",
    },
    "scene": {"name": "Scene director", "image": False, "attachments": "any"},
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
    from . import ai, blender
    from .workflow import website_steps
    from .presets import store as preset_store

    answering = ai.who(ai.here(store))
    at_work = answering.agent
    checks: dict[str, dict[str, Any]] = {
        "agentCli": {"ok": at_work is not None, "detail": at_work.label if at_work else str(answering.missing["agent"])}}
    in_the_way = website_steps.hindrance(store)
    checks["modelWebsites"] = {"ok": in_the_way is None, "detail": in_the_way or "An agent can work on the model websites, "
                               "which build the organic parts of 3D models."}
    if answering.answers and answering.answers.kind == "channel":
        checks["dialogueModel"] = {"ok": True, "detail": answering.answers.model}
    else:
        why = answering.missing.get("answers")
        checks["dialogueModel"] = {"ok": False, "detail": str(why) if why and why.code not in ("NO_AGENT_CLI", "AGENT_CLI_UNRESTRICTED")
                                   else "No dialogue model is set up in AssetStudio's AI settings."}
    nobody = answering.missing.get("draws")
    checks["imageChannel"] = {
        "ok": nobody is None,
        "detail": "No image channel is set up; steps that draw images cannot run." if nobody and nobody.code == "IMAGE_GEN_NOT_CONFIGURED"
        else str(nobody) if nobody else answering.draws.model or answering.draws.label if answering.draws.kind == "channel"
        else "No image channel is set up, so the agent CLI is asked to draw. That works when it has a picture tool."}
    for name, look in {"imageChannelShape": ai.Look(shape="wide"), "imageChannelClear": ai.Look(clear=True)}.items():
        in_the_way = ai.cannot_draw(store, look)
        checks[name] = {"ok": in_the_way is None, "detail": in_the_way or "As far as it is known before the picture is asked for."}
    try:
        checks["blender"] = {"ok": True, "detail": str(blender.executable(store))}
    except blender.NotInstalled as exc:
        checks["blender"] = {"ok": False, "detail": str(exc)}
    window = store.workspace_window()
    checks["appWindow"] = {"ok": window["online"], "detail": "An AssetStudio window is open." if window["online"] else
                           "No AssetStudio window is open; results that go into the app's viewport wait for one."}
    signed = preset_store.signed_in()
    checks["signedIn"] = {"ok": signed, "detail": "Signed in." if signed else
                          "Not signed in; paid workflows and cloud presets are unavailable."}
    return checks


def _flow(workshop: str) -> Any:
    """The workflow that the app brings for this workshop."""
    from .workflow import registry

    registry.load_builtin()
    return registry.of(workshop)


def missing(needs: tuple[tuple[str, ...], ...], checks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for group in needs:
        if not any(checks[name]["ok"] for name in group):
            out.append({"needs": " or ".join(group), "anyOf": list(group), "detail": " / ".join(checks[name]["detail"] for name in group)})
    return out


def paid(*, refresh: bool = False) -> dict[str, Any]:
    """The paid workflows that are offered now, as the catalogue lists them (never their content): see `library.listing`."""
    from .presets import library

    return library.listing("workflow", refresh=refresh)


def _readiness(needs: Any, more: Any, takes_target: bool, options: dict[str, Any], checks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """What a workflow takes and what is missing for it. `more`: what it needs besides to change something."""
    gaps, for_target = missing(needs, checks), missing(more, checks)
    return {"takesTarget": takes_target, "ready": not gaps, "missing": gaps, **({"missingForTarget": for_target} if for_target else {}),
            "options": options}


def _paid_row(row: dict[str, Any], checks: dict[str, dict[str, Any]], account: dict[str, Any]) -> dict[str, Any]:
    from .workflow.package.front import always_needed, mark, needed_for_mark

    front = row["front"]
    marked = mark(front["input"])
    found = _readiness(always_needed(front), needed_for_mark(front), marked is not None, _form(front), checks)
    gaps = found["missing"]
    if account["signedIn"] and not account["commercial"]:
        gaps.append({"needs": "subscription", "detail": "It takes a running subscription; the person starts or renews it in the app."})
    if account["signedIn"] and account["credits"] < row["price"]:
        gaps.append({"needs": "credits", "detail": f"A run costs {row['price']} credits and the account has {account['credits']}."})
    return {"id": row["id"], "name": row["name"], "summary": row["description"], "version": row["version"],
            "paid": {"price": row["price"], "credits": account["credits"]}, **found, "ready": not gaps,
            **({"needsTarget": True} if marked and "default" not in front["input"][marked] else {})}


def _form(front: dict[str, Any]) -> dict[str, Any]:
    """The start form of a paid workflow for a program: every field with its type and what it is about, in the language of the request.
    What a person marks in the workshop is no option: `target` names it."""
    from .i18n import current_locale
    from .workflow.package.forms import said

    out = {}
    for name, field in _options(front).items():
        told = {key: value for key, value in field.items() if key not in ("label", "names", "box")}
        told |= {"about": said(field["label"], current_locale()), "required": "default" not in field}
        if "names" in field:
            told["names"] = {value: said(texts, current_locale()) for value, texts in field["names"].items()}
        if _file_type(field):
            told["file"] = "The path of a file on this machine, or a list of them where the type is a list."
        out[name] = told
    return out


def _options(front: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {name: field for name, field in front["input"].items() if field.get("box") != "mark"}


def _file_type(field: dict[str, Any]) -> str | None:
    """What kind of file a field of a form takes, alone or in a list."""
    from .workflow.package.types import FILES

    found = field.get("format") or (field.get("items") or {}).get("format")
    return found if found in FILES else None


def account(store) -> dict[str, Any]:
    """Of the account only what decides whether a paid workflow can start."""
    from . import commercial

    told = commercial.get_commercial_status(store)
    return {"signedIn": told["account"]["signedIn"], "commercial": told["commercial"], "credits": told["credits"]}


def listing(checks: dict[str, dict[str, Any]], paid_rows: list[dict[str, Any]] | None = None,
            account: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """`account` (see `account`) belongs to `paid_rows`."""
    out = []
    for key, spec in WORKSHOPS.items():
        accepts: dict[str, str] = {"prompt": spec.get("prompt") or "What to make or change, as typed into the input box."}
        if spec["image"]:
            accepts["image"] = "Path of a concept image on this machine (the box's picture slot)."
        kinds = spec["attachments"]
        accepts["attachments"] = "Paths of files on this machine dropped onto the box" + ("." if kinds == "any" else f" ({' or '.join(kinds)} files only).")
        if spec.get("files"):
            accepts["attachments"] += " " + spec["files"]
        bought = [row for row in paid_rows or [] if row["domain"] == key]
        flow = _flow(key)
        accepts["options"] = "The options of the workflow that runs, as listed under workflows."
        if bought:
            accepts["workflow"] = f"Optional id of a paid workflow of this workshop; without it {flow.id} runs."
            accepts["expected_credits"] = ("Only for a workflow with `paid`: its price, which one run costs once. Pass it when the person has agreed "
                                           "to it. Its options are the fields of its form; prompt fills in the main text, and files are options too.")
        if flow.target:
            accepts["target"] = ("Optional: what to change instead of making something new. The resultId of a finished run, or the id of one "
                                 "of its results" + (", or an asset id." if flow.target == "assetId" else "."))
        own = {"id": flow.id, "name": flow.label, "summary": flow.summary, "version": flow.version,
               **_readiness(flow.needs, flow.target_needs, flow.target is not None, dict(flow.options), checks)}
        out.append({"workshop": key, "name": spec["name"], "ready": own["ready"], "missing": own["missing"],
                    "accepts": accepts, "workflows": [own, *(_paid_row(row, checks, account) for row in bought)]})
    return out


# ------------------------------------------------------------------ run

def _stage(store, paths: list[str] | None, kinds: str | tuple[str, ...]) -> list[dict[str, Any]]:
    from .production import stage_attachment

    if not paths:
        return []
    if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
        raise ValueError("attachments must be a list of file paths")
    staged = [stage_attachment(store, Path(p).expanduser()) for p in paths]
    if kinds != "any" and any(item["kind"] not in kinds for item in staged):
        raise ValueError(f"this workshop's input box takes {' or '.join(kinds)} files only")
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
        options: dict[str, Any] | None, target: str | None = None,
        checks: dict[str, dict[str, Any]] | None = None, workflow: str | None = None, expected_credits: int | None = None) -> dict[str, Any]:
    from .presets import store as preset_store
    from .workflow import registry, workshop_steps
    from .workflow.package import paid as paid_workflows

    spec = WORKSHOPS.get(workshop)
    if spec is None:
        raise ValueError(f"unknown workshop: {workshop}")
    flow = _flow(workshop)
    if workflow not in (None, flow.id):
        own = flow.id
        if preset_store.family_of(workflow) == paid_workflows.FAMILY:
            flow = registry.get(workflow)  # or says why it is not offered here
        if flow.id != workflow or flow.domain != workshop:
            raise ValueError(f"the {workshop} input box has no workflow {workflow}; it has: {own}. workflow(action='list') also names the paid ones")
    if target is not None and not flow.target:
        raise ValueError(f"{flow.id} takes no target: " + ("it only makes something new" if flow.package else "it works on what is open in the app"))
    options = dict(options or {})
    allowed = _options(flow.package["front"]) if flow.package else flow.options
    unknown = sorted(set(options) - set(allowed))
    if unknown:
        raise ValueError(f"{flow.id} has no option {', '.join(unknown)}")
    if expected_credits is not None and not flow.package:
        raise ValueError(f"{flow.id} costs no credits; leave expected_credits out")
    marked = {} if target is None else workshop_steps.edit_context(flow.target, target)
    if marked and "context" in options:
        more = options["context"]
        if not isinstance(more, dict) or marked.keys() & more.keys():
            raise ValueError(f"options.context must be an object, and {' or '.join(marked)} in it cannot be given with a target, which says that already")
        marked |= more
    if image and not spec["image"]:
        raise ValueError(f"the {workshop} input box has no image slot; pass the file in attachments")
    needs = flow.needs if target is None else (*flow.needs, *flow.target_needs)
    gaps = missing(needs, checks if checks is not None else environment(store))
    if gaps:
        raise NotReady(workshop, gaps)
    text = str(prompt or "").strip()
    if flow.package:
        if image or attachments:
            raise ValueError(f"{flow.id} takes files as options, by the names of its form")
        data = _filled_in(store, flow.package["front"], text, options)
        if expected_credits is not None:
            data["expectedCredits"] = expected_credits
    else:
        data = {"prompt": text, "attachments": _stage(store, attachments, spec["attachments"]), **options}
    if marked:
        data["context"] = marked
    if image:
        data["imageBase64"] = _image_data(image)
    started = _services(store).runtime.start(flow.id, data, title=text[:40] or None)
    return status(store, started["run_id"])


def _filled_in(store, front: dict[str, Any], text: str, options: dict[str, Any]) -> dict[str, Any]:
    """The form of a paid workflow. Its files arrive as paths and are laid down as if they were dropped onto the page."""
    from .production import stage_attachment

    def handed_in(path: Any, kind: str) -> Any:
        return {"type": kind, "path": stage_attachment(store, Path(path).expanduser())["path"]} if isinstance(path, str) else path

    data = {}
    for name, value in options.items():
        kind = _file_type(front["input"][name])
        data[name] = value if kind is None else [handed_in(one, kind) for one in value] if isinstance(value, list) else handed_in(value, kind)
    if text:
        field = front["promptField"]
        if field is None or field in data:
            raise ValueError("prompt fills in the main text of the form, which is given among the options already" if field else
                             "this workflow has no main text; fill in its form with options")
        data[field] = text
    return data


# ------------------------------------------------------------------ runs, status, detail, cancel

def _paid_root(svc, record: dict[str, Any]) -> dict[str, Any] | None:
    """The whole run, when it is one of a paid workflow. Whoever names a part of it, also one that a workflow of the app makes for it, is
    told of the whole."""
    root = svc.records.run(record["root_run_id"] or record["run_id"])
    return root if root["package"] is not None else None


def _paid_status(svc, root: dict[str, Any]) -> dict[str, Any]:
    """Name, price, state and the result of the whole. What its steps are called, say and make is what the person pays for, and an
    error or a question can quote it, so all of that stays in the app."""
    summary = svc.runtime.summary(root)
    front, state = root["package"]["front"], _state(summary["status"])
    steps = [step["id"] for step in front["graphs"]["main"]["steps"]]
    out: dict[str, Any] = {
        "runId": root["run_id"], "workshop": root["domain"], "workflow": root["workflow_id"], "workflowName": summary["workflowLabel"],
        "title": root["title"], "status": state, "price": root["input"]["_terms"]["credits"], "assetId": summary["assetId"],
        "startedAt": root["created_at"],
        "progress": {"step": steps.index(root["current_node"]) + 1 if root["current_node"] in steps else 0, "of": len(steps)},
    }
    if summary["passed"] is not None:
        out["passed"] = summary["passed"]
    if pending := svc.records.pending_interrupts(root["run_id"]):
        out["waitingFor"] = [{"title": "", "summary": "A question for the person in the AssetStudio app."}] * len(pending)
    if state in ("failed", "interrupted"):
        out["error"] = "The run has stopped. The AssetStudio app shows why, and the person can go on with it there without paying again."
    return out


def _state(raw: str) -> str:
    return "running" if raw in ("queued", "running", "waiting_children") else "waiting_for_person" if raw == "waiting_human" else raw


def _workflow_status(svc, record: dict[str, Any]) -> dict[str, Any]:
    from .workflow.channels.base import failed_parts

    if root := _paid_root(svc, record):
        return _paid_status(svc, root)
    summary = svc.runtime.summary(record)
    state = _state(summary["status"])
    out: dict[str, Any] = {
        "runId": record["run_id"], "workshop": record["domain"], "workflow": record["workflow_id"],
        "title": record["title"], "status": state,
        "step": summary["currentLabel"], "assetId": summary["assetId"], "error": summary["error"],
        "startedAt": record["created_at"],
    }
    if summary["passed"] is not None:
        out["passed"] = summary["passed"]
    digest = (record.get("output") or {}).get("digest") or {}
    # What the run's agent said, what the checks still object to, and what a later request can name as its target: `results` has
    # each of several.
    out.update({key: digest[key] for key in ("reply", "reasons", "notices", "resultId", "masterReview") if digest.get(key)})
    if len(digest.get("results") or []) > 1:
        out["results"] = digest["results"]
    pending = svc.records.pending_interrupts(record["root_run_id"] or record["run_id"])
    if pending:
        # `problem`: why the last answer could not be used, when the question is still open because of it.
        out["waitingFor"] = [{"title": p["payload"].get("title") or "", "summary": p["payload"].get("summary") or "",
                              **({"problem": p["payload"]["problem"]} if p["payload"].get("problem") else {})} for p in pending]
    if state == "failed" and (parts := failed_parts(svc.records, record["run_id"])):
        out["failedParts"] = parts
    if state == "interrupted":
        out["error"] = out["error"] or "The run was interrupted; it can be resumed in the AssetStudio app."
    return out


def _find(store, run_id: str) -> dict[str, Any]:
    record = _services(store).records.run(run_id)
    if record is None:
        raise Problem(404, f"no run {run_id}")
    return record


def status(store, run_id: str) -> dict[str, Any]:
    return _workflow_status(_services(store), _find(store, run_id))


def runs(store, workshop: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
    """The workshops' runs in the open project, newest first."""
    from . import projects

    if workshop is not None and workshop not in WORKSHOPS:
        raise ValueError(f"unknown workshop: {workshop}")
    svc = _services(store)
    rows = [_workflow_status(svc, record) for record in svc.records.runs(
        project=projects.resolve_read_project(store), domain=workshop, limit=max(1, min(int(limit), 100)))]
    return sorted(rows, key=lambda row: row["startedAt"], reverse=True)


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
    elif kind == "doubt":
        text = payload["what"]
    elif kind in ("log", "tool"):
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
    if root := _paid_root(svc, record):
        return _paid_status(svc, root)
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
    reviews = [{"title": r.get("title") or "", "summary": r.get("summary") or "", "problem": r.get("problem"),
                "items": [{"label": item.get("label") or "", "status": item.get("status"),
                           "picture": resolve(item.get("imageUrl")),
                           **({"reference": resolve(item["referenceUrl"])} if item.get("referenceUrl") else {})} for item in r.get("items") or []]}
               for r in d["interrupts"]]
    done = [n["id"] for n in d["nodes"] if n["status"] in ("done", "running", "waiting", "failed")]
    outputs = []
    for node_id, found in (svc.runtime.node_outputs(run_id, done) if done else {}).items():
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


def detail(store, run_id: str) -> dict[str, Any]:
    return _workflow_detail(store, _find(store, run_id))


def cancel(store, run_id: str) -> dict[str, Any]:
    """Stops a run, or a part of one. A paid run is stopped as a whole; that does not end what was paid for, the person can go on."""
    svc = _services(store)
    root = _paid_root(svc, _find(store, run_id))
    svc.runtime.cancel(root["run_id"] if root else run_id)
    return status(store, run_id)


async def wait_status(store, run_id: str, wait_seconds: float, *, full: bool = False) -> dict[str, Any]:
    """The run's status (or detail), waiting up to `wait_seconds` while it is still running."""
    deadline = time.monotonic() + max(0.0, min(float(wait_seconds), MAX_WAIT_SECONDS))
    while True:
        current = await asyncio.to_thread(status, store, run_id)
        if current["status"] != "running" or time.monotonic() >= deadline:
            return await asyncio.to_thread(detail, store, run_id) if full else current
        await asyncio.sleep(1.0)
