"""HTTP layer of the workflow base: `/workflow/*` (bearer token), the library edit routes, and the one callback route
that is open to the network and protected by signature and action token instead."""

from __future__ import annotations

import asyncio
import contextlib
import base64
import binascii
import json
import logging
import mimetypes
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any, Callable, Iterator

from fastapi import APIRouter, Body, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse

from .. import ai, projects, provider_login
from ..i18n import tr
from ..request_body import RequestBody
from ..store import Problem
from . import applied_edits, gates
from . import policy as policy_rules
from . import registry
from .channels import settings as channel_settings
from .channels.base import ChannelError, HITLChannelBus, check_token
from .channels.desktop_os import DesktopOSChannel
from .channels.in_app import InAppChannel
from .channels.webhook import WebhookChannel
from .channels.webhook import verify as verify_signature
from .package import api as package_api
from .records import Records
from .runtime import WorkflowRuntime
from .types import END

logger = logging.getLogger(__name__)

MAX_CALLBACK_BYTES = 256 * 1024  # read before the signature is known to be right; an answer to a question is far smaller
MAX_WAIT_S = 25.0
KEEPALIVE_S = 15.0
CALLBACK_WINDOW_S = 300.0
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
CALLBACK_FIELDS = ("action", "note", "itemDecisions", "formValues", "selectedParts")
TESTABLE = ("desktop_os", "webhook")
JsonBody = Annotated[dict[str, Any], Body()]
LAYER_NAME = re.compile(r"layer_[0-9a-f]{16}\.png")


class SaidOfItem(RequestBody):
    key: str
    note: str = ""


class Said(RequestBody):
    """What a person wants different when a step is done again, about all of it and about single entries of its result."""

    note: str = ""
    items: list[SaidOfItem] = []


class GoBack(RequestBody):
    nodeId: str | None = None
    checkpointId: str | None = None
    said: Said | None = None


class Again(RequestBody):
    """`input`: what is handed in anew, over what the run was started with. A paid workflow needs its price there again."""

    input: dict[str, Any] = {}


class Services:
    """What one data folder needs at run time: the runtime, the notification bus and its channels."""

    def __init__(self, store) -> None:
        self.store = store
        self.records = Records(store)
        self.desktop = DesktopOSChannel(enabled=lambda: bool(channel_settings.desktop_config(self.records)["enabled"]))
        self.webhook = WebhookChannel(config=lambda: channel_settings.webhook_config(self.records))
        self.in_app = InAppChannel(self._publish)
        self.bus = HITLChannelBus(
            self.records, [self.in_app, self.desktop, self.webhook],
            delay_s=lambda: float(channel_settings.desktop_config(self.records)["delaySeconds"]),
        )
        self.runtime = WorkflowRuntime(store, records=self.records, bus=self.bus)
        self.started = False

    def _publish(self, message: dict[str, Any]) -> dict[str, Any] | None:
        run_id = message.get("runId")
        if not run_id or self.records.run(str(run_id)) is None:
            return None
        text = message.get("summary") or message.get("title") or ""
        return self.runtime._emit(str(run_id), "log", {"text": text, "level": "notice", "notice": message},
                                  message.get("nodeId"))

    def start(self) -> None:
        if self.started:
            return
        self.started = True
        self.bus.start()
        self.runtime.startup()

    def stop(self) -> None:
        self.bus.stop()
        self.runtime.close()
        self.started = False


_services: dict[Path, Services] = {}
_services_lock = threading.Lock()


def services(store) -> Services:
    key = Path(store.root).resolve()
    with _services_lock:
        found = _services.get(key)
        if found is None:
            found = _services[key] = Services(store)
        return found


def start(store) -> Services:
    registry.load_builtin()
    found = services(store)
    found.start()
    return found


def stop(store) -> None:
    with _services_lock:
        found = _services.pop(Path(store.root).resolve(), None)
    if found is not None:
        found.stop()


# ------------------------------------------------------------------ helpers


def _decode_png(data_url: Any) -> bytes:
    if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,"):
        raise Problem(422, tr("截图必须是 PNG 数据"), code="WORKFLOW_BAD_SNIP")
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Problem(422, tr("截图必须是 PNG 数据"), code="WORKFLOW_BAD_SNIP") from exc
    if not raw.startswith(PNG_MAGIC):
        raise Problem(422, tr("截图必须是 PNG 数据"), code="WORKFLOW_BAD_SNIP")
    return raw


def _store_snips(svc: Services, run_id: str, snips: Any) -> list[str]:
    if not snips:
        return []
    if not isinstance(snips, list):
        raise Problem(422, tr("截图必须是 PNG 数据"), code="WORKFLOW_BAD_SNIP")
    target = svc.runtime.tree_dir(run_id) / "snips"
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for data_url in snips:
        raw = _decode_png(data_url)
        path = target / f"snip-{time.time_ns()}-{len(paths)}.png"
        path.write_bytes(raw)
        paths.append(str(path))
    return paths


def _dict_body(body: JsonBody) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise Problem(422, tr("请求内容必须是对象"), code="WORKFLOW_BAD_BODY")
    return body


def _definition_shape(defn) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    children = {}
    for child in defn.graphs.values():
        if child.parent_node:
            children.setdefault(child.parent_node, []).append(child)
    specs = {graph.name: {n.id: n for n in graph.nodes} for graph in defn.graphs.values()}
    above = {name: graph for graph in defn.graphs.values() for name in specs[graph.name]}
    # Replace a hidden fan-out with the entry of its subgraph. The exits of the
    # subgraph connect to the node that the parent resumes at after the join.
    def destinations(graph, spec):
        targets = list(dict.fromkeys([spec.next, *spec.routes] if spec.route else [spec.next]))
        for target in targets:
            if not target or target == END:
                if graph.parent_node and (not spec.hidden or not spec.routes or target == END):
                    yield from destinations(above[graph.parent_node], specs[above[graph.parent_node].name][graph.parent_node])
            elif target in children:
                for child in children[target]:
                    # One that began earlier is only joined here.
                    yield (graph, target) if child.started_by else (child, child.entry)
            else:
                yield graph, target

    def visible_successors(graph, spec):
        seen = set()
        todo = list(destinations(graph, spec))
        while todo:
            owner, key = todo.pop(0)
            if (owner.name, key) in seen:
                continue
            seen.add((owner.name, key))
            node = specs[owner.name].get(key)
            if node and node.hidden:
                todo.extend(destinations(owner, node))
            elif node and key != spec.id:
                yield key

    def in_order():
        """Every step, those of a graph that began earlier before the step where it is joined."""
        for graph in defn.graphs.values():
            for n in graph.nodes:
                for child in children.get(n.id, ()):
                    if child.started_by:
                        yield from child.nodes
                yield n

    steps = list(dict.fromkeys(n.id for stage in defn.stages for n in in_order() if n.stage == stage.id and not n.hidden))
    order = {key: i for i, key in enumerate(steps)}
    listed: set[str] = set()
    for graph in defn.graphs.values():
        for spec in graph.nodes:
            if spec.hidden or spec.id in listed:
                continue
            listed.add(spec.id)
            edges = list(dict.fromkeys([*visible_successors(graph, spec),
                                        *(g.entry for g in defn.graphs.values() if g.started_by == spec.id)]))
            back = [k for k in edges if order.get(k, 0) < order.get(spec.id, 0)]
            nodes.append({"id": spec.id, "label": spec.label, "stage": spec.stage, "by": spec.by, "when": list(spec.when),
                          "saves": spec.saves, "redo": spec.redo, "canReview": spec.review is not None,
                          "skills": list(spec.skills), "hears": list(spec.hears), "exports": spec.exports, "returnsTo": back,
                          "nextNodes": [k for k in edges if k not in back]})
    return {
        "id": defn.id, "version": defn.version, "domain": defn.domain, "label": defn.label, "summary": defn.summary,
        "paid": defn.package is not None, "target": defn.target, "needs": [list(group) for group in defn.needs],
        "targetNeeds": [list(group) for group in defn.target_needs], "options": dict(defn.options),
        "stages": [{"id": s.id, "label": s.label} for s in defn.stages],
        "nodes": nodes, "keyStops": sorted(defn.key_stops), "everyStops": sorted(defn.every_stops),
    }


def _glb_names(path: str | None) -> tuple[set[str], set[str]]:
    """Node and material names of a GLB (read from its JSON chunk), for validating edit targets."""
    if not path or not Path(path).is_file():
        return set(), set()
    with open(path, "rb") as handle:
        header = handle.read(20)
        if len(header) < 20 or header[:4] != b"glTF":
            return set(), set()
        length = int.from_bytes(header[12:16], "little")
        body = json.loads(handle.read(length))
    return ({n["name"] for n in body.get("nodes", []) if n.get("name")},
            {m["name"] for m in body.get("materials", []) if m.get("name")})


def _edits_module():
    from . import edits

    return edits


def _contains_path(value: Any, wanted: str) -> bool:
    if isinstance(value, str):
        return value == wanted
    if isinstance(value, dict):
        return any(_contains_path(v, wanted) for v in value.values())
    if isinstance(value, list):
        return any(_contains_path(v, wanted) for v in value)
    return False


def resolve_run_file(svc: Services, run: dict[str, Any], raw: str) -> Path:
    """A file below the run tree's folder, or an input file recorded for the run. Anything else is a 404."""
    missing = Problem(404, tr("找不到这个文件"), code="WORKFLOW_FILE_NOT_FOUND")
    if not raw or "\x00" in raw:
        raise missing
    base = svc.runtime.tree_dir(run["run_id"]).resolve()
    candidate = Path(raw)
    try:
        if candidate.is_absolute():
            target = candidate.resolve()
            inputs = (Path(svc.store.root) / "workflow_inputs").resolve()
            root_run = svc.records.run(run["root_run_id"]) or run
            allowed = target.is_relative_to(base) or (
                target.is_relative_to(inputs) and _contains_path(root_run.get("input"), str(candidate))
            )
        else:
            if ".." in candidate.parts:
                raise missing
            target = (base / candidate).resolve()
            allowed = target.is_relative_to(base)
    except (OSError, ValueError) as exc:
        raise missing from exc
    if not allowed or not target.is_file():
        raise missing
    return target


def _callback_failure() -> Problem:
    return Problem(401, tr("请求未通过验证"))


# ------------------------------------------------------------------ routers


def create_router(store) -> APIRouter:
    router = APIRouter(prefix="/workflow")
    svc = services(store)
    runtime, records = svc.runtime, svc.records

    def detail(run_id: str) -> dict[str, Any]:
        return {"run": runtime.detail(run_id)}

    def selected_agent() -> str | None:
        return ai.list_programs(store)["activeCli"]

    @router.get("/definitions")
    def definitions():
        return {"definitions": [_definition_shape(d) for d in registry.all()]}

    @router.get("/definitions/{workflow}")
    def definition(workflow: str):
        """One workflow by its id. Of a paid one it is what its public part says; nothing is opened."""
        return {"definition": _definition_shape(registry.get(workflow))}

    @router.get("/defaults")
    def get_defaults():
        return {"defaults": policy_rules.load_defaults(records)}

    @router.put("/defaults")
    def put_defaults(body: JsonBody):
        return {"defaults": policy_rules.save_defaults(records, _dict_body(body))}

    @router.get("/providers")
    def get_providers():
        return {"providers": provider_login.overview(store)}

    @router.post("/providers/{provider}/check")
    def check_provider(provider: str):
        if provider not in provider_login.SITES:
            raise Problem(404, tr("没有这个建模网站"), code="WORKFLOW_PROVIDER_UNKNOWN")
        provider_login.check(store, provider, fresh=True)
        return {"providers": provider_login.overview(store)}

    def channels_shape() -> dict[str, Any]:
        shape = channel_settings.load_channels(records)
        shape["desktop"]["available"] = svc.desktop.available()
        return {"channels": shape}

    @router.get("/channels")
    def get_channels():
        return channels_shape()

    @router.put("/channels")
    def put_channels(body: JsonBody):
        channel_settings.save_channels(store, records, _dict_body(body))
        return channels_shape()

    @router.post("/channels/{channel}/test")
    def test_channel(channel: str):
        if channel not in TESTABLE:
            raise Problem(404, tr("没有这个通知渠道"), code="WORKFLOW_CHANNEL_UNKNOWN")
        target = svc.desktop if channel == "desktop_os" else svc.webhook
        if not target.ready():
            return {"ok": False, "error": tr("这个渠道还没有启用或没有配置好")}
        message = {
            "event": "test", "runId": "", "interruptId": None, "domain": "", "nodeId": None,
            "title": tr("测试通知"), "summary": tr("通知渠道工作正常"), "link": "", "createdAt": time.time(),
        }
        try:
            target.send(message)  # type: ignore[arg-type]
        except ChannelError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True}

    @router.post("/presence")
    def presence(body: JsonBody):
        svc.bus.presence(bool(_dict_body(body).get("focused")))
        return {"ok": True}

    @router.get("/desktop/pending")
    def desktop_pending(after: str = "0"):
        return {"messages": svc.desktop.pending(after)}

    @router.post("/desktop/{item_id}/ack")
    def desktop_ack(item_id: str, body: Annotated[dict[str, Any] | None, Body()] = None):
        clicked = bool((body or {}).get("clicked")) if isinstance(body, dict) else False
        return {"ok": svc.desktop.ack(item_id, clicked)}

    @router.get("/vfx/finished")
    def finished_vfx():
        from .vfx_steps.library import finished

        return finished(store, records, projects.resolve_read_project(store))

    @router.get("/runs")
    def list_runs(domain: str | None = None, workflow: str | None = None, limit: int = Query(50, ge=1, le=200)):
        project = projects.resolve_read_project(store)
        runs = records.runs(project=project, domain=domain, workflow=workflow, limit=limit, open_first=True)
        summaries = []
        for run in runs:
            entry = runtime.summary(run)
            # Older composers shortened the title but kept the request. Only the local list
            # needs the rest of that text. Never expose arbitrary form inputs or change a saved title.
            prompt = (run.get("input") or {}).get("prompt") if not entry["paid"] else None
            if isinstance(prompt, str) and entry["title"] and prompt != entry["title"] and prompt.startswith(entry["title"]):
                entry["requestText"] = prompt
            summaries.append(entry)
        return {"runs": summaries}

    @router.post("/runs")
    def start_run(body: JsonBody):
        data = _dict_body(body)
        known = {"workflow", "input", "title", "policy"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise Problem(422, tr("{where} 有不认识的字段：{fields}。可用字段：{allowed}。", where="body", fields=", ".join(unknown),
                                  allowed=", ".join(sorted(known))), code="WORKFLOW_BAD_BODY")
        workflow = data.get("workflow")
        if not isinstance(workflow, str):
            raise Problem(422, tr("缺少工作流类型"), code="WORKFLOW_BAD_BODY")
        given = data.get("policy")
        policy = None
        if given is not None:
            policy = {**policy_rules.default_policy(records, workflow), **_dict_body(given)}
        run = runtime.start(workflow, data.get("input") or {}, title=data.get("title"), policy=policy)
        return detail(run["run_id"])

    @router.post("/runs/{run_id}/again")
    def start_again(run_id: str, body: Again | None = None):
        return detail(runtime.start_again(run_id, selected_agent(), body.input if body else None)["run_id"])

    @router.get("/runs/{run_id}")
    def get_run(run_id: str):
        return detail(run_id)

    @router.delete("/runs/{run_id}")
    def delete_run(run_id: str):
        runtime.delete(run_id)
        return {"ok": True}

    @router.post("/runs/{run_id}/resume")
    def resume(run_id: str, body: JsonBody):
        decision = dict(_dict_body(body))
        runtime._need(run_id)
        snips = _store_snips(svc, run_id, decision.pop("viewportSnips", None))
        if snips:
            decision["viewportSnips"] = snips
        runtime.resume(run_id, decision, "in_app")
        return detail(run_id)

    @router.put("/runs/{run_id}/policy")
    def put_policy(run_id: str, body: JsonBody):
        runtime.set_policy(run_id, _dict_body(body))
        return detail(run_id)

    @router.post("/runs/{run_id}/recover")
    def recover(run_id: str):
        runtime.recover(run_id, selected_agent())
        return detail(run_id)

    @router.post("/runs/{run_id}/cancel")
    def cancel(run_id: str):
        runtime.cancel(run_id)
        return detail(run_id)

    @router.post("/runs/{run_id}/rollback")
    def rollback(run_id: str, body: GoBack):
        runtime.rollback(run_id, node_id=body.nodeId, checkpoint_id=body.checkpointId,
                         said=body.said.model_dump() if body.said else None)
        return detail(run_id)

    @router.get("/runs/{run_id}/timing")
    def run_timing(run_id: str):
        return runtime.timing(run_id)

    @router.get("/runs/{run_id}/screenings")
    def run_screenings(run_id: str):
        return runtime.screenings(run_id)

    @router.get("/runs/{run_id}/vfx/{interrupt_id}")
    def review_effect(run_id: str, interrupt_id: str, together: bool = False):
        """Resolve only the effect shown by this pending request. The client supplies no file or layer names."""
        from .vfx_steps import steps

        run = runtime._need(run_id)
        record = records.interrupt(interrupt_id)
        if (run["workflow_id"] != "vfx.standard" or not record or record["run_id"] != run_id
                or record["status"] != "pending" or record["payload"]["kind"] != "viewport_review"):
            raise Problem(404, tr("找不到这个文件"), code="WORKFLOW_FILE_NOT_FOUND")
        data = record["payload"]["data"]
        if not isinstance(data.get("file"), str) or not data.get("effect"):
            raise Problem(404, tr("找不到这个文件"), code="WORKFLOW_FILE_NOT_FOUND")
        path = resolve_run_file(svc, run, data["file"])
        state = run["input"] if run["graph"] == "component" else {}
        if together and state.get("renderParts"):
            for ref in state["renderParts"]["sources"].values():
                resolve_run_file(svc, run, ref["file"])
        result = steps.stage_bytes(state, path, together, expected=data.get("fileSha256"))
        return Response(result, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    @router.get("/runs/{run_id}/vfx-trial/{version}")
    def trial_effect(run_id: str, version: int, clip: str):
        """Only a component still at its own gate, including a stopped gate in playback history."""
        from .vfx_steps import steps

        run = runtime._need(run_id)
        if (run["workflow_id"] != "vfx.standard" or run["graph"] != "component" or not run["parent_run_id"]
                or run["current_node"] != "component_confirm" or run["status"] not in ("waiting_human", "cancelled")):
            raise Problem(409, tr("当前组件版本已改变，无法试合成"), code="VFX_COMPONENT")
        parent = runtime._need(run["parent_run_id"])
        if (parent["workflow_id"] != run["workflow_id"] or parent["current_node"] != "wait_components"
                or not any(child["run_id"] == run_id for child in runtime._latest_children(parent["run_id"]))):
            raise Problem(409, tr("当前组件版本已改变，无法试合成"), code="VFX_COMPONENT")
        waiting = runtime._graph(parent).get_state(runtime._config(parent["run_id"]))
        if run["parent_interrupt_id"] not in {item.id for item in waiting.interrupts}:
            raise Problem(409, tr("当前组件版本已改变，无法试合成"), code="VFX_COMPONENT")
        draft = runtime._graph(run).get_state(runtime._config(run_id)).values
        result = steps.trial(waiting.values, draft, run["component_id"], version, clip)
        return Response(result, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})

    @router.get("/runs/{run_id}/outputs")
    def run_outputs(run_id: str, nodes: str = ""):
        wanted = [n for n in nodes.split(",") if n.strip()]
        return {"outputs": runtime.node_outputs(run_id, [n.strip() for n in wanted])}

    @router.get("/runs/{run_id}/files/{path:path}")
    def run_file(run_id: str, path: str):
        run = runtime._need(run_id)
        target = resolve_run_file(svc, run, path)
        return FileResponse(target, media_type=mimetypes.guess_type(target.name)[0] or "application/octet-stream")

    @router.get("/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request, after: int = 0, wait: float = 0.0):
        runtime._need(run_id)
        root = runtime._root(run_id)
        if "text/event-stream" in (request.headers.get("accept") or ""):
            last = request.headers.get("last-event-id")
            start_after = int(last) if last and last.isdigit() else after
            return StreamingResponse(_sse(runtime, root, start_after, request), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        return await _long_poll(runtime, root, after, min(max(wait, 0.0), MAX_WAIT_S))

    _edit_routes(router, svc)
    package_api.add_routes(router, runtime)
    return router


async def _long_poll(runtime: WorkflowRuntime, root: str, after: int, wait: float) -> dict[str, Any]:
    with runtime.subscribe(root) as queue:
        clock = asyncio.get_running_loop().time
        until = clock() + wait
        events = await asyncio.to_thread(runtime.events, root, after, 500)
        # An event is announced shortly after it can be read, so the caller may be woken by one it already has.
        while not events and (left := until - clock()) > 0:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(queue.get(), left)
            events = await asyncio.to_thread(runtime.events, root, after, 500)
    return {"events": events, "lastSeq": events[-1]["seq"] if events else after}


def _frame(event: dict[str, Any]) -> bytes:
    return f"id: {event['seq']}\nevent: {event['kind']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n".encode()


async def _sse(runtime: WorkflowRuntime, root: str, after: int, request: Request):
    """Replays what is stored after `after`, then streams live. Subscribing comes first, so nothing falls between."""
    sent = after
    with runtime.subscribe(root) as queue:
        while True:
            backlog = await asyncio.to_thread(runtime.events, root, sent, 500)
            for event in backlog:
                sent = event["seq"]
                yield _frame(event)
            if len(backlog) == 500:
                continue
            break
        idle = 0.0
        while not await request.is_disconnected():
            try:
                event = await asyncio.wait_for(queue.get(), 0.5)
            except asyncio.TimeoutError:
                idle += 0.5
                if idle >= KEEPALIVE_S:
                    idle = 0.0
                    yield b": keepalive\n\n"
                continue
            idle = 0.0
            if event["seq"] > sent:
                sent = event["seq"]
                yield _frame(event)


def _propose_edits(ctx: Any, data: dict, nodes: set[str], materials: set[str]) -> dict:
    """`data`: the wish as `text`, the names picked as `selection`, and `picture`, what the person has in view, as a PNG data URL."""
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise Problem(422, tr("没有需要应用的修改"), code="WORKFLOW_NO_EDITS")
    picture = _decode_png(data.get("picture"))

    def check(raw: dict) -> dict:
        proposals = raw.get("ops", [])
        if not isinstance(proposals, list) or any(not isinstance(op, dict) or op.get("layerPath") for op in proposals):
            raise ValueError("Return an array of edit records without external file paths")
        try:
            ops = _edits_module().clean_ops(proposals, node_names=nodes, materials=materials)
        except Problem as exc:
            raise ValueError(str(exc)) from exc
        if any(op.get("status") == "reconfirm" for op in ops):
            raise ValueError("Use only names present on the model")
        return {"ops": [{**op, "by": "agent"} for op in ops]}

    instruction = (
        "Propose small edits to a finished 3D model. Do not modify the model or call external tools. "
        "Use only the listed part and material names. A part edit targets {part: name} with params "
        "translate [x,y,z] in metres, rotate [x,y,z,w] quaternion, scale [x,y,z] or mirrorCopy boolean. "
        "Texture edits target {material: name, slot: baseColor} with strokes. Never supply layerPath.\n"
        "view.png is the model as the person has it in view, with the edits made so far; the selected part is framed.\n"
        f"Parts: {sorted(nodes)}\nMaterials: {sorted(materials)}\n"
        f"Selection: {json.dumps(data.get('selection'), ensure_ascii=False)}\nRequest: {text.strip()}\n"
        'Answer {"ops": [...]}; each op has id, tool (part|texture|joint), by "agent", enabled true, label, target, params.'
    )
    return ai.ask(ctx, instruction, check, files={"view.png": picture}, agent=True).value


def _edit_routes(router: APIRouter, svc: Services) -> None:
    runtime, records = svc.runtime, svc.records

    def ops_of(run_id: str) -> list[dict[str, Any]]:
        body = records.edits(runtime._root(run_id))
        return body.get("edits", []) if isinstance(body, dict) else body

    def assembly_of(run_id: str) -> dict[str, Any]:
        run = runtime._need(runtime._root(run_id))
        graph = runtime._graph(run)
        state = graph.get_state(runtime._config(run["run_id"])).values
        return state.get("assembly") or {}

    def model_path(run_id: str) -> str | None:
        """What the records apply to: the assembly without the touch-up that is already baked in."""
        assembly = assembly_of(run_id)
        return applied_edits.base_model(assembly) or assembly.get("glbPath")

    def model_names(run_id: str) -> tuple[set[str], set[str]]:
        return _glb_names(model_path(run_id))

    @contextmanager
    def open_run_model(run_id: str) -> Iterator[Path]:
        path = model_path(run_id)
        if not path or not Path(path).is_file():
            raise Problem(409, tr("这个运行还没有装好的模型"), code="WORKFLOW_NO_MODEL")
        yield Path(path)

    _inspect_routes(router, "/runs/{run_id}/edits", open_run_model, svc.store.stage)

    def shape(run_id: str, ops: list[dict[str, Any]]) -> dict[str, Any]:
        assembly = assembly_of(run_id)
        return {"edits": ops, "rerunFrom": _edits_module().rerun_from(ops) if ops else None,
                **({"applied": True} if applied_edits.applied(assembly) else {}),
                **({"baseModel": True} if applied_edits.base_model(assembly) else {})}

    @router.get("/runs/{run_id}/edits/model")
    def edits_model(run_id: str):
        with open_run_model(run_id) as path:
            return FileResponse(path, media_type="model/gltf-binary")

    @router.get("/runs/{run_id}/edits")
    def get_edits(run_id: str):
        runtime._need(run_id)
        return shape(run_id, ops_of(run_id))

    @router.put("/runs/{run_id}/edits")
    def put_edits(run_id: str, body: JsonBody):
        runtime._need(run_id)
        nodes, materials = model_names(run_id)
        ops = _edits_module().clean_ops(_dict_body(body).get("edits") or [], node_names=nodes, materials=materials)
        records.put_edits(runtime._root(run_id), ops)
        return shape(run_id, ops)

    @router.post("/runs/{run_id}/edits/apply")
    def apply_edits(run_id: str):
        runtime._need(run_id)
        root = runtime._root(run_id)
        enabled = [op for op in ops_of(run_id) if op.get("enabled", True)]
        target = applied_edits.rerun_from(assembly_of(run_id), enabled, _edits_module().rerun_from)
        if target is None:
            raise Problem(422, tr("没有需要应用的修改"), code="WORKFLOW_NO_EDITS")
        runtime.rollback(root, node_id=target)
        return {"run": runtime.detail(root), "rerunFrom": target}

    @router.post("/runs/{run_id}/edits/agent")
    def propose_edits(run_id: str, body: JsonBody):
        data = _dict_body(body)
        runtime._need(run_id)
        nodes, materials = model_names(run_id)
        return runtime.run_step(run_id, "edit_agent", lambda: _propose_edits(gates.context(), data, nodes, materials))

    @router.post("/edits/layer")
    def upload_layer(body: JsonBody):
        data = _dict_body(body)
        owner = str(data.get("runId") or data.get("assetId") or "layer")
        path = Path(_edits_module().save_layer(svc.store, owner, data.get("dataUrl")))
        return {"layerPath": str(path), "layerUrl": f"/workflow/edits/layers/{path.parent.name}/{path.name}"}

    @router.get("/edits/layers/{owner}/{name}")
    def layer_file(owner: str, name: str):
        """A saved paint layer, for the touch-up stage to draw; only files `save_layer` wrote are served."""
        base = (Path(svc.store.root) / "workflow_edits").resolve()
        target = (base / owner / name).resolve()
        if not LAYER_NAME.fullmatch(name) or target.parent.parent != base or not target.is_file():
            raise Problem(404, tr("找不到这张图层"), code="WORKFLOW_LAYER_NOT_FOUND")
        return FileResponse(target, media_type="image/png")


def _inspect_routes(router: APIRouter, prefix: str, open_model: Callable[[str], Any], stage: Path) -> None:
    """What the shape and bend tools show before a person picks anything: blurred edges, joints that tear, fixes."""

    def owner_of(params: dict[str, str]) -> str:
        return next(iter(params.values()))

    @router.get(prefix + "/inspect/edges")
    def inspect_edges(request: Request, part: str):
        from . import shape

        with open_model(owner_of(request.path_params)) as path:
            return {"edges": shape.soft_edges(path, part)}

    @router.get(prefix + "/inspect/bend")
    def inspect_bend(request: Request):
        from . import bend

        with open_model(owner_of(request.path_params)) as path:
            return {"joints": bend.find_stretch(path)}

    @router.post(prefix + "/inspect/bend/fixes")
    def inspect_bend_fixes(request: Request, body: JsonBody):
        from . import bend

        joint = _dict_body(body).get("joint")
        if not isinstance(joint, str) or not joint:
            raise Problem(422, tr("请先选一个关节"), code="WORKFLOW_BAD_BODY")
        with open_model(owner_of(request.path_params)) as path, tempfile.TemporaryDirectory(dir=stage) as folder:
            found = bend.fixes(path, joint, Path(folder))
            for row in found:
                picture = Path(row.pop("previewPath"))
                row["previewDataUrl"] = "data:image/png;base64," + base64.b64encode(picture.read_bytes()).decode()
        return {"fixes": found}


def create_asset_router(store) -> APIRouter:
    """Touch-up of a model in the library (no run): `/assets/{id}/edits`."""
    router = APIRouter()
    svc = services(store)

    def key(asset_id: str) -> str:
        store.asset(asset_id)
        return f"asset:{asset_id}"

    def open_asset_model(asset_id: str):
        store.asset(asset_id)
        return store.open_asset_path(asset_id, purpose="internal")

    _inspect_routes(router, "/assets/{asset_id}/edits", open_asset_model, store.stage)

    @router.get("/assets/{asset_id}/edits")
    def get_asset_edits(asset_id: str):
        ops = svc.records.edits(key(asset_id))
        return {"edits": ops, "rerunFrom": None}

    @router.put("/assets/{asset_id}/edits")
    def put_asset_edits(asset_id: str, body: JsonBody):
        owner = key(asset_id)
        glb = store.asset_path(asset_id)
        nodes, materials = _glb_names(str(glb) if glb else None)
        ops = _edits_module().clean_ops(_dict_body(body).get("edits") or [], node_names=nodes, materials=materials)
        svc.records.put_edits(owner, ops)
        return {"edits": ops, "rerunFrom": None}

    @router.post("/assets/{asset_id}/edits/agent")
    def propose_asset_edits(asset_id: str, body: JsonBody):
        with open_asset_model(asset_id) as path:
            nodes, materials = _glb_names(str(path))
        return _propose_edits(ai.Outside(store), _dict_body(body), nodes, materials)

    @router.post("/assets/{asset_id}/edits/apply")
    def apply_asset_edits(asset_id: str):
        ops = [op for op in svc.records.edits(key(asset_id)) if op.get("enabled", True)]
        if not ops:
            raise Problem(422, tr("没有需要应用的修改"), code="WORKFLOW_NO_EDITS")
        result = _edits_module().apply_to_asset(store, asset_id, ops)
        # Applied ops now live in the new version; only those that found no target stay pending on the original.
        svc.records.put_edits(key(asset_id), [op for op in ops if op.get("id") in set(result.get("reconfirm") or [])])
        return result

    return router


def create_webhook_router(store) -> APIRouter:
    """`POST /workflow/webhooks/custom`: no bearer token; the HMAC signature and the one-time action token decide."""
    router = APIRouter()
    svc = services(store)

    @router.post("/workflow/webhooks/custom")
    async def callback(request: Request):
        # Nobody has signed in here: stop reading at the limit instead of buffering whatever arrives.
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_CALLBACK_BYTES:
                raise _callback_failure()
        body = bytes(body)
        return await asyncio.to_thread(_handle_callback, svc, body, request.headers)

    return router


def _handle_callback(svc: Services, body: bytes, headers) -> dict[str, Any]:
    records = svc.records
    secret = channel_settings.webhook_secret(records)
    signature = headers.get("x-assetstudio-signature")
    if len(body) > MAX_CALLBACK_BYTES or not verify_signature(
        secret, headers.get("x-assetstudio-timestamp"), body, signature, window_s=CALLBACK_WINDOW_S
    ):
        raise _callback_failure()
    if records.add_dispatch(f"callback:{signature}", "webhook", "callback") is None:
        raise Problem(409, tr("这个回调已经处理过了"), code="WORKFLOW_CALLBACK_REPLAY")
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise _callback_failure() from exc
    if not isinstance(data, dict) or not isinstance(data.get("interruptId"), str):
        raise _callback_failure()
    interrupt_id = data["interruptId"]
    if not check_token(records, interrupt_id, data.get("actionToken")):
        raise _callback_failure()
    record = records.interrupt(interrupt_id)
    decision = {name: data[name] for name in CALLBACK_FIELDS if name in data}
    decision["interruptId"] = interrupt_id
    svc.runtime.resume(record["run_id"], decision, "webhook")
    return {"ok": True}
