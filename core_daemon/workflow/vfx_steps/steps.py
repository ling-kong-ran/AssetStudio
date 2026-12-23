"""Steps of the VFX workflow: design, draw its textures, look at it, let a person confirm it, deliver it.

Whatever a decision may be refused for is refused in `validate_*`, before it is recorded; `apply_*` only turns it into
state and names the next step, and `route` only reads that name.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from ... import media, vfx_textures
from ...i18n import tr
from ...store import Problem
from ...vfx import api, design as planning, gas, item as effects, measure, review
from ...vfx.compile import compile_design
from .. import gates
from ..types import InterruptRequest, ResumeDecision


COMPARE = ("Bring the current state closer to the reference. Compare every pair of pictures and correct the differences, the largest first: "
           "what is missing, what is too much, where it is, how large, how bright, which colour, and when. The request wins where it differs from the reference.")
ALONE = 1  # corrections against a reference video without a person: a round takes as long as the first design
FOUND = "media-channel"  # under which a run that began without anyone to draw notes whom it found and asked last
TOGETHER = 4  # paid pictures under way at once: more run into the limits of the usual accounts


def _side_by_side(tasks) -> list[Any]:
    """Runs the tasks at the same time and returns their results in order. After a failure or a stop no further one begins,
    and the first failure is raised once those under way are finished: what was paid for is kept for the next try."""
    failed = threading.Event()

    def run(task):
        if failed.is_set():
            return None
        try:
            return task()
        except BaseException:
            failed.set()
            raise

    with ThreadPoolExecutor(max(1, len(tasks)), thread_name_prefix="vfx-assets") as pool:
        running = [pool.submit(copy_context().run, run, task) for task in tasks]
    return [future.result() for future in running]


def _stop() -> dict[str, str]:
    return {"action": "abort", "label": tr("放弃"), "style": "danger"}


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def pack(store, graph: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A checked design without the bytes of its textures, and where these lie."""
    graph, textures = copy.deepcopy(graph), {}
    for name, entry in (graph.get("textures") or {}).items():
        if "url" in entry:
            made = vfx_textures.import_vfx_texture(store, image_base64=entry.pop("url"), prompt=entry["prompt"])
            entry["textureId"] = made["textureId"]
            textures[name] = {key: made[key] for key in ("path", "textureId", "source", "prompt")}
    return graph, textures


def whole(state: dict[str, Any], *, undrawn: bool = False) -> dict[str, Any]:
    """The design with its textures, as it is compiled and delivered. `undrawn`: some may still have to be drawn."""
    graph = copy.deepcopy(state["graph"])
    for name, entry in (graph.get("textures") or {}).items():
        made = (state.get("textures") or {}).get(name)
        if made is None:
            if undrawn:
                continue
            raise Problem(422, tr("贴图 {name} 还没有画好，请回到贴图步骤", name=name), code="VFX_TEXTURE")
        entry.update(textureId=made["textureId"], url=vfx_textures.data_url(Path(made["path"]).read_bytes()))
    return api.checked(planning.with_blanks(graph) if undrawn else graph)


def version(state: dict[str, Any]) -> str:
    return _digest(state["effect"], state["graph"], {k: v["textureId"] for k, v in (state.get("textures") or {}).items()})


def _visible(graph: dict[str, Any]) -> list[dict[str, Any]]:
    return [layer for layer in graph["layers"] if layer.get("visible", True)]


def _rounds(state: dict[str, Any], node: str) -> dict[str, int]:
    return {**(state.get("rounds") or {}), node: (state.get("rounds") or {}).get(node, 0) + 1}


def _check_rounds(state: dict[str, Any], node: str) -> None:
    limit = int(gates.context().policy()["maxRework"])
    if (state.get("rounds") or {}).get(node, 0) >= limit:
        raise Problem(422, tr("这一步已经返工 {n} 次，达到设置的上限。可以调高返工上限，或使用当前版本", n=limit), code="WORKFLOW_REWORK_LIMIT")


def _note(decision: ResumeDecision) -> str:
    return (decision.get("note") or "").strip()


# ----------------------------------------------------------------------------------------------------------- design
def _pictures(state: dict[str, Any]) -> list[planning.Picture]:
    """What the model sees: the references and, once there is one, the current state, next to the same moment of the
    reference where a video gives one."""
    seen = (state.get("preview") or {}) if state.get("graph") else {}
    pairs, out = seen.get("pairs") or [], []
    for i, row in enumerate(state.get("pictures") or [], 1):
        if row["seconds"] is None:
            out.append((f"REFERENCE {i}", row["path"]))
        elif not pairs:
            out.append((f"REFERENCE at {row['seconds']:g} s", row["path"]))
    out += [(f"{row['seconds']:g} s: above REFERENCE, below CURRENT", row["path"]) for row in pairs]
    if not pairs:
        out += [(f"CURRENT at {row['seconds']:g} s", row["path"]) for row in seen.get("moments") or []]
    return [planning.Picture(label, Path(path).read_bytes()) for label, path in out]


def _measured(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The moments of a reference video in numbers and, once there is a current state, the same moments of that."""
    pairs = (state.get("preview") or {}).get("pairs") if state.get("graph") else None
    if pairs:
        return [{"seconds": row["seconds"], **row["measured"]} for row in pairs]
    return [{"seconds": row["seconds"], "reference": measure.picture(Image.open(row["path"]))}
            for row in state.get("pictures") or [] if row["seconds"] is not None]


def _channel(state: dict[str, Any], tasks: Sequence[str] = ()) -> str:
    """Who draws the pictures of this run. A run without anyone looks again, as the person was told to set one up. It keeps
    whom it found as long as that one may have made one of these pictures (`tasks`): another one would draw, and charge
    for, that picture again."""
    ctx = gates.context()
    if state["mediaChannel"] != "default":
        return state["mediaChannel"]
    found = (ctx.records.once_get(ctx.run_id, FOUND) or {}).get("value")
    if found and any(media.asked(ctx, found, task) for task in tasks):
        return found
    return media.image_route(ctx.store)


def _lacking(state: dict[str, Any]) -> list[str]:
    """What the next step will stop for as things are now, in words."""
    undrawn = len((state["graph"].get("textures") or {}).keys() - (state.get("textures") or {}).keys())
    return [*([str(vfx_textures.nobody_draws(undrawn))] if undrawn and _channel(state) == "default" else []),
            *planning.unsimulated(state["graph"])]


def design(state: dict[str, Any]) -> dict[str, Any]:
    ctx = gates.context()
    current, change = state.get("graph"), (state.get("change") or "").strip()
    if current and not change:
        whole(state, undrawn=True)
        return {"plan": {"planner": "given", "notices": [], "beats": [], "view": None}, "goto": ""}
    pictures, view = _pictures(state), (state.get("plan") or {}).get("view")
    filmed = view is None and any(row["seconds"] is not None for row in state.get("pictures") or [])

    channel, card = _channel(state), gas.obstacle(again=True)

    def asked(attempt: int) -> None:
        ctx.check_cancelled()
        if attempt:
            ctx.log(tr("方案有不符合格式的地方，退回模型修改（第 {n} 次）", n=attempt))
        elif current:
            ctx.log(tr("正在对照参考修改方案") if change == COMPARE else tr("正在按意见修改方案"))
        else:
            ctx.log(tr("正在按参考和需求设计方案"))
        # Last, so that they stay in sight while the model works.
        if channel == "default":
            ctx.log(tr("没有可用的生图渠道。方案照常设计，里面有要画的贴图时会停在「准备贴图和气体」这一步，请在「AI 渠道」配置生图渠道"))
        if card:
            ctx.log(tr("这台电脑现在不能模拟气体。方案照常设计，里面有要模拟的气体时会停在「准备贴图和气体」这一步：{reason}", reason=str(card)))

    result = api.planned(ctx.store, prompt=state["prompt"], category=state.get("category"), color=state.get("color"),
                         revision=change, previous=current, pictures=pictures,
                         found=[issue["what"] for issue in (state.get("preview") or {}).get("issues") or []] if current else [],
                         measured=_measured(state), view=view, filmed=filmed, on_call=asked)
    graph, drawn = pack(ctx.store, result["graph"])
    names = graph.get("textures") or {}
    kept = {name: made for name, made in (state.get("textures") or {}).items()
            if name in names and names[name].get("textureId") == made["textureId"]}
    textures = {**kept, **drawn}
    ctx.log(tr("方案来自 {planner}", planner=result["model"]))
    return {
        "graph": graph, "textures": textures,
        "effect": {"name": state.get("name") or result["name"], "category": result["category"], "color": result["color"],
                   "description": state["prompt"]},
        "plan": {**{key: result[key] for key in ("planner", "model", "notices", "beats", "skill", "calls")}, "view": view or result["view"]},
        "change": "", "redraw": {}, "goto": "", "passed": False, "approved": "", "delivered": {},
    }


def review_design(state: dict[str, Any]) -> InterruptRequest:
    graph, plan = state["graph"], state["plan"]
    phases = graph["design"]["phases"]
    seconds = sum(p["frames"] * p["repeats"] for p in phases) / 30
    return {
        "kind": "form_confirm", "title": tr("特效方案"),
        "summary": " · ".join([tr("{name}：{layers} 层，{phases} 个阶段，{seconds} 秒", name=state["effect"]["name"], layers=len(_visible(graph)),
                                  phases=len(phases), seconds=f"{seconds:.1f}"), *_lacking(state)]),
        "items": [{"id": layer["id"], "label": layer["name"], "status": "pending", "meta": {"tag": layer["kind"]}} for layer in _visible(graph)],
        "assetId": None,
        "options": [{"action": "approve", "label": tr("就这样做"), "style": "primary"},
                    {"action": "revise", "label": tr("按意见重新设计"), "style": "secondary", "requiresNote": True}, _stop()],
        "data": {"notices": plan["notices"], "planner": plan["planner"], "beats": plan["beats"], "effect": state["effect"], "graph": graph},
    }


def validate_design(decision: ResumeDecision, state: dict[str, Any]) -> None:
    if decision.get("action") == "revise":
        if not _note(decision):
            raise Problem(422, tr("请写下对方案的修改意见"), code="WORKFLOW_NOTE_REQUIRED")
        _check_rounds(state, "design")


def judge_design(state: dict[str, Any]) -> ResumeDecision:
    return {"action": "approve"}


def apply_design(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {"goto": "", "history": [{"node": "design", "decision": "approve"}]}
    return {"change": _note(decision), "goto": "design", "rounds": _rounds(state, "design"),
            "history": [{"node": "design", "decision": "revise"}]}


# --------------------------------------------------------------------------------------------------------- textures
def assets(state: dict[str, Any]) -> dict[str, Any]:
    """Draws the textures and simulates the gas of a design. The two wait for different things, a provider and the graphics
    card of this computer, so they run at the same time."""
    ctx = gates.context()
    graph, made = copy.deepcopy(state["graph"]), dict(state.get("textures") or {})
    entries, redraw, todo = graph.get("textures") or {}, state.get("redraw") or {}, []
    for name, entry in entries.items():
        if name in redraw:
            entry["prompt"] = f"{entry['prompt']} {redraw[name]}"[:600]
        elif name in made:
            continue
        prompt = vfx_textures.texture_prompt(entry["prompt"], vfx_textures.grid_of(graph, name))
        key, refused = "vfx-texture:" + _digest(name, prompt, (state.get("rounds") or {}).get("textures", 0)), 0
        while ctx.marked(f"refused:{key}:{refused}"):
            refused += 1
        todo.append((name, prompt, f"{key}:{refused}"))
    # What stops the step does so before a picture is paid for.
    tasks, names = [task for _, _, task in todo], planning.to_simulate(graph)
    channel = _channel(state, tasks)
    if todo and channel == "default":
        raise vfx_textures.nobody_draws(len(todo))
    gas.check(names, again=True)
    # A request that was cut off may have been billed. One question covers all of them, before anything is sent.
    unsure = [task for task in tasks if media.lost(ctx, channel, task)]
    for number in itertools.count() if unsure else ():
        gates.ask_person({
            "kind": "form_confirm", "title": tr("上次出图中断"), "personOnly": True, "items": [], "assetId": None,
            "summary": tr("有 {n} 张贴图上次发出后没有收到结果，可能已经计费。重新画会再次计费。", n=len(unsure)),
            "options": [{"action": "approve", "label": tr("重新画"), "style": "primary"}, _stop()],
        })
        used = f"redraw:{gates.task_id()}:{number}"
        if ctx.marked(used):
            continue  # LangGraph gives this step its earlier answers again, and that one was about another request
        ctx.mark(used)
        for task in unsure:
            media.forget(ctx, channel, task)
        channel = _channel(state, tasks)  # those pictures tie the run to nobody any more
        if channel == "default":
            raise vfx_textures.nobody_draws(len(todo))
        break
    if todo:
        ctx.records.once_done(ctx.run_id, FOUND, channel)
    turns = threading.Semaphore(TOGETHER)

    def draw(name, prompt, key):
        with turns:
            ctx.check_cancelled()
            ctx.log(tr("正在画贴图 {name}", name=name))
            drawn = media.image(ctx, prompt, (), key, channel=channel)
        try:
            png, width, height = vfx_textures.process_texture_bytes(Path(drawn["path"]).read_bytes())
        except Problem:
            # The picture cannot be used. Running the step again asks for a new one instead of opening it once more.
            ctx.mark("refused:" + key)
            raise
        media.tell(ctx, key, vfx_textures.too_small(drawn, width, height))
        return vfx_textures.archive_texture_png(ctx.store, png, source=channel, prompt=entries[name]["prompt"])

    def simulate():
        for number, name in enumerate(names, 1):
            ctx.check_cancelled()
            ctx.log(tr("正在模拟气体（第 {number} 种，共 {total} 种）", number=number, total=len(names)))
            gas.png(name)

    _, *drawn = _side_by_side([simulate, *(lambda row=row: draw(*row) for row in todo)])
    for (name, _, _), kept in zip(todo, drawn):
        entries[name]["textureId"] = kept["textureId"]
        made[name] = {key: kept[key] for key in ("path", "textureId", "source", "prompt")}
    return {"graph": graph, "textures": {name: made[name] for name in entries}, "redraw": {}, "goto": ""}


def review_textures(state: dict[str, Any]) -> InterruptRequest | None:
    made = state.get("textures") or {}
    if not made:
        return None
    return {
        "kind": "gallery_review", "title": tr("特效贴图"), "summary": tr("共 {n} 张贴图，颜色由特效决定，这里只看形状和明暗", n=len(made)),
        "items": [{"id": name, "label": name, "imagePath": info["path"], "status": "pending", "meta": {"description": info["prompt"]}}
                  for name, info in made.items()],
        "assetId": None,
        "options": [{"action": "approve", "label": tr("使用这些贴图"), "style": "primary"},
                    {"action": "revise", "label": tr("重画打回的贴图"), "style": "secondary"}, _stop()],
        "data": {},
    }


def _rejected(decision: ResumeDecision) -> dict[str, str]:
    return {name: (row.get("note") or "").strip() for name, row in (decision.get("itemDecisions") or {}).items() if row.get("accept") is False}


def validate_textures(decision: ResumeDecision, state: dict[str, Any]) -> None:
    if decision.get("action") != "revise":
        return
    rejected = _rejected(decision)
    if not rejected or not all(rejected.values()):
        raise Problem(422, tr("请给要重画的贴图写下修改说明"), code="WORKFLOW_NOTE_REQUIRED")
    unknown = sorted(set(rejected) - set(state["textures"]))
    if unknown:
        raise Problem(422, tr("没有名为 {name} 的贴图，可用 {names}", name="、".join(unknown), names="、".join(state["textures"])), code="WORKFLOW_BAD_INPUT")
    for name in rejected:
        vfx_textures.grid_of(state["graph"], name)  # a picture that no layer uses, or in two ways, cannot be drawn again
    _check_rounds(state, "textures")


def judge_textures(state: dict[str, Any]) -> ResumeDecision:
    return {"action": "approve"}


def apply_textures(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {"goto": "", "history": [{"node": "textures", "decision": "approve"}]}
    return {"redraw": _rejected(decision), "goto": "textures", "rounds": _rounds(state, "textures"),
            "history": [{"node": "textures", "decision": "revise"}]}


# ---------------------------------------------------------------------------------------------------------- preview
def preview(state: dict[str, Any]) -> dict[str, Any]:
    ctx = gates.context()
    graph = whole(state)
    folder = ctx.new_dir()
    timed = [(row["seconds"], row["path"]) for row in state.get("pictures") or [] if row["seconds"] is not None]
    evidence = review.capture(compile_design(graph, color=state["effect"]["color"]), folder, layers=_visible(graph),
                              beats=state["plan"]["beats"], references=timed, view=state["plan"]["view"], check_cancelled=ctx.check_cancelled, log=ctx.log)
    ctx.log(tr("预览共 {frames} 帧，同时最多 {calls} 次绘制、{volumes} 团气体。最重的一刻：{spent}", frames=evidence["totalFrames"],
               calls=evidence["cost"]["drawCalls"], volumes=evidence["cost"]["volumes"], spent=review.spending(evidence["cost"]["milliseconds"])))
    # <runs>/<run>/<node>/<component>/<n>: the gallery finds the pictures from the folder of the run.
    evidence["folder"] = folder.relative_to(folder.parents[2]).as_posix()
    return {"preview": evidence, "passed": False, "approved": "", "delivered": {}, "goto": ""}


# ---------------------------------------------------------------------------------------------------------- confirm
def confirm(state: dict[str, Any]) -> dict[str, Any]:
    return {}


def review_confirm(state: dict[str, Any]) -> InterruptRequest:
    shown, first = state["preview"], state.get("batchFirst", 0)
    blocked, issues = shown["blocked"], shown["issues"]
    views = (("motion", tr("动态预览"), shown["motionPath"]), ("before", tr("修改前"), state.get("previousMotionPath")),
             ("compare", tr("与参考对照"), shown["comparePath"]),
             ("stage", tr("最强的一刻"), shown["heroPath"]), ("moments", tr("关键时刻"), shown["sheetPath"]),
             ("angles", tr("侧面、俯视与亮背景"), shown["anglesPath"]))
    summary = tr("检查通过") if not issues else tr("检查发现 {n} 处问题", n=len(issues))
    summary += " · " + review.spending(shown["cost"]["milliseconds"])
    options = []
    if not blocked:
        options.append({"action": "approve", "label": tr("首件满意，继续批量制作") if first else tr("效果满意，完成"), "style": "primary"})
    if shown["pairs"]:
        options.append({"action": "review", "label": tr("对照参考再改一轮"), "style": "secondary"})
    if first:
        summary += " · " + tr("首件确认后才会制作余下 {n} 件", n=first - 1)
    return {
        "kind": "viewport_review", "personOnly": bool(first), "title": tr("效果确认"), "summary": summary, "assetId": None,
        "items": [{"id": key, "label": label, "imagePath": path, "status": "pending"} for key, label, path in views if path],
        "options": [*options, {"action": "revise", "label": tr("按意见修改"), "style": "secondary", "requiresNote": True},
                    {"action": "retain", "label": tr("保留草稿，结束本次制作"), "style": "secondary"}, _stop()],
        "data": {"issues": [{**issue, "from": "preview"} for issue in issues], "previewPath": shown["sheetPath"],
                 "frames": shown["keyFrames"], "cost": shown["cost"], "notes": shown["notes"], "effect": state["effect"], "graph": state["graph"]},
    }


def validate_confirm(decision: ResumeDecision, state: dict[str, Any]) -> None:
    action = decision.get("action")
    if action == "approve" and state["preview"]["blocked"]:
        raise Problem(422, tr("预览里什么都看不见，不能作为成品。请写下修改意见，或保留草稿"), code="WORKFLOW_BAD_INPUT")
    if action == "revise":
        if not _note(decision):
            raise Problem(422, tr("请写下修改意见"), code="WORKFLOW_NOTE_REQUIRED")
        _check_rounds(state, "confirm")
    if action == "review":
        if not state["preview"]["pairs"]:
            raise Problem(422, tr("没有参考视频可以对照。请写下修改意见"), code="WORKFLOW_BAD_INPUT")
        _check_rounds(state, "confirm")


def judge_confirm(state: dict[str, Any]) -> ResumeDecision:
    """Without a person a design made here is held against the reference video once: of three measured runs two came clearly
    closer and one stayed as far away. One that was handed over stays as it is. Nobody asks for any further paid design.
    What the checks found is left for the person as doubts."""
    limit = min(ALONE, int(gates.context().policy()["maxRework"]))
    if state["preview"]["pairs"] and state["plan"]["planner"] != "given" and (state.get("rounds") or {}).get("confirm", 0) < limit:
        return {"action": "review"}
    return {"action": "retain" if state["preview"]["blocked"] else "approve"}


def apply_confirm(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    action = decision.get("action")
    if action in ("revise", "review"):
        return {"change": COMPARE if action == "review" else _note(decision), "goto": "design", "rounds": _rounds(state, "confirm"),
                "previousMotionPath": state["preview"]["motionPath"], "history": [{"node": "confirm", "decision": action}]}
    if action == "approve":
        for issue in state["preview"]["issues"]:
            gates.context().doubt({"componentId": issue["layerId"], "what": issue["what"], "tried": 0, "nodeId": "confirm"})
        return {"passed": True, "draft": False, "approved": version(state), "goto": "deliver",
                "history": [{"node": "confirm", "decision": "approve"}]}
    return {"passed": False, "draft": True, "goto": "__end__", "history": [{"node": "confirm", "decision": "retain"}]}


# ---------------------------------------------------------------------------------------------------------- deliver
def deliver(state: dict[str, Any]) -> dict[str, Any]:
    """The effect as a file the workshop and the scenes open, and the packages for the engines that were asked for."""
    from ...presets import paid_export
    from ...vfx import native

    if state["approved"] != version(state):
        raise Problem(409, tr("确认之后特效又有改动，请重新确认"), code="WORKFLOW_BAD_INPUT")
    ctx = gates.context()
    folder = ctx.new_dir()
    item = effects.source({**state["effect"], "graph": whole(state)})
    path = folder / "effect.json"
    path.write_text(json.dumps(item, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    stem, packages = re.sub(r"[^\w-]+", "_", item["name"]).strip("_") or "Effect", []
    for target in state.get("engines") or []:
        ctx.check_cancelled()
        grant = paid_export.authorize_export(ctx.store, target=f"vfx_{target}", vfx_items=[item])
        content = native.package(item, target, licence=grant.licence, licence_until=grant.licence_until, account_code=grant.account_code)
        out = folder / f"{stem}-{target}.zip"
        out.write_bytes(grant.apply_export_bytes(content, family="vfx"))
        packages.append({"target": target, "path": str(out)})
    return {"delivered": {"path": str(path), "file": path.relative_to(folder.parents[2]).as_posix(), "packages": packages}, "goto": ""}


def route(state: dict[str, Any]) -> str | None:
    return state.get("goto") or None
