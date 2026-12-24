"""Child graph "build" (one run per component): `choose` and the shape side, `shape` | `ready` + `picture` + `submit` + `collect`.

The surface side (`uv`, `mat`, `maps`, `partcheck`, `partreview`) is in `surface.py` and re-exported from here, so
`part_nodes()` is the whole graph. The backend is the agent's decision from facts; no rule picks it by shape. A website that
cannot take the task or does not finish it is put to the person, also in a run nobody watches: only their answer, or the
agent's after two poor results, changes who builds the part.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ... import agent_cli, blender, component_sheets, media, provider_login
from ...component_contracts import isolated_contract_payload
from ...delivery_audit import audit_delivery
from ...i18n import tr
from ...motion_edit import _dump_glb, _load_glb
from ...publish import bridge_scripts
from ...store import Problem, file_digest
from .. import gates, pictures
from ..types import InterruptRequest, NodeSpec, ResumeDecision
from . import agent_step, sheets
from .surface import (  # noqa: F401  (re-exported)
    BACKENDS,
    _max_rework,
    apply_mat,
    apply_partcheck,
    apply_partreview,
    approve_redo_abort,
    attempt_of,
    component_id,
    earlier_picture,
    first_glb,
    glb_summary,
    judge_partcheck,
    judge_partreview,
    maps,
    mat,
    part_label,
    part_output,
    partcheck,
    partreview,
    request,
    review_maps,
    review_mat,
    review_partcheck,
    review_partreview,
    review_uv,
    route_mat,
    route_partcheck,
    route_partreview,
    surface_nodes,
    uv,
    validate_partcheck,
    wishes,
)

logger = logging.getLogger(__name__)

CLAIM_WAIT_S = 45.0
# A sign-in that ran out after the check: how long the website's window waits for the person (unattended, attended).
LOGIN_WAIT_MS = (60_000, 300_000)
TOTAL_WAIT_S = 1800.0
LOST_LEASE_S = 90.0
POLL_S = 1.0
MAX_PER_BACKEND = 2
_clock = time.monotonic


# ---------------------------------------------------------------- facts and choose


def _past_scores(ctx: Any) -> dict[str, Any]:
    """Mean review score by backend over the finished part builds of this project."""
    records = getattr(ctx, "records", None)
    if records is None:
        return {}
    totals: dict[str, list[float]] = {}
    for run in records.runs(project=ctx.project_id, domain=ctx.domain, limit=300, parents_only=False):
        out = (run.get("output") or {}).get("output") or {}
        if (
            run.get("graph") != "build"
            or run.get("status") != "completed"
            or not out.get("backend")
        ):
            continue
        score = (out.get("review") or {}).get("score", (out.get("checks") or {}).get("score"))
        if score is not None:
            totals.setdefault(out["backend"], []).append(float(score))
    return {b: {"parts": len(v), "meanScore": round(sum(v) / len(v), 2)} for b, v in totals.items()}


def _attempt_scores(state: dict[str, Any]) -> list[dict[str, Any]]:
    best = state.get("best") or {}
    rows = []
    for part in [best, *best.get("others", [])]:
        if part.get("backend"):
            rows.append(
                {
                    "backend": part["backend"],
                    "attempt": part.get("attempts"),
                    "score": (part.get("checks") or {}).get("score"),
                    "reviewScore": (part.get("review") or {}).get("score"),
                }
            )
    return rows


def gather_facts(ctx: Any, state: dict[str, Any]) -> dict[str, Any]:
    """What can build this part. A website counts when the user is signed in there, whichever of them it is."""
    store = ctx.store
    worker = store.provider_worker()
    # The changed part needs a new picture, which somebody has to draw.
    can_submit = bool(worker["online"] and (_part_reference(state) or (
        earlier_picture(state) and media.image_route(store, cli=state.get("cli")) != pictures.NOBODY)))
    providers: dict[str, Any] = {}
    for provider in provider_login.SITES:
        providers[provider] = {
            "desktopOnline": bool(worker["online"]),
            "loggedIn": provider_login.check(store, provider, cancel=ctx.cancel) if can_submit else None,
            "keepsFailing": can_submit and provider_login.resting(store, provider),
        }
    agent = agent_cli.list_cli_capabilities(store).get("activeCliLabel")
    available = ["blender"] + [
        p
        for p, row in providers.items()
        if can_submit and row["desktopOnline"]
        and row["loggedIn"] is not False
        and not row["keepsFailing"]
    ]
    return {
        "agent": agent or "unknown",
        "providers": providers,
        "available": available,
        "pastScoresByBackend": _past_scores(ctx),
        "thisPart": _attempt_scores(state),
    }


def _choice_instruction(state: dict[str, Any], facts: dict[str, Any], candidates: list[str]) -> str:
    comp = state.get("component") or {}
    return "\n".join(
        [
            f"Decide how the 3D part `{component_id(state)}` ({part_label(state)}) is modelled. Candidates: {candidates}.",
            '"blender": you build it yourself with Blender scripts. "tripo" / "meshy": the provider generates a base '
            "mesh from the single-view image in the desktop app, which costs credits.",
            "There is no fixed rule by shape. Decide from your own ability as the model that would do the Blender work, "
            "the facts below and the part. Facts (JSON):",
            json.dumps(facts, ensure_ascii=False, indent=2),
            "The part (JSON):",
            json.dumps(
                {
                    k: comp.get(k)
                    for k in ("label", "description", "details", "material", "thin", "embedIn", "inferred")
                },
                ensure_ascii=False,
            ),
            'Answer {"backend": "<one candidate>", "reason": "one or two sentences in Simplified Chinese"}.',
        ]
    )


def _check_choice(raw: dict[str, Any], candidates: list[str]) -> dict[str, Any]:
    if raw.get("backend") not in candidates:
        raise ValueError(f'"backend" must be one of {candidates}')
    reason = str(raw.get("reason") or "").strip()
    if not reason:
        raise ValueError('"reason" must say why')
    return {"backend": raw["backend"], "reason": reason[:300]}


def _with_choice(
    state: dict[str, Any], backend: str, by: str, reason: str, facts: dict[str, Any], **more: Any
) -> dict[str, Any]:
    comp = state.get("component") or {}
    choice = {
        **(comp.get("backendChoice") or {}),
        "by": by,
        "reason": reason,
        "available": facts["available"],
        "tried": facts["thisPart"],
        "switch": False,
        **more,
    }
    return {**comp, "backend": backend, "backendChoice": choice}


def choose(state: dict[str, Any]) -> dict[str, Any]:
    ctx: Any = gates.context()
    comp = state.get("component") or {}
    choice = comp.get("backendChoice") or {}
    facts = gather_facts(ctx, state)
    tried = list(state.get("tried") or [])
    current = state.get("backend")
    if choice.get("by") == "user" and comp.get("backend") in BACKENDS:
        backend, by, reason = comp["backend"], "user", tr("按你的选择建造")
    elif current in BACKENDS and not choice.get("switch"):
        backend, by, reason = current, choice.get("by") or "agent", choice.get("reason") or ""
    else:
        out = [provider_login.SITES[p]["label"] for p, row in facts["providers"].items() if row["loggedIn"] is False]
        if out:
            ctx.log(tr("{names} 没有登录，这个零件不用它", names=" / ".join(out)))
        candidates = [b for b in facts["available"] if tried.count(b) < MAX_PER_BACKEND] or facts["available"]
        by = "agent"
        if len(candidates) == 1:
            backend, reason = candidates[0], tr("只有 {backend} 可用", backend=candidates[0])
        else:
            answer = agent_step.ask_json(
                f"choose_{component_id(state)}",
                _choice_instruction(state, facts, candidates),
                files=_reference_files(state),
                check=lambda raw: _check_choice(raw, candidates),
                output_schema={
                    "type": "object",
                    "required": ["backend", "reason"],
                    "properties": {
                        "backend": {"type": "string", "enum": list(candidates)},
                        "reason": {"type": "string"},
                    },
                    "additionalProperties": False,
                },
            )
            backend, reason = answer["backend"], answer["reason"]
    return {
        "backend": backend,
        "task": None,
        "attempt": attempt_of(state),
        "component": _with_choice(state, backend, by, reason, facts),
    }


def route_choose(state: dict[str, Any]) -> str:
    return "shape" if (state.get("backend") or "blender") == "blender" else "ready"


def _reference_files(state: dict[str, Any]) -> dict[str, Path]:
    files = {}
    for name, path in (
        ("part_crop.png", (state.get("component") or {}).get("cropPath")),
        ("sheet.png", (state.get("sheet") or {}).get("path")),
    ):
        if path and Path(path).is_file():
            files[name] = Path(path)
    return files


# ---------------------------------------------------------------- shape (Blender)


class _Session:
    """The run context of a node, except that `new_dir()` returns one folder that was recorded beforehand."""

    def __init__(self, inner: Any, folder: Path):
        self._inner, self._folder = inner, folder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def new_dir(self) -> Path:
        return self._folder


def _gave_nothing(folder: Path) -> str:
    """The mark of a session that ended without a usable model. A retry starts another one instead of reading it again."""
    return f"shape-failed:{folder}"


def _sessions(ctx: Any, cid: str, attempt: int) -> tuple[Path, list[Path]]:
    """The folder for this session and the earlier ones of the same attempt, oldest first.

    A node is run again from its start after a crash and nothing it wrote is in the state then, so every session
    folder is recorded with `once` before the CLI starts. A crashed session is found again here and handed to the
    new one as `resume_dir`.
    """
    prefix = f"shape-session:{cid}:{attempt}"
    count = 0
    while ctx.marked(f"{prefix}:{count}"):
        count += 1
    earlier = []
    for index in range(count):
        try:
            earlier.append(Path(ctx.once(f"{prefix}:{index}", lambda: "")))
        except gates.Unsure:
            continue
    earlier = [p for p in earlier if p.is_dir()]
    if (earlier and not ctx.marked(_gave_nothing(earlier[-1]))
            and any((earlier[-1] / f).is_file() for f in ("done.json", ".builds/latest.json"))):
        return earlier[-1], earlier[:-1]
    return Path(ctx.once(f"{prefix}:{count}", lambda: str(ctx.new_dir()))), earlier


def _shape_instruction(state: dict[str, Any], baseline: bool) -> str:
    comp, contract = state.get("component") or {}, state.get("contract") or {}
    bounds = contract.get("bounds") or {}
    centre, pivot = bounds.get("centerYUp"), bounds.get("pivotYUp") or bounds.get("centerYUp")
    offset = [round(c - p, 4) for c, p in zip(centre, pivot)] if centre and pivot else [0, 0, 0]
    lines = [
        f"Build the 3D part `{component_id(state)}` ({part_label(state)}) as GREY geometry for a game asset, with "
        "Blender through the AssetStudio MCP (scope model_3d).",
        "Use the supplied contract and available images. If only the whole concept is shown, isolate the named part.",
        f"- Size in glTF Y-up metres: {bounds.get('sizeYUp')}. The origin (0,0,0) is the pivot: the centre of the "
        f"bounding box sits at {offset}. Up is +Y, the front is +Z, the part rests where the contract says.",
        "- Build the editable high-poly master. Shape real bevels, support edges, curved sections, cutouts "
        "and weighted normals where appropriate. Use clean edge flow and leave game reduction for delivery.",
        "- Name each distinct surface or moving part in snake_case, no Blender defaults such as Cube.001. "
        "Combine repeated fixed details with the same finish into one mesh per semantic group. Keep separate "
        "objects for different finishes, pivots, articulation and contact interfaces.",
        "- One neutral grey material and no textures. UVs and materials are made in later steps.",
    ]
    from . import plan

    guidance = plan.shape_guidance(state.get("assetType"))
    if guidance:
        lines.append(guidance)
    if comp.get("description"):
        lines.append(f"- It is: {comp['description']}")
    if comp.get("details"):
        lines.append("- Preserve the structure needed for each detail. Reserve separate surface domains for "
                     "paint, light strips and transparent regions. Leave colour and weathering to materials: "
                     + "; ".join(str(d) for d in comp["details"]))
    if comp.get("thin"):
        lines.append("- Preserve the measured thickness and silhouette of thin parts.")
    if comp.get("embedIn"):
        lines.append(f"- It grows into {comp['embedIn']}: let it reach into them instead of stopping at the surface.")
    if comp.get("inferred"):
        lines.append(f"- The concept does not show {comp['inferred']}; infer them symmetrically.")
    if baseline:
        lines.append(
            "- previous.glb (and previous_build.py) is an earlier version: improve it instead of starting over."
        )
    if required := wishes(state):
        lines.append(f"REQUIRED FIXES:\n{required}")
    return "\n".join(lines)


def _shape_inputs(state: dict[str, Any], folder: Path) -> tuple[dict[str, Path], bool]:
    inputs = folder / "_inputs"
    inputs.mkdir(exist_ok=True)
    (inputs / "contract.json").write_text(
        json.dumps(isolated_contract_payload(state.get("contract") or {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    files = {"contract.json": inputs / "contract.json", **_reference_files(state)}
    if len(files) == 1 and state.get("conceptPath") and Path(state["conceptPath"]).is_file():
        files["concept.png"] = Path(state["conceptPath"])
    earlier = state.get("best") or state.get("previous") or {}
    baseline = bool(earlier.get("glbPath") and Path(earlier["glbPath"]).is_file())
    if baseline:
        files["previous.glb"] = Path(earlier["glbPath"])
        if earlier.get("scriptPath") and Path(earlier["scriptPath"]).is_file():
            files["previous_build.py"] = Path(earlier["scriptPath"])
    return files, baseline


def _direct_script(state: dict[str, Any]) -> str | None:
    """Only use unambiguous, explicitly classified primitives on the first pass."""
    comp, contract = state.get("component") or {}, state.get("contract") or {}
    kind = comp.get("primitive")
    if (not (state.get("sheet") or {}).get("direct") or wishes(state) or state.get("previous")
            or attempt_of(state) != 1 or comp.get("joint") or comp.get("embedIn") or comp.get("inferred")
            or kind not in {"box", "sphere", "cylinder"}):
        return None
    bounds = contract.get("bounds") or {}
    size, center = bounds.get("sizeYUp"), bounds.get("centerYUp")
    if not size or not center or min(size) <= 0:
        return None
    sx, sy, sz = map(float, size)
    if kind == "box":
        create = "primitive_cube_add(size=1)"
    elif kind == "sphere":
        level = 4
        create = f"primitive_ico_sphere_add(subdivisions={level}, radius=0.5)"
    elif kind == "cylinder" and abs(sx - sz) < 0.01 * max(sx, sz) and abs(sy - sx) > 0.05 * sx:
        segments = 64
        create = f"primitive_cylinder_add(vertices={segments}, radius=0.5, depth=1)"
    else:
        return None
    x, y, z = [float(c - p) for c, p in zip(center, bounds.get("pivotYUp") or center)]
    return (
        "import bpy\n"
        f"bpy.ops.mesh.{create}\n"
        "obj = bpy.context.object\n"
        f"obj.name = {str(component_id(state))!r}\n"
        f"obj.dimensions = {(sx, sz, sy)!r}\n"
        f"obj.location = {(x, -z, y)!r}\n"
        "bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)\n"
    )


def _run_session(ctx: Any, state: dict[str, Any], folder: Path, resume: Path | None) -> dict[str, Any]:
    done = folder / "done.json"
    if done.is_file():
        return json.loads(done.read_text(encoding="utf-8"))
    if (folder / ".builds/latest.json").is_file():
        try:
            agent_step._keep_chosen(ctx.store, folder, folder / "output.glb")
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise Problem(409, str(exc), code="INVALID_BUILD_RECEIPT") from exc
        shape = {"dir": str(folder), "glbPath": str(folder / "output.glb"),
                 "scriptPath": str(folder / "build.py"), **glb_summary(folder / "output.glb")}
        done.write_text(json.dumps(shape), encoding="utf-8")
        return shape
    files, baseline = _shape_inputs(state, folder)
    direct = _direct_script(state) if resume is None and not baseline else None
    if direct:
        script, glb = folder / "build.py", folder / "output.glb"
        script.write_text(direct, encoding="utf-8")
        options = {"preserve_parts": True, "preserve_world_coords": True, "render_4view": False,
                   "bake_ao": False, "bake_pbr": False}
        blender.run(bridge_scripts() / "blender_mcp_runner.py", [script, glb, folder / "meta.json", json.dumps(options)],
                    cwd=folder, what=tr("Blender AI 建模"), writes=[glb], timeout=90.0, store=ctx.store)
        result = {"glbPath": str(glb), "scriptPath": str(script), "dir": str(folder)}
    else:
        token = gates.set_context(_Session(ctx, folder))
        try:
            result = agent_step.build_glb(
                f"shape_{component_id(state)}",
                _shape_instruction(state, baseline),
                files=files,
                resume_dir=resume,
            )
        finally:
            gates.reset_context(token)
    summary = glb_summary(Path(result["glbPath"]))
    shape = {**result, **summary}
    done.write_text(json.dumps(shape), encoding="utf-8")
    return shape


def shape(state: dict[str, Any]) -> dict[str, Any]:
    ctx: Any = gates.context()
    cid, attempt = component_id(state), attempt_of(state)
    folder, earlier = _sessions(ctx, cid, attempt)
    resume = next((p for p in reversed(earlier) if (p / "build.py").is_file()), None)
    try:
        result = _run_session(ctx, state, folder, resume)
    except (Problem, ValueError, KeyError) as exc:
        logger.warning("shape of %s failed: %s", cid, exc)
        if getattr(exc, "code", None) in {"AGENT_NO_SCRIPT", "INVALID_BUILD_RECEIPT"}:
            raise
        ctx.mark(_gave_nothing(folder))
        if not state.get("best") and attempt > _max_rework():
            raise  # nothing was built and no attempt is left: the run stops here, and running it again builds this part
        result = {"error": str(exc)[:300]}
    return {
        "shape": result,
        "backend": "blender",
        "tried": [*(state.get("tried") or []), "blender"],
        "attempt": attempt,
        "task": None,
        "unwrapped": {},
        "materials": None,
        "textured": {},
        "checks": {**(state.get("checks") or {}), "next": None},
    }


def review_shape(state: dict[str, Any]) -> InterruptRequest:
    shape_ = state.get("shape") or {}
    text = shape_.get("error") or tr(
        "{n} 个部件，{tris} 个三角面。", n=len(shape_.get("parts") or []), tris=shape_.get("triangles")
    )
    return request(state, tr("建外形"), str(text), [], approve_redo_abort(), kind="form_confirm")


def apply_shape(state: dict[str, Any], decision: ResumeDecision) -> dict[str, Any]:
    if decision.get("action") != "revise":
        return {}
    return {
        "feedback": decision.get("note") or "",
        "attempt": attempt_of(state) + 1,
        "checks": {**(state.get("checks") or {}), "next": "shape"},
    }


def route_shape(state: dict[str, Any]) -> str | None:
    if (state.get("checks") or {}).get("next") == "shape":
        return "shape"
    return "partcheck" if state["shape"].get("error") else None  # nothing to unwrap: the check sends it back or stops


# ---------------------------------------------------------------- provider backends: submit + collect


def _alternative(facts: dict[str, Any], failed: list[str], desktop_down: bool) -> str:
    others = [b for b in facts["available"] if b not in failed and not (desktop_down and b in provider_login.SITES)]
    return next((b for b in others if b != "blender"), "blender")


def _switch(ctx: Any, state: dict[str, Any], tried: list[str], why: str, desktop_down: bool = False) -> dict[str, Any]:
    """The person gave this website up: build the part another way and leave a doubt behind."""
    provider = state["backend"]
    comp = state.get("component") or {}
    failed = [*(comp.get("backendChoice") or {}).get("failed", []), provider]
    facts = gather_facts(ctx, state)
    other = _alternative(facts, failed, desktop_down)
    reason = tr("{provider} 暂时用不了（{why}），改用 {other} 建造", provider=provider, why=why, other=other)
    ctx.doubt(
        {
            "componentId": component_id(state),
            "tried": attempt_of(state),
            "nodeId": ctx.node_id,
            "what": tr(
                "{label} 原定用 {provider} 建，但 {why}，改用了 {other}，请过目效果。",
                label=part_label(state),
                provider=provider,
                why=why,
                other=other,
            ),
        }
    )
    return {
        "backend": other,
        "tried": tried,
        "task": None,
        "shape": {},
        "ready": False,
        "component": _with_choice(state, other, "agent", reason, facts, failed=failed),
    }


def _ask_manual(ctx: Any, state: dict[str, Any], key: str, why: str, spent: bool = False) -> ResumeDecision:
    """`spent`: a generation was started, so the website may have charged for it."""
    provider = provider_login.SITES[state["backend"]]["label"]
    ctx.records.once_done(ctx.run_id, key, [why, spent])  # the node runs again for the answer and must reach this question then
    told = {"label": part_label(state), "why": why, "provider": provider}
    if spent and ctx.store.job(state["task"]["jobId"])["status"] != "failed":
        summary = tr("{label}：{why}。这次生成可能已经扣了 {provider} 的积分。请打开 AssetStudio 桌面版并登录 {provider}，然后点「已处理」："
                     "先取这次的结果，还没做完就继续等，确实取不到才重新生成、再扣一次。", **told)
    elif spent:
        summary = tr("{label}：{why}。这次生成可能已经扣了 {provider} 的积分，重试会重新生成，再扣一次。"
                     "请打开 AssetStudio 桌面版并登录 {provider}，然后点「已处理」。", **told)
    else:
        summary = tr("{label}：{why}。请打开 AssetStudio 桌面版并登录 {provider}，然后点「已处理」。", **told)
    return gates.ask_person(
        {
            "kind": "manual_action",
            "personOnly": True,
            "title": tr("需要你在桌面版里处理 {provider}", provider=provider),
            "summary": summary,
            "items": [],
            "assetId": None,
            "options": [
                {"action": "approve", "label": tr("已处理，重试"), "style": "primary"},
                {"action": "fallback", "label": tr("改用别的方式建"), "style": "secondary"},
                {"action": "abort", "label": tr("停止"), "style": "danger"},
            ],
            "data": {"componentId": component_id(state), "provider": state["backend"]},
        }
    )


def _not_ready(ctx: Any, provider: str, fresh: bool) -> str | None:
    """Why this website cannot take a task now; None when it can, or when only trying will tell."""
    if not ctx.store.provider_worker()["online"]:
        return tr("桌面版没有在线")
    if provider_login.check(ctx.store, provider, fresh=fresh, cancel=ctx.cancel) is False:
        return tr("没有登录 {provider}", provider=provider_login.SITES[provider]["label"])
    return None


def ready(state: dict[str, Any]) -> dict[str, Any]:
    """Whether the website can take a task, before anything is paid for. The person is asked until it can."""
    ctx: Any = gates.context()
    provider, cid, attempt = state["backend"], component_id(state), attempt_of(state)
    tried = [*(state.get("tried") or []), provider]
    for number in itertools.count():
        key = f"login:{cid}:{attempt}:{len(tried)}:{number}"
        # A question that was asked before comes first again, so the recorded answers meet their questions.
        asked = ctx.records.once_get(ctx.run_id, key)
        why = asked["value"][0] if asked else _not_ready(ctx, provider, number > 0)
        if why is None:
            return {"ready": True}
        if _ask_manual(ctx, state, key, why).get("action") == "fallback":
            return _switch(ctx, state, tried, why, not ctx.store.provider_worker()["online"])


def route_ready(state: dict[str, Any]) -> str:
    if not state.get("ready"):
        return route_choose(state)
    return "picture" if _part_reference(state) is None else "submit"


def _part_reference(state: dict[str, Any]) -> Path | None:
    """The picture of this part alone, as it has to become. Only it may leave the modelling workflow, never the concept or a
    four-view sheet."""
    source = state.get("singlePath")
    if source and Path(source).is_file():
        return Path(source)
    return None if wishes(state) else earlier_picture(state)


def picture(state: dict[str, Any]) -> dict[str, Any]:
    """Draws that picture. It is kept with the part: only a change is drawn anew, once for each."""
    ctx: Any = gates.context()
    comp, change, earlier = state.get("component") or {}, wishes(state), earlier_picture(state)
    refs = [Path(p) for p in (state.get("conceptPath"), comp.get("cropPath")) if p and Path(p).is_file()]
    if not refs:
        raise Problem(422, tr("缺少独立的零件参考图"), code="WORKFLOW_PART_IMAGE_REQUIRED")
    text = f"{part_label(state)} - {comp.get('description') or ''}. Details: {'; '.join(comp.get('details') or [])}."
    if len(refs) > 1:
        text += " The second reference is an enlarged crop of this part."
    if change:
        text += f"\nRequired change, which goes before the references: {change}"
        if earlier:
            refs.append(earlier)
            text += "\nThe last reference is the picture of this part so far. Keep everything the change does not mention."
    nobody = pictures.not_configured(tr(
        "{provider} 建 {label} 需要一张只有这个零件的图。它要由图像模型来画，但没有可用的生图渠道。请在「AI 渠道」配置生图渠道后重试",
        provider=provider_login.SITES[state["backend"]]["label"], label=part_label(state)))
    # With the attempt, because the check can find the same fault twice. A retry of this attempt gets its picture back.
    name = f"single:{component_id(state)}:{attempt_of(state)}:{hashlib.sha256(change.encode()).hexdigest()[:16]}"
    drawn, task = sheets.ask_picture(ctx, state, name,
                                     component_sheets.sheet_prompt(text, isolate_only=True), refs, nobody)
    try:
        with Image.open(drawn) as image:
            image.load()
        if file_digest(drawn) in {file_digest(path) for path in refs}:
            raise ValueError("the image model returned a reference unchanged")
    except (OSError, ValueError) as exc:
        pictures.refuse(ctx, task)
        raise Problem(502, tr("{label} 的单件图不能用：{reason}", label=part_label(state), reason=exc),
                      code="WORKFLOW_DRAW_FAILED") from exc
    return {"singlePath": str(drawn)}


def _command(state: dict[str, Any], provider: str, unattended: bool) -> dict[str, Any]:
    comp = state.get("component") or {}
    path = _part_reference(state)
    if path is None:
        raise Problem(422, tr("缺少独立的零件参考图"), code="WORKFLOW_PART_IMAGE_REQUIRED")
    # What has to change comes before the description: the website takes only so many characters.
    prompt = ". ".join(str(x) for x in (comp.get("label"), wishes(state), comp.get("description"), *(comp.get("details") or [])) if x)
    command: dict[str, Any] = {
        "type": "provider.automate",
        "provider": provider,
        "prompt": prompt[:900], "imagePath": str(path.resolve()),
        "showWindow": True,
        "timeoutMs": 900000,
        "loginWaitMs": LOGIN_WAIT_MS[0 if unattended else 1],
    }
    return command


def _command_id(ctx: Any, cid: str, attempt: int, count: int) -> str:
    raw = f"wf_{ctx.run_id}_{cid}_{attempt}_{count}"
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in raw)[:120]


def _submit_once(ctx: Any, state: dict[str, Any], tried: list[str]) -> dict[str, Any]:
    """The only paid step. A process that died between queueing and recording is found again through the command id,
    which is derived from run, component and attempt: it can never queue a second task."""
    provider, cid, attempt = state["backend"], component_id(state), attempt_of(state)
    command_id = _command_id(ctx, cid, attempt, len(tried))
    key = f"submit:{cid}:{attempt}:{len(tried)}"
    task = {"provider": provider, "jobId": command_id}

    def action() -> dict[str, Any]:
        ctx.check_cancelled()
        ctx.store.submit(command_id, _command(state, provider, ctx.unattended()))
        return task

    try:
        found = ctx.once(key, action)
    except gates.Unsure:
        try:
            ctx.store.job(command_id)
        except Problem as exc:
            if exc.status != 404:
                raise
            ctx.records.once_clear(ctx.run_id, key)
            found = ctx.once(key, action)
        else:
            found = task
            ctx.records.once_done(ctx.run_id, key, task)
    return found


def submit(state: dict[str, Any]) -> dict[str, Any]:
    ctx: Any = gates.context()
    tried = [*(state.get("tried") or []), state["backend"]]
    return {
        "task": _submit_once(ctx, state, tried),
        "tried": tried,
        "attempt": attempt_of(state),
        "shape": {},
        "unwrapped": {},
        "materials": None,
        "textured": {},
        "checks": {**(state.get("checks") or {}), "next": None},
    }


def _wait_job(ctx: Any, job_id: str) -> tuple[dict[str, Any] | None, str, bool]:
    """The desktop's result when it archived a model, else None, why not, and whether the website may have charged for it.
    Cancelling withdraws a command that nobody has claimed; one the desktop already runs cannot be taken back."""
    store = ctx.store
    start = _clock()
    claim_by, lost_at = start + CLAIM_WAIT_S, None
    while True:
        if ctx.cancel.is_set():
            store.withdraw(job_id, tr("工作流已取消，任务不再执行"))
            ctx.check_cancelled()
        job = store.job(job_id)
        status, now = job["status"], _clock()
        if status == "succeeded":
            return job["result"] or {}, "", False
        if status == "failed":
            told = job.get("result") or {}
            return None, tr("任务失败：{reason}", reason=str(told.get("error") or "failed")[:200]), (
                told.get("submitted") is True or told.get("code") == "OUTCOME_UNKNOWN")
        if status == "queued":
            if store.provider_worker()["busy"]:
                claim_by = max(claim_by, now + CLAIM_WAIT_S)
            if now > claim_by or now - start > TOTAL_WAIT_S:
                if store.withdraw(job_id, tr("桌面版一直没有接这个任务")):
                    return None, tr("桌面版没有接任务"), False
                continue
        elif status == "outcome_unknown":
            lost_at = lost_at or now
            if now - lost_at > LOST_LEASE_S:
                return None, tr("桌面版在生成过程中断开了"), True
        else:
            lost_at = None
        if now - start > TOTAL_WAIT_S + 120:
            return None, tr("等待超时"), True
        ctx.cancel.wait(POLL_S)


def _fit_to_contract(src: Path, dst: Path, state: dict[str, Any]) -> None:
    """Provider models come in any unit and place: one uniform scale to the contract size, centred on its pivot."""
    bounds = (state.get("contract") or {}).get("bounds") or {}
    size, centre = bounds.get("sizeYUp"), bounds.get("centerYUp") or [0, 0, 0]
    box = audit_delivery(src)["bounds"]
    low, high = np.array(box["min"]), np.array(box["max"])
    longest = float((high - low).max())
    if not size or longest <= 1e-9:
        shutil.copyfile(src, dst)
        return
    scale = float(max(size)) / longest
    offset = np.array(centre, dtype=float) - np.array(bounds.get("pivotYUp") or centre, dtype=float)
    doc = _load_glb(src)
    scene = doc.gltf["scenes"][doc.gltf.get("scene", 0)]
    nodes = doc.gltf["nodes"]
    nodes.append(
        {
            "name": f"{component_id(state)}_fit",
            "scale": [scale] * 3,
            "translation": (offset - (low + high) / 2 * scale).tolist(),
            "children": list(scene["nodes"]),
        }
    )
    scene["nodes"] = [len(nodes) - 1]
    dst.write_bytes(_dump_glb(doc))


def _fetch_model(ctx: Any, state: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    asset_id = str(((result.get("asset") or {}).get("id")) or "")
    if not asset_id:
        raise ValueError(tr("桌面版报告完成，但没有返回模型"))
    source = ctx.store.asset_path(asset_id)
    out = ctx.new_dir()
    target = out / f"{component_id(state)}_{(state.get('task') or {}).get('provider', 'provider')}.glb"
    _fit_to_contract(Path(source), target, state)
    return {"glbPath": str(target), "scriptPath": None, "assetId": asset_id, **glb_summary(target)}


def collect(state: dict[str, Any]) -> dict[str, Any]:
    ctx: Any = gates.context()
    job_id = state["task"]["jobId"]
    for number in itertools.count():
        key = f"collect:{component_id(state)}:{job_id}:{number}"
        # A question that was asked before comes first again, so the recorded answers meet their questions.
        asked = ctx.records.once_get(ctx.run_id, key)
        if asked:
            why, spent = asked["value"]
        else:
            result, why, spent = _wait_job(ctx, job_id)
            if result is not None:
                try:
                    return {"shape": _fetch_model(ctx, state, result)}
                except (Problem, ValueError, KeyError) as exc:
                    why, spent = str(exc)[:200], True
            # Another task is only ever started by the person's answer, and never while the desktop still runs this one.
            if number and ctx.store.job(job_id)["status"] != "dispatched":
                return {"task": None, "shape": {}}
        if _ask_manual(ctx, state, key, why, spent).get("action") == "fallback":
            return _switch(ctx, state, list(state.get("tried") or []), why, not ctx.store.provider_worker()["online"])


def route_collect(state: dict[str, Any]) -> str:
    if first_glb(state.get("shape")) is not None:
        return "uv"
    return route_choose(state)


# ---------------------------------------------------------------- graph


def enter(state: dict[str, Any]) -> str:
    """First node of a build run: an edit that starts at uv / mat / maps skips the geometry. Without a recipe there is
    nothing to bake maps from yet."""
    if state.get("start") == "maps" and not (state.get("previous") or {}).get("materials"):
        return "mat"
    return state["start"] if state.get("start") in ("uv", "mat", "maps") else "choose"


def part_nodes(stage: str = "high") -> list[NodeSpec]:
    return [
        NodeSpec(
            "choose",
            tr("选建模方式"),
            stage,
            "ai",
            choose,
            saves="backendChoice",
            route=route_choose,
            routes=("shape", "ready"),
            hidden=True,
            writes=("backend",), guided=True, skills=("assetstudio-modeling/workflow-nodes#choose",),
        ),
        NodeSpec(
            "shape",
            tr("建外形"),
            stage,
            "ai",
            shape,
            saves="build.py, output.glb",
            redo=tr("从已保存的脚本接着做"),
            review=review_shape,
            apply=apply_shape,
            route=route_shape,
            routes=("shape", "partcheck"),
            next="uv",
            writes=("shape",), guided=True, skills=("assetstudio-modeling/workflow-nodes#shape",),
        ),
        NodeSpec(
            "ready",
            tr("确认建模网站可用"),
            stage,
            "program",
            ready,
            route=route_ready,
            routes=("picture", "submit", "shape", "ready"),
            hidden=True,
            reads=("backend",),
        ),
        NodeSpec(
            "picture",
            tr("画单件图"),
            stage,
            "ai",
            picture,
            next="submit",
            hidden=True,
            reads=("backend",), writes=("singlePath",),
        ),
        NodeSpec(
            "submit",
            tr("提交生成"),
            stage,
            "paid",
            submit,
            saves=tr("任务号"),
            next="collect",
            hidden=True,
            reads=("backend",), writes=("task",),
        ),
        NodeSpec(
            "collect",
            tr("等待生成结果"),
            stage,
            "program",
            collect,
            saves="*.glb",
            route=route_collect,
            routes=("uv", "shape", "ready"),
            hidden=True,
            reads=("task",), writes=("shape",),
        ),
        *surface_nodes(stage),
    ]
