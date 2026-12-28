"""Child graph "build" (one run per component): `choose` and the shape side, `shape` | `ready` + `picture` + `website`.

The surface side (`uv`, `mat`, `maps`, `partcheck`, `partreview`) is in `surface.py` and re-exported from here, so
`part_nodes()` is the whole graph. Who builds the part: whom the person chose, else whom the request names, else by the form that the
planner gave it, a hard surface part Blender and an organic one a model website that can be used now. Without any, Blender builds that
too and the run says why. A model website is worked by an agent of its own (`website_steps.py`). One that cannot be used after it was
chosen, or gives no model, is put to the person, also in a run nobody watches.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ... import ai, blender, component_sheets, provider_login, turnaround
from ...component_contracts import isolated_contract_payload
from ...delivery_audit import audit_delivery
from ...i18n import current_locale, tr
from ...material_process import SCRIPTS_DIR
from ...motion_edit import _load_glb, _save_glb
from ...publish import bridge_scripts
from ...store import Problem, file_digest
from .. import gates, inputs, pictures, website_steps
from ..types import InterruptRequest, NodeSpec, ResumeDecision
from . import build_choices, build_session, sheets
from .state import modelling_brief
from .surface import (  # noqa: F401  (re-exported)
    BACKENDS,
    _max_rework,
    apply_mat,
    apply_partcheck,
    apply_partreview,
    approve_redo_abort,
    attempt_of,
    component_id,
    add_faulty,
    earlier_picture,
    faulty_pictures,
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
    reference_files,
    reference_guide,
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

MAX_PER_BACKEND = 2
# What a website has to deliver here. UV, materials and textures are steps of this graph.
SHAPE_ONLY = ("Only the shape counts: the whole part, as the picture shows it, in one GLB. It gets its own UVs, materials and textures "
              "afterwards, so a texture is of no use.")


# ---------------------------------------------------------------- facts and choose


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
    """What can build this part, and in `out` why a website cannot. One counts when an agent can work on it, the user is signed in
    there, and there is a picture of the part alone or somebody who can draw it."""
    store = ctx.store
    hindrance = website_steps.hindrance(store, ctx.program, cancel=ctx.cancel)
    if not hindrance and not _part_reference(state) and not (_drawn_from(state) and pictures.drawer(ctx)):
        hindrance = tr("没有这个零件的单独图片，也没有能画它的生图渠道")
    possible = not hindrance
    providers = {
        site: {
            "loggedIn": provider_login.check(store, site, cancel=ctx.cancel) if possible else None,
            "keepsFailing": possible and provider_login.resting(store, site),
        }
        for site in provider_login.SITES
    }
    out = {}
    for site, row in providers.items():
        name = provider_login.SITES[site]["label"]
        if hindrance:
            out[site] = hindrance
        elif row["loggedIn"] is False:
            out[site] = tr("没有登录 {provider}", provider=name)
        elif row["keepsFailing"]:
            out[site] = tr("{provider} 最近几次都没有做出模型", provider=name)
    return {
        "agent": ai.list_programs(store).get("activeCliLabel") or "unknown",
        "providers": providers,
        "available": ["blender", *(site for site in providers if site not in out)],
        "out": out,
        "thisPart": _attempt_scores(state),
    }


def _choice_instruction(state: dict[str, Any], facts: dict[str, Any], candidates: list[str]) -> str:
    comp = state.get("component") or {}
    blender_too = ['"blender": you build it yourself with Blender scripts, so your own ability counts.'] if "blender" in candidates else []
    return "\n".join(
        [
            f"Decide how the 3D part `{component_id(state)}` ({part_label(state)}) is modelled. Candidates: {candidates}.",
            *blender_too,
            "Each candidate but blender is a website that generates a base mesh from a picture of this part alone. An agent works on it in "
            "the desktop app with the user's own account, which costs credits there.",
            "Decide from the part and these facts (JSON):",
            json.dumps({k: v for k, v in facts.items() if k != "out"}, ensure_ascii=False, indent=2),
            "The part (JSON):",
            json.dumps(
                {
                    k: comp.get(k)
                    for k in ("label", "description", "details", "material", "thin", "embedIn", "inferred")
                },
                ensure_ascii=False,
            ),
            f'Answer {{"backend": "<one candidate>", "reason": "why, for the person, in {current_locale()}"}}.',
        ]
    )


def _check_choice(raw: dict[str, Any], candidates: list[str]) -> dict[str, Any]:
    if raw.get("backend") not in candidates:
        raise ValueError(f'"backend" must be one of {candidates}')
    reason = str(raw.get("reason") or "").strip()
    if not reason:
        raise ValueError('"reason" must say why')
    return {"backend": raw["backend"], "reason": reason}


def _with_choice(state: dict[str, Any], backend: str, by: str, reason: str, **more: Any) -> dict[str, Any]:
    comp = state.get("component") or {}
    choice = {**(comp.get("backendChoice") or {}), "by": by, "reason": reason, "switch": False, **more}
    return {**comp, "backend": backend, "backendChoice": choice}


def _named(state: dict[str, Any]) -> tuple[str, str] | None:
    """The builder that the person chose or the request names, and which of the two it was."""
    comp, before = state.get("component") or {}, (state.get("previous") or {}).get("chosenBackend")
    by = (comp.get("backendChoice") or {}).get("by")
    if by != "user" and before in BACKENDS:
        return before, "user"
    return (comp["backend"], by) if by in ("user", "request") and comp.get("backend") in BACKENDS else None


def choose(state: dict[str, Any]) -> dict[str, Any]:
    ctx: Any = gates.context()
    comp = state.get("component") or {}
    choice, form, current = comp.get("backendChoice") or {}, comp.get("formType"), state.get("backend")
    another = bool(choice.get("switch"))  # than the one so far
    seen: dict[str, Any] = {}
    if not another and (named := _named(state)):
        backend, by = named
        reason = tr("按你的选择建造") if by == "user" else tr("按你的要求里点名的方式建造")
    elif not another and current in BACKENDS:
        backend, by, reason = current, choice.get("by") or "agent", choice.get("reason") or ""
    elif form == "hard_surface" and not (another and current == "blender"):
        backend, by, reason, seen = "blender", "form", tr("硬表面的零件用 Blender 建"), {"available": ["blender"]}
    else:
        backend, by, reason, seen = _pick(ctx, state, form, current if another else None)
    return {
        "backend": backend,
        "attempt": attempt_of(state),
        "component": _with_choice(state, backend, by, reason, **seen),
    }


def _pick(ctx: Any, state: dict[str, Any], form: str | None, but: str | None) -> tuple[str, str, str, dict[str, Any]]:
    """Builder, who decided, why, and what was seen, out of those that can be used now. `but`: the one whose results were not good."""
    # Only now: asking the websites who is signed in takes a while and may cost a model call.
    facts = gather_facts(ctx, state)
    tried, out = list(state.get("tried") or []), dict(facts["out"])
    for site in facts["available"]:
        if site != "blender" and (site == but or tried.count(site) >= MAX_PER_BACKEND):
            out[site] = tr("{provider} 做的 {n} 版都不合格", provider=provider_login.SITES[site]["label"], n=max(1, tried.count(site)))
    for why in dict.fromkeys(out.values()):
        ctx.log(tr("这个零件不用建模网站：{why}", why=why))
    seen = {"available": facts["available"], "tried": facts["thisPart"], "out": out}
    usable = [b for b in facts["available"] if b not in out and b != but and tried.count(b) < MAX_PER_BACKEND] or [but or "blender"]
    sites = [b for b in usable if b != "blender"]
    candidates = sites if form and sites else usable
    if len(candidates) > 1:
        files = reference_files(state)
        given = inputs.add_to_question(ctx.store, state.get("pictures"), files)
        answer = ai.ask(
            ctx,
            _choice_instruction(state, facts, candidates) + given,
            lambda raw: _check_choice(raw, candidates),
            files=files,
            agent=True,
            schema={
                "type": "object",
                "required": ["backend", "reason"],
                "properties": {
                    "backend": {"type": "string", "enum": list(candidates)},
                    "reason": {"type": "string"},
                },
                "additionalProperties": False,
            },
        ).value
        return answer["backend"], "agent", answer["reason"], seen
    (backend,) = candidates
    if form != "organic":
        return backend, "agent", tr("只有 {backend} 可用", backend=backend), seen
    if backend != "blender":
        return backend, "form", tr("有机形状的零件用建模网站生成，现在能用的是 {provider}", provider=provider_login.SITES[backend]["label"]), seen
    why = "；".join(dict.fromkeys(out.values()))
    ctx.doubt({
        "componentId": component_id(state), "tried": attempt_of(state), "nodeId": ctx.node_id,
        "what": tr("{label} 是有机形状，应该用建模网站生成，但现在没有能用的，改用 Blender 建，请过目效果。原因：{why}",
                   label=part_label(state), why=why),
    })
    return backend, "form", tr("没有能用的建模网站，改用 Blender 建：{why}", why=why), seen


def route_choose(state: dict[str, Any]) -> str:
    return "shape" if (state.get("backend") or "blender") == "blender" else "ready"


# ---------------------------------------------------------------- shape (Blender)


def _gave_nothing(folder: Path) -> str:
    """The mark of a session that ended without a usable model. A retry starts another one instead of reading it again."""
    return f"shape-failed:{folder}"


def _sessions(ctx: Any, cid: str, attempt: int) -> tuple[Path, list[Path]]:
    """The folder for this session and the earlier ones of the same attempt, oldest first.

    A node is run again from its start after a crash and nothing it wrote is in the state then, so every session
    folder is recorded before the CLI starts. A crashed session is found again here and handed to the new one as
    `earlier`.
    """
    known: list[Path] = []

    def folder() -> Path:
        return Path(ctx.kept(f"shape-session:{cid}:{attempt}:{len(known)}", lambda: str(ctx.new_dir())))

    while ctx.marked(f"shape-session:{cid}:{attempt}:{len(known)}"):
        known.append(folder())
    earlier = [p for p in known if p.is_dir()]
    if (earlier and not ctx.marked(_gave_nothing(earlier[-1]))
            and (build_choices.recorded(earlier[-1])
                 or any((earlier[-1] / f).is_file() for f in ("done.json", ".builds/latest.json")))):
        return earlier[-1], earlier[:-1]
    return folder(), earlier


def _shape_source(state: dict[str, Any]) -> tuple[dict, dict | None]:
    """An inner retry may already have replaced the part that the parent sent back."""
    for key in ("shape", "best", "previous"):
        part = state.get(key) or {}
        if not part.get("glbPath"):
            continue
        reviews = [part[k] for k in ("viewReview", "declinedReview", "pairedReview") if k in part]
        if (len(reviews) > 1 or (reviews and not isinstance(reviews[0], dict))
                or (key == "previous" and state.get("comparison")
                    and (not reviews or reviews[0].get("comparison") != state["comparison"]))):
            raise Problem(422, tr("部件 {id} 缺少完整的四视图对照结果，请重新检查", id=component_id(state)),
                          code="WORKFLOW_VIEWS_INCOMPLETE")
        return part, reviews[0] if reviews else None
    return {}, None


def _shape_instruction(state: dict[str, Any], baseline: bool) -> str:
    comp, contract = state.get("component") or {}, state.get("contract") or {}
    bounds = contract.get("bounds") or {}
    centre, pivot = bounds.get("centerYUp"), bounds.get("pivotYUp") or bounds.get("centerYUp")
    offset = [round(c - p, 4) for c, p in zip(centre, pivot)] if centre and pivot else [0, 0, 0]
    lines = [
        f"Build the 3D part `{component_id(state)}` ({part_label(state)}) as GREY geometry, with "
        "Blender through the AssetStudio MCP (scope model_3d).",
        reference_guide(state),
        f"- Size in glTF Y-up metres: {bounds.get('sizeYUp')}. The origin (0,0,0) is the pivot: the centre of the "
        f"bounding box sits at {offset}. Up is +Y, the front is +Z, the part rests where the contract says.",
        "- This is the high-poly master. The game mesh is derived from it in a later step, which bakes the relief that it loses into its "
        "normal map: the number of faces here is free.",
        "- An object is the smallest thing that can be named, moved or given a finish later: what gets another finish, moves, or touches "
        "another part is an object of its own. Names are snake_case; Blender's own ones such as Cube.001 are refused.",
        "- One neutral grey material and no textures. UVs and materials are made in later steps.",
    ]
    from . import plan

    if brief := modelling_brief(state):
        lines.append(brief)
    if state.get("dependencyViews"):
        lines.append("- Completed dependencies (reference only): " + ", ".join(
            f"{cid} = dependency_{cid}.png" for cid in state["dependencyViews"]))
    earlier, report = _shape_source(state)
    if report is not None and baseline:
        studio = report.get("studio")
        grid = "transmission grid, " if studio and studio.get("transmissionGrid") else ""
        passes = f"viewer PBR, {grid}base colour, opaque geometry" if studio else "GLB"
        lines.append(f"- comparison.png compares previous.glb with its sheet. Columns: sheet, {passes}, outline differences.")
    guidance = plan.shape_guidance(state.get("assetType"))
    if guidance:
        lines.append(guidance)
    if comp.get("description"):
        lines.append(f"- It is: {comp['description']}")
    if comp.get("details"):
        lines.append("- The result is compared with these details one by one. Colour and what is only on the surface come with the "
                     "materials, which are given to whole objects: "
                     + "; ".join(str(d) for d in comp["details"]))
    if comp.get("thin"):
        lines.append("- It is a thin part: its smallest dimension above is measured.")
    if comp.get("embedIn"):
        lines.append(f"- It grows into {comp['embedIn']}: let it reach into them instead of stopping at the surface.")
    if comp.get("inferred"):
        lines.append(f"- The concept does not show {comp['inferred']}; what they look like is yours to decide.")
    if baseline:
        script = " previous_build.py is its source." if earlier.get("scriptPath") else ""
        lines.append(f"- previous.glb is the earlier version of this part.{script} What the request does not mention is to stay as it is there.")
    if required := wishes(state):
        lines.append(f"REQUIRED FIXES:\n{required}")
    return "\n".join(lines)


def _shape_inputs(state: dict[str, Any], folder: Path) -> tuple[dict[str, Path], bool]:
    own = folder / "_inputs"
    own.mkdir(exist_ok=True)
    (own / "contract.json").write_text(
        json.dumps(isolated_contract_payload(state.get("contract") or {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    files = {"contract.json": own / "contract.json", **reference_files(state)}
    files.update({f"dependency_{cid}.png": Path(path) for cid, path in (state.get("dependencyViews") or {}).items()})
    earlier, report = _shape_source(state)
    if earlier:
        from . import part_views

        cid = component_id(state)
        path = Path(earlier["glbPath"])
        if "sha256" in earlier or not path.is_file():
            path = part_views.checked_mesh(cid, earlier)
        if report is not None:
            part_views.checked_report(cid, {"sheet": state["sheet"], "part": earlier}, report)
            files["comparison.png"] = Path(report["comparison"])
        files["previous.glb"] = path
        if earlier.get("scriptPath"):
            files["previous_build.py"] = Path(earlier["scriptPath"])
    return files, bool(earlier)


def _direct_script(state: dict[str, Any]) -> str | None:
    """Only use unambiguous, explicitly classified primitives on the first pass."""
    comp, contract = state.get("component") or {}, state.get("contract") or {}
    kind = comp.get("primitive")
    if ((state.get("sheet") or {}).get("verified") is not True or state.get("dependencyViews")
            or wishes(state) or state.get("previous")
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


def _built(folder: Path) -> bool:
    """Whether a build of a session that never came to its end is there."""
    if build_choices.recorded(folder):
        return not build_choices.pending(folder)
    return (folder / ".builds/latest.json").is_file()


def _broke_off(exc: Exception) -> bool:
    """The session did not come to its end. What one leaves that did, no model or one that cannot be used, is its result."""
    return isinstance(exc, Problem) and exc.status != 422 and exc.code not in {"AGENT_NO_MODEL", "AGENT_NO_SCRIPT", "INVALID_BUILD_RECEIPT"}


def direct_shape(ctx, script, glb, meta):
    """Keep existing UVs. The UV step supplies any missing layout, before texture baking."""
    options = {"preserve_parts": True, "preserve_world_coords": True, "render_4view": False,
               "bake_ao": False, "bake_pbr": False, "defer_uv": True, "kernel_dir": str(SCRIPTS_DIR)}
    blender.run(bridge_scripts() / "blender_mcp_runner.py", [script, glb, meta, json.dumps(options)],
                cwd=glb.parent, what=tr("Blender AI 建模"), writes=[glb], store=ctx.store)


def _run_session(ctx: Any, state: dict[str, Any], folder: Path, resume: Path | None) -> dict[str, Any]:
    done = folder / "done.json"
    review = build_session.GeometryReview(ctx, component_id(state), state["sheet"])
    if done.is_file():
        saved = json.loads(done.read_text(encoding="utf-8"))
        if build_choices.recorded(folder) or "selectedBuild" in saved:
            choice = build_session.last_build(ctx.store, folder, review)
            if not choice.get("selectedBuild") or any(choice[k] != saved.get(k) for k in choice):
                raise Problem(409, "The saved geometry differs from the selected trial.", code="INVALID_BUILD_RECEIPT")
        if saved.get("scriptPath"):
            saved["scriptSha256"] = build_session.script_digest(saved, cid=component_id(state))
        return saved
    files, baseline = _shape_inputs(state, folder)
    direct = _direct_script(state) if resume is None and not baseline and not build_choices.recorded(folder) else None
    if _built(folder):
        result = build_session.last_build(ctx.store, folder, review)
    elif direct:
        script, glb = folder / "build.py", folder / "output.glb"
        script.write_text(direct, encoding="utf-8")
        direct_shape(ctx, script, glb, folder / "meta.json")
        result = {"glbPath": str(glb), "scriptPath": str(script), "dir": str(folder)}
    else:
        try:
            seen = add_faulty(state, files)
            refused, kept = (state.get("refused") or {}).get("attempts"), (state.get("best") or {}).get("attempts")
            if files.get("previous.glb") == Path((state.get("best") or {}).get("glbPath") or "") and refused not in (None, kept):
                seen += f"\nprevious.glb is attempt {kept}, which was better than the last version, attempt {refused}."
            seen += inputs.add_to_question(ctx.store, state.get("pictures"), files)
            source = _shape_source(state)[0]
            cid = component_id(state)
            with_source = source.get("scriptPath") or "scriptSha256" in source or "selectedBuild" in source
            previous = build_session.script_digest(source, cid=cid) if with_source else None
            geometry_review = build_session.GeometryReview(ctx, cid, state["sheet"], previous, source.get("sha256"))
            result = build_session.build(ctx, _shape_instruction(state, baseline) + seen, folder, title=part_label(state),
                                         files=files, earlier=resume, geometry_review=geometry_review)
        except Problem as exc:
            if not _broke_off(exc) or not _built(folder):
                raise
            build_session.interrupted(ctx, part_label(state), exc)
            result = build_session.last_build(ctx.store, folder, review)
    summary = glb_summary(Path(result["glbPath"]))
    shape = {**result, **summary, "sha256": file_digest(Path(result["glbPath"])),
             "scriptSha256": build_session.script_digest(result, cid=component_id(state))}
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
        if _broke_off(exc) or getattr(exc, "code", None) in {
            "AGENT_NO_SCRIPT", "WORKFLOW_SHEET_CHANGED", "WORKFLOW_VIEWS_INCOMPLETE", "WORKFLOW_MODEL_CHANGED",
        }:
            raise  # nothing is known about the part: running the step again begins a session that goes on from this one
        ctx.mark(_gave_nothing(folder))
        if getattr(exc, "code", None) == "INVALID_BUILD_RECEIPT":
            raise
        if not state.get("best") and attempt > _max_rework():
            raise  # nothing was built and no attempt is left: the run stops here, and running it again builds this part
        result = {"error": str(exc)}
    return {
        "shape": result,
        "backend": "blender",
        "tried": [*(state.get("tried") or []), "blender"],
        "attempt": attempt,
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
        "refused": {"attempts": attempt_of(state), "renders": {}},  # nothing was drawn of it yet: it is there as previous.glb
        "attempt": attempt_of(state) + 1,
        "checks": {**(state.get("checks") or {}), "next": "shape"},
    }


def route_shape(state: dict[str, Any]) -> str | None:
    if (state.get("checks") or {}).get("next") == "shape":
        return "shape"
    return "partcheck" if state["shape"].get("error") else None  # nothing to unwrap: the check sends it back or stops


# ---------------------------------------------------------------- the model websites


def _switch(ctx: Any, state: dict[str, Any], tried: list[str], why: str) -> dict[str, Any]:
    """The person gave this website up: build the part with Blender and leave a doubt behind."""
    site = provider_login.SITES[state["backend"]]["label"]
    ctx.doubt(
        {
            "componentId": component_id(state),
            "tried": attempt_of(state),
            "nodeId": ctx.node_id,
            "what": tr("{label} 原定用 {provider} 建，后来按你的选择改用了 Blender，请过目效果。原因：{why}",
                       label=part_label(state), provider=site, why=why),
        }
    )
    return {
        "backend": "blender",
        "tried": tried,
        "shape": {},
        "ready": False,
        "component": _with_choice(state, "blender", "user", tr("按你的选择建造")),
    }


def ready(state: dict[str, Any]) -> dict[str, Any]:
    """Whether an agent can start on the website, before a picture is drawn for it. The person is asked until it can."""
    ctx: Any = gates.context()
    try:
        website_steps.wait_ready(state["backend"], part_label(state), part=component_id(state), instead=tr("改用 Blender 建"))
    except website_steps.GivenUp as given_up:
        return _switch(ctx, state, [*(state.get("tried") or []), state["backend"]], given_up.why)
    return {"ready": True}


def route_ready(state: dict[str, Any]) -> str:
    if not state.get("ready"):
        return "shape"
    return "picture" if _part_reference(state) is None else "website"


def _part_reference(state: dict[str, Any]) -> Path | None:
    """The picture of this part alone, as it has to become. Only it may leave the modelling workflow, never the concept or a
    four-view sheet."""
    source = state.get("singlePath")
    if source and Path(source).is_file():
        return Path(source)
    return None if wishes(state) else earlier_picture(state)


def _drawn_from(state: dict[str, Any]) -> list[Path]:
    """The concept, and the enlarged crop of the part in it."""
    return [Path(p) for p in (state.get("conceptPath"), (state.get("component") or {}).get("cropPath")) if p and Path(p).is_file()]


def picture(state: dict[str, Any]) -> dict[str, Any]:
    """Draws that picture. It is kept with the part: only a change is drawn anew, once for each."""
    ctx: Any = gates.context()
    comp, change, earlier = state.get("component") or {}, wishes(state), earlier_picture(state)
    refs = _drawn_from(state)
    if not refs:
        raise Problem(422, tr("缺少独立的零件参考图"), code="WORKFLOW_PART_IMAGE_REQUIRED")
    text = f"{part_label(state)} - {comp.get('description') or ''}. Details: {'; '.join(comp.get('details') or [])}."
    text += modelling_brief(state)
    if len(refs) > 1:
        text += " The second reference is an enlarged crop of this part."
    if change:
        text += f"\nRequired change, which goes before the references: {change}"
        if earlier:
            refs.append(earlier)
            text += f"\nReference {len(refs)} is the picture of this part so far. Keep everything the change does not mention."
        for _, path, what in faulty_pictures(state):
            refs.append(path)
            text += f"\nReference {len(refs)} shows {what}. It is a 3D model and no example of how to draw."
    text += inputs.add_to_drawing(ctx.store, state.get("pictures"), refs)
    # With the attempt, because the check can find the same fault twice. A retry of this attempt gets its picture back.
    name = f"single:{component_id(state)}:{attempt_of(state)}:{hashlib.sha256(change.encode()).hexdigest()[:16]}"

    def check(data: bytes) -> None:
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
            if hashlib.sha256(data).hexdigest() in {file_digest(path) for path in refs}:
                raise ValueError("the image model returned a reference unchanged")
        except (OSError, ValueError) as exc:
            raise Problem(502, tr("{label} 的单件图不能用：{reason}", label=part_label(state), reason=exc),
                          code="WORKFLOW_DRAW_FAILED") from exc

    drawn = sheets.ask_picture(ctx, state, name, component_sheets.sheet_prompt(
        text, background=turnaround.key_colour(refs[0]), isolate_only=True), refs, check)
    return {"singlePath": str(drawn.path)}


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
    _save_glb(doc, dst)


def _fetch_model(ctx: Any, state: dict[str, Any], asset_id: str) -> dict[str, Any]:
    target = ctx.new_dir() / f"{component_id(state)}_{state['backend']}.glb"
    _fit_to_contract(Path(ctx.store.asset_path(asset_id)), target, state)
    return {"glbPath": str(target), "scriptPath": None, "assetId": asset_id, **glb_summary(target)}


def website(state: dict[str, Any]) -> dict[str, Any]:
    """The shape from the model website, made by an agent that works on its page."""
    ctx: Any = gates.context()
    comp, attempt, site = state.get("component") or {}, attempt_of(state), state["backend"]
    tried = [*(state.get("tried") or []), site]
    picture = _part_reference(state)
    if picture is None:
        raise Problem(422, tr("缺少独立的零件参考图"), code="WORKFLOW_PART_IMAGE_REQUIRED")
    wanted = website_steps.Task(
        # Done again by the person, this step makes another model. After a crash or a question it goes on with the same one.
        id=website_steps.task_id(ctx.run_id, component_id(state), f"{attempt} {gates.task_id()}", len(tried)), site=site, picture=picture,
        # What has to change comes before the description: a website may take only so many characters.
        description=". ".join(str(x) for x in (comp.get("label"), wishes(state), comp.get("description"), *(comp.get("details") or [])) if x),
        good=SHAPE_ONLY, label=part_label(state))
    try:
        shape_, made = website_steps.generate(
            wanted, lambda asset_id: _fetch_model(ctx, state, asset_id), part=component_id(state), instead=tr("改用 Blender 建"))
    except website_steps.GivenUp as given_up:
        return _switch(ctx, state, tried, given_up.why)
    ctx.log(tr("{label} 在 {provider} 上建好了：{reason}", label=part_label(state), provider=provider_login.SITES[site]["label"],
               reason=made.reason))
    return {
        "shape": shape_,
        "tried": tried,
        "attempt": attempt,
        "unwrapped": {},
        "materials": None,
        "textured": {},
        "checks": {**(state.get("checks") or {}), "next": None},
    }


def route_website(state: dict[str, Any]) -> str:
    return "shape" if state["backend"] == "blender" else "uv"  # given up, or built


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
            routes=("picture", "website", "shape"),
            hidden=True,
            reads=("backend",),
        ),
        NodeSpec(
            "picture",
            tr("画单件图"),
            stage,
            "ai",
            picture,
            next="website",
            hidden=True,
            reads=("backend",), writes=("singlePath",),
        ),
        NodeSpec(
            "website",
            tr("在建模网站上生成"),
            stage,
            "paid",
            website,
            saves="*.glb",
            route=route_website,
            routes=("uv", "shape"),
            hidden=True,
            reads=("backend",), writes=("shape",),
        ),
        *surface_nodes(stage),
    ]
