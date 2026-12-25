"""Agent-directed reference decomposition, before geometry.

Persist the source and a versioned set of independent reference sheets. Only
a separate build request can publish an asset. Geometry never supplies pixels
to these references.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import io
import json
import math
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np
from PIL import Image

from . import fidelity
from .const import const
from .i18n import current_locale, tr, use_locale
from .local_reconstruction import local_file
from .reference_parts import _ReferenceFrame
from .store import Problem, file_digest, read_token

VIEWS = ("iso", "top", "front", "right")
ORTHO_LABELS = {"top": "俯视图", "front": "正视图", "right": "右视图"}  # also used in prompts: stays Chinese


def _ortho_label(key):
    return {"top": tr("俯视图"), "front": tr("正视图"), "right": tr("右视图")}[key]
GENERATION_FIELDS = {"description", "details", "seed", "correction", "radial_counts", "view_notes",
                     "isolate_first", "sheet_path", "top_front"}
WORKFLOW = "image_model_v1"
SERVER_SOURCES = ("channel_redraw", "mcp_redraw")
VALID_SHEET_SOURCES = (*SERVER_SOURCES, "agent_image")


_GUIDE = """Use the original whole concept or full reference sheet BEFORE making geometry.
Call model_3d(action='component_views', params={'ref_image_path':'...'}), or use
ref_4view_path for a 2x2 sheet. For registered tasks use task_id instead of a path,
and keep task_id in every revision. Inspect sourcePath and sourceViews. Identify
complete functional units, occluded surfaces, moving parts, and symmetry.
For every independent unit generate a NEW isolated 2x2 sheet (iso,top / front,right)
from the entire input — either via AssetStudio's configured image extension (API Key
or custom Image MCP configured in AI Channels), or by generating the isolated 2x2
sheet with your own image generation tool (e.g. Nano Banana) and passing `sheet_path`
on that component. Never crop or trace the source, paint over tiles, pass the raw
whole input, or substitute mesh renders. If no server image extension is configured
and you have no image generation tool, ask the user to configure an image API key or
Image MCP extension in AI Channels.

Use the last data.id as top-level job_id. Submit all units in params.components:
[{"id":"core","label":"enclosure","description":"Identify the unit by location, shape and materials. Explain what belongs, which surfaces to complete and which neighbours to exclude.","details":["recessed vent openings","raised edge with inset fasteners"],"center_y_up":[0,0.4,0],"size_y_up":[1,0.8,2]}].
Write specific descriptions and visible detail lists in the source language.
Minimize independent sheets. {kinds}
Start with a few functional assemblies (often 2-4);
keep related surfaces, trim, fasteners and small moving pieces together. Give
each visible feature a home in the assembly's details, including mounts and
connections. Use one donor plus mirror_of for symmetric instances. Split further
only when occlusion or repeated failures require it. Separate pivot nodes may
share one sheet. Check generationPlan to see how many model calls are needed.
generationUsage reports the completed redraw workers in this revision and its
ancestors. Inspect the time spent before adding another independent sheet.
Before generating, submit params.inventory as a map from
component id to a short observation in the original. You may generate in batches.
Compare missingComponents with the original before building. Removing a unit,
converting an independent part to a mirror, or dropping required details or
counts leaves an unresolved planChanges entry. Restore them or give an explicit
params.replan_reason and the corrected inventory. Revisions keep this history.
Use view_notes:{"top":"...","front":"...","right":"...","iso":"..."} to describe
what must be visible, occluded and aligned in each view. Use isolate_first:true
on a small part that remains attached to its neighbours. The image model first
generates an isolated close-up, then a new sheet using that and the full input.
Check the intermediate isolationPath as well as the final image.
For a centred, evenly spaced circular pattern seen face-on, optionally add
radial_counts:{"front":12} (3..24 in top, front or right). Use only a count
visible in the reference. A clear mismatch triggers one retry, then blocks
approval. Inspect check.radialCounts and verify uncertain results visually.
For a small distinct colour feature, add optional landmarks to an independent
unit even after generation. Each entry specifies a name, colour and per-view
boxes [left,top,right,bottom,expectedCount] relative to the subject, 0..1:
[{"name":"indicator","color":"#42ccff","views":{"front":[0,0,1,0.5,2]}}].
Check check.landmarks for missing or extra colour clusters. Exclude hidden
angles. These are local review hints only and never require another model call.
Use mirror_of with a donor id only for genuine symmetric instances of the same
part. Metres, Y up from floor, X right, +Z towards front camera, centred in X,Z.
target_length, the longest dimension in metres, is required in the first call. Optional pivot_y_up. Methods: auto, axial,
component_loft, visual_hull, part_hull. Keep the server alive while generating.
Poll component_views(job_id=data.id) until review or incomplete.
Failed or interrupted units with no sheet are deferred during other revisions.
Retry them explicitly via components:[{"id":"unit"}] or supply revised inputs.
If only saving the review failed, submit components:[] to reuse completed sheets.

Open reviewPath and every sheetPath at native size. The grid is iso,top/front,right.
Read check.projection. Use its redrawViews and correction when they match your
observations. A symmetrical part may legitimately have two identical projections.
Check each view's direction, structure, count, material, connections and hidden
surfaces against the original. Reject missing details, flat fills, cropped edges,
duplicate views and neighbours. If a sheet fails, revise that id with a new seed,
description or details. This regenerates all four views from the whole original.
For targeted corrections submit {id,correction:"what to keep and what to fix",seed}.
This feeds the verified previous generated sheet and full original back to the image model.
Optionally include redraw_views:["front","right"] with correction to resample
only failed angles. The whole original and the unaffected generated angles
stay visible to the image model. Locked views must be prior image-model output.
For localized mistakes restrict that edit with redraw_boxes:{"top":[[0.1,0.2,0.4,0.6]]}.
Each box is [left,top,right,bottom] in one generated tile (0..1, never in the
source). Include room for the missing detail and its joins. Selected angles
without boxes regenerate their entire tile. Other pixels stay identical.
Inspect check.repairEdges for hard cuts at mask boundaries. segmentPx
uses generated tile coordinates. Check the joins before accepting a repair.
Use a self-contained correction for a local repair, naming all affected views.
Never replace tiles manually. Inspect the fresh four-view result again.
Record actual findings for each sheet with params.components like:
[{"id":"core","review":{"accept":true,"sheet_sha256":"<sheetSha256>","views":{"iso":"Describe visible forms","top":"Check footprint","front":"Check symmetry","right":"Check depth"},"details":["Describe the actual openings and where visible","Describe the fasteners and any inferred portion"]}}].
Set accept:false on a failed sheet. It remains blocked until regenerated.
Give one concrete observation per detail in order. You are the reviewer unless
the user requested approval. Each revision gets a NEW job_id. Unchanged sheets
and reviews persist. Use remove=[ids] to remove units. Placement or method edits
do not redraw. When pendingReview and errors are empty, use the latest id with
build_game_asset(params={component_set_id:'cs_...',budget:32000}).
For a high-fidelity hard-surface brief, plan distinct moving assemblies and
author their geometry in Blender from the reviewed reference sheets, using
the MCP workflow below. Match real edge profiles, seams, trim and openings.
Build as many named components together as practical, one object per pivot.
Use the common origin of the reference frame. Render and inspect before
delivery. If structure is
painted on, warped or missing, rebuild those components via model_3d(blender_build,
preserve_parts=true, bake_ao=false, bake_pbr=false). Use actual geometry for
mechanical details, trim and recesses. Keep editable axes separate. Pass
build_game_asset params.component_assets={"core":{"asset_id":"glb-...","nodes":["Case","Trim"],"preserve_nodes":true}}
to replace individual meshes. Omit nodes to take all meshes from that library
asset. preserve_nodes retains one independent root and pivot per mesh, applying
the same group fit and mirror to all. Join fixed details in the source mesh.
Each replacement is fitted to the planned bounds, audited against its
own four views, mirrored as requested and assembled alongside all other parts.
Inspect componentModels, assemblyRenders, contactChecks, independent pivots and
LOD budgets. Compare the three GLBs at the same camera; a triangle target
alone cannot detect lost structure. Check reverse, underside and clay views.
Inspect every componentModels[].inspectionPath at close range in colour and clay.
Rebuild if relief, seams or openings are missing or painted on. For a registered
task use task_complete with params.deliverables.componentReviews keyed by independent
component id, each value {masterSha256:"<componentModels[].masterSha256>",details:["one close-up finding per detail, in order"]}.
If a model.clayRadialCounts view is uncertain, count the actual structural units
in its clay render. Include radialReviews:{front:{count:12,observation:"specific
evidence"}} on that component review. Never approve a mismatch.
Inferred sheets are never held-out observations."""


def kinds_rule():
    """For whoever plans the units, before anything is drawn."""
    return (f"Plan at most {const('model3d.part_kinds')} units that are not a mirror_of or instance_of another one. Placements and "
            "copies are not counted. Only the user changes that number, in Settings > Limits.")


def guide():
    return _GUIDE.replace("{kinds}", kinds_rule())


_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,55}")
_QUEUE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="component-sheets")
_MANIFEST_LOCK = Lock()


def resolve_image_backend(store):
    """Use the global channel. A missing explicit provider must not silently select an agent."""
    if store is not None:
        from .ai import channels
        cfg = channels.get_active_image_config(store)
        if cfg is not None:
            is_mcp = str(cfg.get("protocol") or "").lower() == "mcp_image"
            return {
                "source": "mcp_redraw" if is_mcp else "channel_redraw",
                "model": (
                    f"MCP · {cfg.get('name') or 'Image'} ({cfg.get('model') or 'auto'})"
                    if is_mcp
                    else str(cfg.get("model") or cfg.get("name") or "AI Channel Image")
                ),
            }
    return None


def validate_boxes(boxes, views):
    if not isinstance(boxes, dict) or not boxes or not set(boxes).issubset(views or ()):
        raise ValueError("redraw_boxes 只能指定 redraw_views 选中的生成图视角")
    for regions in boxes.values():
        if not isinstance(regions, list) or not regions:
            raise ValueError("每个待修订视角至少需要 1 个框")
        for rect in regions:
            if (
                not isinstance(rect, list) or len(rect) != 4
                or not all(type(v) in (int, float) and 0 <= v <= 1 for v in rect)
                or rect[2] <= rect[0] or rect[3] <= rect[1]
            ):
                raise ValueError("使用生成图单格内相对坐标 [左,上,右,下]，取值 0..1")


def selected_views(height, width, views, boxes=None):
    """Boolean mask of the pixels a targeted redraw may change, in a 2x2 sheet of VIEWS tiles."""
    if boxes is not None:
        validate_boxes(boxes, views)
    mask = np.zeros((height, width), dtype=bool)
    h, w = height // 2, width // 2
    for i, name in enumerate(VIEWS):
        if name in views:
            y, x = (i // 2) * h, (i % 2) * w
            for left, top, right, bottom in (boxes or {}).get(name, [(0, 0, 1, 1)]):
                mask[y + int(top * h) : y + math.ceil(bottom * h),
                     x + int(left * w) : x + math.ceil(right * w)] = True
    return mask


def _sign_provenance(store, source_sha, sheet_sha, source_kind, model):
    secret = read_token(store.root).encode("utf-8")
    payload = f"{source_sha}:{sheet_sha}:{source_kind}:{model}".encode("utf-8")
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def sheet_prompt(prompt, *, has_draft=False, isolate_only=False, top_front="left"):
    if isolate_only:
        return (
            "Using the attached full reference image, render ONE clean isolated 3/4 studio close-up of ONLY this single component "
            "on a pure solid white (#FFFFFF) background. Completely remove the rest of the assembly and every neighbouring part. "
            "Flat even studio lighting, no shadows, no text, no borders. Component details: " + prompt
        )
    prefix = (
        "Using the attached full reference image"
        + (" and previous component draft" if has_draft else "")
        + ", draw a clean 2x2 four-view studio reference sheet of ONLY this isolated single component on a pure solid white (#FFFFFF) background. "
        "Completely remove the rest of the assembly and all neighbouring parts. "
        "Layout in 4 equal quadrants with clean white margins (no text, no labels, no borders, no dividing lines): "
        "top-left = 3/4 isometric perspective view; "
        f"top-right = top-down orthographic view (front pointing {top_front}); "
        "bottom-left = front orthographic view; "
        "bottom-right = right-side orthographic view (front pointing left). "
        "Exact same scale and proportions across all four quadrants, flat even studio lighting, no ground shadows. "
        "Component details: "
    )
    return prefix + prompt


def _redraw_via_channel(store, src, out, prompt, seed, *, draft=None, redraw_views=None,
                        redraw_boxes=None, isolate=None, top_front="left"):
    """Draws the sheet into `out`. Returns the channel that drew it, with what `media` says about a picture that came out
    smaller than asked for as `warning`."""
    from .media import configured_image

    t0 = time.monotonic()
    calls = 0
    refs, smaller = [Path(src)], None
    if isolate is not None:
        portrait = Path(out).with_name("isolation.png")
        iso_res = configured_image(
            store,
            sheet_prompt(isolate, isolate_only=True),
            [Path(src)],
        )
        calls += 1
        smaller = iso_res.get("warning")
        with Image.open(io.BytesIO(iso_res["imageBytes"])) as im:
            im.convert("RGB").save(portrait)
        refs.append(portrait)
    elif draft is not None:
        refs.append(Path(draft))

    backend = resolve_image_backend(store)  # it may have changed since the sheet was queued
    res = configured_image(
        store,
        sheet_prompt(prompt, has_draft=draft is not None, top_front=top_front),
        refs,
    )
    calls += 1
    with Image.open(io.BytesIO(res["imageBytes"])) as im:
        fresh = im.convert("RGB")
        if draft is not None and redraw_views:
            with Image.open(draft) as d_im:
                base = d_im.convert("RGB")
            if fresh.size != base.size:
                fresh = fresh.resize(base.size, Image.Resampling.LANCZOS)
            base_arr = np.asarray(base).copy()
            fresh_arr = np.asarray(fresh)
            mask = selected_views(*base_arr.shape[:2], redraw_views, redraw_boxes)
            base_arr[mask] = fresh_arr[mask]
            Image.fromarray(base_arr).save(out)
        else:
            fresh.save(out)

    elapsed = round(time.monotonic() - t0, 2)
    log_path = Path(out).with_name("redraw.log")
    events = [json.dumps({"stage": "sampling"}) for _ in range(calls)]
    events.append(json.dumps({"stage": "complete", "elapsed": elapsed, "model": backend["model"], "seed": seed}))
    log_path.write_text("\n".join(events) + "\n", encoding="utf-8")
    return {**backend, "warning": res.get("warning") or smaller}


def _vector(value, key):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or not all(
            type(v) in (float, int) and np.isfinite(v) and abs(v) <= 10000
            for v in value
        )
    ):
        raise Problem(422, tr("{key} 必须是 3 个有限的米制坐标", key=key))
    if key == "size_y_up" and min(value) <= 0:
        raise Problem(422, tr("组件各边长度必须为正"))
    return [float(v) for v in value]


def _check_spec(spec):
    if (
        not isinstance(spec, dict)
        or not isinstance(spec.get("id"), str)
        or not _ID.fullmatch(spec["id"])
    ):
        raise Problem(
            422, tr("组件 id 必须是 1 至 56 位字母、数字、下划线，不能以数字开头")
        )
    if spec["id"].upper() in {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(10)),
        *(f"LPT{i}" for i in range(10)),
    }:
        raise Problem(422, tr("组件 id 与系统保留名称冲突"))
    forbidden = set(spec) & {
        "sheet_origin",
        "regions",
        "focus",
        "patch_views",
    }
    if forbidden:
        raise Problem(
            422,
            tr("组件四视图必须由图像模型从整图生成，不接受 {fields}。请提供 description 与 details，或传入生图结果 sheet_path", fields=sorted(forbidden)),
        )
    other = set(spec) - {
        "id",
        "label",
        "description",
        "details",
        "sheet_path",
        "radial_counts",
        "landmarks",
        "view_notes",
        "top_front",
        "isolate_first",
        "mirror_of",
        "center_y_up",
        "size_y_up",
        "pivot_y_up",
        "seed",
        "method",
        "review",
        "correction",
        "redraw_views",
        "redraw_boxes",
        "placements",
        "instance_of",
        "rotation_y_deg",
        "interfaces",
        "material",
        "palette",
        "triangle_budget",
        "texture_budget_px",
    }
    if other:
        raise Problem(422, tr("未知组件字段 {fields}", fields=sorted(other)))
    if spec.get("top_front", "left") not in ("left", "down"):
        raise Problem(422, "top_front must be left or down")
    if not isinstance(spec.get("label", ""), str) or not isinstance(
        spec.get("description", ""), str
    ):
        raise Problem(422, tr("组件 label 和 description 需要文本"))
    if spec.get("method", "auto") not in (
        "auto",
        "component_loft",
        "visual_hull",
        "part_hull",
        "axial",
    ):
        raise Problem(422, tr("无效组件建模方法"))
    if "redraw_views" in spec:
        selected = spec["redraw_views"]
        if (
            "correction" not in spec
            or not isinstance(selected, list)
            or not 1 <= len(selected) < len(VIEWS)
            or any(key not in VIEWS for key in selected)
            or len(set(selected)) != len(selected)
        ):
            raise Problem(
                422, tr("redraw_views 需搭配 correction，列出 1 到 3 个待重生的视角")
            )
    if "redraw_boxes" in spec:
        try:
            validate_boxes(spec["redraw_boxes"], spec.get("redraw_views"))
        except ValueError as exc:
            raise Problem(422, str(exc)) from exc
    if "correction" in spec:
        note = spec["correction"]
        if not isinstance(note, str) or not note.strip():
            raise Problem(422, tr("correction 需描述保留项与需改正的细节"))
    if type(spec.get("isolate_first", False)) is not bool:
        raise Problem(422, tr("isolate_first 需使用布尔值"))
    if "sheet_path" in spec:
        raw_sheet = spec["sheet_path"]
        if not isinstance(raw_sheet, str) or not raw_sheet.strip():
            raise Problem(422, tr("sheet_path 需指向有效的本地组件四视图图片路径"))
        local_file(raw_sheet, image=True)
        if set(spec) & {"correction", "redraw_views", "redraw_boxes"} or spec.get("isolate_first"):
            raise Problem(422, tr("外部传入 sheet_path 不能与局部重绘或特写参数混用"))
    if "correction" in spec and spec.get("isolate_first"):
        raise Problem(422, tr("请选用重新生成独立特写或修订上版四视图中的一种方式"))
    if "landmarks" in spec:
        from .component_landmarks import validate_landmarks

        try:
            validate_landmarks(spec["landmarks"])
        except ValueError as exc:
            raise Problem(422, tr("landmarks 需要逐视角的细节检查范围和数量。{reason}", reason=exc)) from exc
    if "view_notes" in spec:
        notes = spec["view_notes"]
        if not isinstance(notes, dict) or any(
            k not in VIEWS or not isinstance(v, str) or not v.strip()
            for k, v in notes.items()
        ):
            raise Problem(422, tr("view_notes 仅支持 iso、top、front、right，每格填一段描述"))
    if "details" in spec:
        details = spec["details"]
        if (
            not isinstance(details, list)
            or not details
            or not all(isinstance(d, str) and d.strip() for d in details)
            or len({d.strip() for d in details}) != len(details)
        ):
            raise Problem(
                422, tr("details 需列出互不重复的关键细节，至少一项")
            )
    if "radial_counts" in spec:
        counts = spec["radial_counts"]
        # `radial_repeat` counts them in the picture and cannot tell more of them apart.
        if not isinstance(counts, dict) or any(
            k not in ORTHO_LABELS or type(n) is not int or not 3 <= n <= 24
            for k, n in counts.items()
        ):
            raise Problem(
                422,
                tr("radial_counts 需为正交视角到环形阵列数量的映射，数量为 3 至 24 的整数"),
            )
    if ("mirror_of" in spec or "instance_of" in spec) and set(spec) & (GENERATION_FIELDS | {"review", "landmarks"}):
        raise Problem(422, tr("镜像实例共用源件的生成图和复核记录，请只修订源件"))
    if "mirror_of" in spec and "instance_of" in spec:
        raise Problem(422, tr("不能同时指定 mirror_of 与 instance_of"))
    if "review" in spec and set(spec) & GENERATION_FIELDS:
        raise Problem(422, tr("请在图像生成后单独提交复核"))
    for key in ("center_y_up", "size_y_up", "pivot_y_up"):
        if key in spec:
            _vector(spec[key], key)
    if "mirror_of" in spec and not isinstance(spec["mirror_of"], str):
        raise Problem(422, tr("mirror_of 需要有效的源组件 id"))
    if "instance_of" in spec and not isinstance(spec["instance_of"], str):
        raise Problem(422, tr("instance_of 需要有效的源组件 id"))
    if "rotation_y_deg" in spec and (
        type(spec["rotation_y_deg"]) not in (int, float) or not np.isfinite(spec["rotation_y_deg"])
    ):
        raise Problem(422, tr("rotation_y_deg 必须为有限角度值"))
    if "placements" in spec and not isinstance(spec["placements"], list):
        raise Problem(422, tr("placements 必须为放置列表"))
    if "interfaces" in spec and not isinstance(spec["interfaces"], list):
        raise Problem(422, tr("interfaces 必须为接口列表"))
    if "palette" in spec and not isinstance(spec["palette"], list):
        raise Problem(422, tr("palette 必须为色板列表"))
    if "triangle_budget" in spec and (type(spec["triangle_budget"]) is not int or spec["triangle_budget"] <= 0):
        raise Problem(422, tr("triangle_budget 必须为正整数"))
    if "texture_budget_px" in spec and (
        type(spec["texture_budget_px"]) is not int or not 128 <= spec["texture_budget_px"] <= 4096
    ):
        raise Problem(422, tr("texture_budget_px 需为 128 至 4096 之间的整数"))
    if type(spec.get("seed", 42)) is not int or not 0 <= spec.get("seed", 42) < 2**31:
        raise Problem(422, tr("seed 必须为非负的 31 位整数"))


def _load_source(src, kind):
    if kind == "concept":
        return {"iso": fidelity.load_view(src, is_ref=True)}
    views = fidelity.load_reference_views(src)
    views["right"] = views.pop("side")
    if any(mask.sum() < 16 for _, mask in views.values()):
        raise Problem(422, tr("四视图需要四个有效分图。单张输入请使用 ref_image_path。"))
    return views


def _frame(views, length):
    if "top" not in views:
        return None
    masks = {
        "side" if k == "right" else k: mask
        for k, (_, mask) in views.items()
        if k != "iso"
    }
    alignment = fidelity.hull_alignment(masks)
    return _ReferenceFrame(masks, alignment, length) if alignment else None


def detail_findings(notes, details):
    if (
        not details
        or not isinstance(notes, list)
        or len(notes) != len(details)
        or not all(
            isinstance(note, str) and note.strip()
            for note in notes
        )
    ):
        raise Problem(422, tr("请按 details 顺序逐项描述核对结果"))
    return [note.strip() for note in notes]


def verify_review(item, review):
    if not isinstance(review, dict) or type(review.get("accept", True)) is not bool:
        raise Problem(422, tr("{id} 缺少逐视角复核，review.accept 需使用布尔值", id=item["id"]))
    if review.get("accept", True) and item.get("check", {}).get("requiresRegeneration"):
        raise Problem(
            422, tr("{id} {reason}，请修改描述并重新生成", id=item["id"], reason=_failure_reason(item["check"]))
        )
    if set(review) - {"accept"} != {"sheet_sha256", "views", "details"}:
        raise Problem(
            422,
            tr("{id} 需针对生成图提交 review，包含 sheet_sha256、views 和 details", id=item["id"]),
        )
    if review["sheet_sha256"] != item["sheetSha256"]:
        raise Problem(409, tr("{id} 复核与当前四视图版本不一致", id=item["id"]))
    views = review["views"]
    if (
        not isinstance(views, dict)
        or set(views) != set(VIEWS)
        or not all(
            isinstance(v, str) and v.strip() for v in views.values()
        )
    ):
        raise Problem(
            422, tr("review.views 需逐项描述 iso、top、front、right 四格的复核结果")
        )
    return {
        **({"accept": review["accept"]} if "accept" in review else {}),
        "sheet_sha256": item["sheetSha256"],
        "views": views,
        "details": detail_findings(review["details"], item["details"]),
    }


def verify_origin(item, source_sha, store=None):
    g = item.get("generation", {})
    if "isolationSha256" in g or "isolationPath" in item:
        portrait = (store.resolve(item["sheetPath"]) if store is not None else Path(item["sheetPath"])).with_name("isolation.png")
        iso = str(store.resolve(item["isolationPath"])) if store is not None and item.get("isolationPath") else item.get("isolationPath")
        if (
            str(portrait) != iso
            or not portrait.is_file()
            or file_digest(portrait) != g.get("isolationSha256")
        ):
            raise Problem(409, tr("{id} 独立特写已变化，请重新生成", id=item["id"]))
    src_kind = item.get("source")
    model_name = g.get("model")
    if (
        src_kind not in VALID_SHEET_SOURCES
        or not isinstance(model_name, str)
        or not model_name.strip()
        or g.get("sourceSha256") != source_sha
        or g.get("sheetSha256") != item["sheetSha256"]
        or any(
            item.get("views", {}).get(k, {}).get("source") != src_kind
            for k in VIEWS
        )
    ):
        raise Problem(
            409, tr("{id} 缺少整图生成记录，请重新生成或传入独立四视图", id=item["id"])
        )
    sig = g.get("signature")
    if store is not None and (sig is not None or src_kind in ("channel_redraw", "mcp_redraw")):
        expected_sig = _sign_provenance(store, source_sha, item["sheetSha256"], src_kind, model_name)
        if not isinstance(sig, str) or not hmac.compare_digest(sig, expected_sig):
            raise Problem(
                409, tr("{id} 生成签名校验失败，请通过服务端生图通道重新生成四视图", id=item["id"])
            )


def _failure_reason(check):
    reasons = []
    evidence = check["isolation"]
    if len(evidence["wholeViewMatches"]) >= 2:
        reasons.append(tr("多格疑似混入整机"))
    elif evidence.get("strongWholeMatch"):
        reasons.append(tr("斜视图大范围特征点与原图一致，疑似保留了整机"))
    if check.get("projection", {}).get("status") == "mismatch":
        reasons.append(check["projection"]["correction"])
    for key, row in check.get("radialCounts", {}).items():
        if row["status"] == "mismatch":
            reasons.append(
                tr("{view}环形阵列应为 {expected} 个，检测到 {count} 个", view=_ortho_label(key), expected=row["expected"], count=row["count"])
            )
    return "，".join(reasons)


def _sheet_check(path, source_views=None, radial_counts=None, size_y_up=None, landmarks=None, *, top_front="left"):
    views = fidelity.load_reference_views(path)
    counts = {k: int(m.sum()) for k, (_, m) in views.items()}
    if min(counts.values()) < 16:
        raise ValueError(tr("组件四视图有空格，请更换该件参考"))
    check = fidelity.reference_ceiling({k: views[k][1] for k in fidelity.ORTHO_VIEWS}, top_front=top_front)
    if not check.get("available"):
        raise ValueError(tr("组件四视图缺少完整的正交参考"))
    from .component_evidence import isolation
    from .component_projection import analyze_projection

    views["right"] = views.pop("side")
    result = {
        k: check.get(k)
        for k in ("geometryCeiling", "verdict", "worstView", "crossViewAspectErrorPct")
    }
    result["isolation"] = isolation(source_views or {}, views)
    result["projection"] = analyze_projection(views, size_y_up, top_front=top_front)
    if landmarks:
        from .component_landmarks import landmark_report

        result["landmarks"] = landmark_report(views, landmarks)
    evidence = result["isolation"]
    iso = evidence["comparison"].get("iso", {})
    if iso.get("sharedLandmarks", 0) >= 32 and iso.get("landmarkSpan", 0) >= 0.4:
        evidence["strongWholeMatch"] = True
    if radial_counts:
        from .component_repeat import radial_repeat

        result["radialCounts"] = {}
        for key, expected in radial_counts.items():
            measured = radial_repeat(*views[key])
            status = (
                "uncertain"
                if not measured
                else "match"
                if measured["count"] == expected
                else "mismatch"
            )
            result["radialCounts"][key] = {
                "expected": expected,
                "status": status,
                **(measured or {}),
            }
    result["requiresRegeneration"] = bool(_failure_reason(result))
    result["geometryVerdict"] = result["verdict"]
    if result["requiresRegeneration"]:
        result["verdict"] = "regenerate"
    elif (
        evidence["wholeViewMatches"]
        or result["projection"]["issues"]
        or result.get("landmarks", {}).get("issues")
        or evidence["similarViewPairs"]
        or any(
            row["status"] == "uncertain"
            for row in result.get("radialCounts", {}).values()
        )
    ):
        result["verdict"] = "review_required"
    return result


def _source_path(folder):
    return folder / "source.png"


def _publish_path(staged, destination, *, replace=False):
    # A Windows reader can briefly hold an open handle on a staged file or
    # its directory. Retry the atomic move, never the image-generation job.
    for attempt in range(6):
        try:
            with _MANIFEST_LOCK:
                if replace:
                    os.replace(staged, destination)
                else:
                    if destination.exists():
                        raise FileExistsError(destination)
                    staged.rename(destination)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.01 * (attempt + 1))


def _save(folder, data):
    # A desktop poller and an MCP process may recover the same dead job.
    temp = folder / f"progress-{uuid4().hex}.tmp"
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )
    _publish_path(temp, folder / "manifest.json", replace=True)


def _folder(store, job_id):
    if not isinstance(job_id, str) or not re.fullmatch("cs_[a-f0-9]{20}", job_id):
        raise Problem(422, tr("无效的组件参考集编号"))
    return store.exports / "component_views" / job_id


def _owner_exited(pid):
    # Old manifests have no owner. Never use a time limit to infer death:
    # queued jobs and long model calls can be silent for many minutes.
    if type(pid) is not int or not 0 < pid < 2**31 or pid == os.getpid():
        return False
    try:
        if os.name == "nt":
            # os.kill(pid, 0) is NOT a harmless existence check on Windows.
            import _winapi

            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
            try:
                return _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0
            finally:
                _winapi.CloseHandle(handle)
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError as exc:
        # ERROR_INVALID_PARAMETER for a PID that no longer exists. Access
        # denied or any other inconclusive result must leave the job alone.
        return os.name == "nt" and getattr(exc, "winerror", None) == 87
    return False


def _read_manifest(path):
    with _MANIFEST_LOCK:
        snapshot = path.read_text("utf8")
    return json.loads(snapshot)


def load_set(store, job_id):
    path = _folder(store, job_id) / "manifest.json"
    if not path.is_file():
        raise Problem(404, tr("找不到组件参考集"))
    data = _read_manifest(path)
    if data.get("stage") == "generating" and _owner_exited(data.get("ownerPid")):
        # The owner may have finished successfully just before exiting.
        latest = _read_manifest(path)
        if latest.get("stage") == "generating" and latest.get("ownerPid") == data["ownerPid"]:
            _interrupt(path.parent, latest, tr("生成进程已退出"))
        return latest
    return data


def _summary(data):
    result = {k: v for k, v in data.items() if k not in ("specs", "planRequirements", "ownerPid")}
    # Preserve the MCP field's original single-hash shape for existing clients.
    if result.get("rejectedSheets"):
        result["rejectedSheets"] = {
            k: v[-1] if isinstance(v, list) else v for k, v in result["rejectedSheets"].items()
        }
    return result


def _review(folder, data, store=None):
    parts = []
    plan = data.get("generationPlan")
    summary = ""
    if plan:
        summary = (
            "<p>"
            + tr(
                "独立四视图 {sheets} 套 · 镜像实例 {mirrors} 个 · 本轮沿用 {reused} 套",
                sheets=plan["independentSheets"], mirrors=plan["mirrorInstances"], reused=plan["reusedSheets"],
            )
            + "</p>"
        )
        if plan.get("deferred"):
            summary += "<p>" + tr("上轮未完成 {n} 套，本轮未重试。", n=len(plan["deferred"])) + "</p>"
        if plan["regenerate"]:
            summary += "<p>" + tr(
                "本轮计划生成 {n} 套，预计至少调用模型 {calls} 次，重试另计。",
                n=len(plan["regenerate"]), calls=plan["minimumModelCalls"],
            ) + "</p>"
    usage = data.get("generationUsage", {})
    if usage.get("totalCalls"):
        summary += "<p>" + tr(
            "累计完成 {n} 次图像推理，生成进程用时约 {seconds} 秒，含加载模型和重试。",
            n=usage["totalCalls"], seconds=f'{usage["totalSeconds"]:.0f}',
        ) + "</p>"
    names = {"iso": tr("斜视"), "front": tr("正视"), "right": tr("右视"), "top": tr("俯视")}
    for error in data.get("errors", []):
        parts.append(
            f"<article><h2>{html.escape(tr('{id} · 待修订', id=error['id']))}</h2>"
            f"<p>{html.escape(error['message'])}</p></article>"
        )
    for item in data["components"]:
        key = item["id"]
        label = html.escape(item["label"])
        check = item.get("check", {})
        note = html.escape(" · ".join(item.get("warnings", [])))
        img = html.escape(
            (store.resolve(item["sheetPath"]) if store is not None else Path(item["sheetPath"])).relative_to(folder).as_posix(), quote=True
        )
        if item.get("mirrorOf"):
            desc = tr("镜像共用 {id}", id=item["mirrorOf"])
        elif item.get("instanceOf"):
            desc = tr("实例复用 {id}", id=item["instanceOf"])
        else:
            desc = tr("{model} · 种子 {seed}", model=item["generation"].get("model", ""), seed=item["generation"]["seed"])
        review = item.get("review")
        state = (
            tr("随源件核对")
            if (item.get("mirrorOf") or item.get("instanceOf"))
            else (tr("Agent 已核对") if review else tr("待逐项核对"))
        )
        if check.get("requiresRegeneration") or (
            review and not review.get("accept", True)
        ):
            state = tr("已退回 · 需要重新生成")
        evidence = ""
        if review:
            evidence = (
                "<details><summary>" + html.escape(tr("四格复核")) + "</summary>"
                + "".join(
                    f"<div>{names[k]} · {html.escape(review['views'][k])}</div>"
                    for k in VIEWS
                )
                + "</details>"
            )
        details = "".join(
            "<li>"
            + html.escape(d)
            + (" · " + html.escape(review["details"][i]) if review else "")
            + "</li>"
            for i, d in enumerate(item.get("details", []))
        )
        parts.append(
            f"<article><h2>{label}</h2><span>{key} · {desc} · {state}</span>"
            f'<a href="{img}"><img src="{img}" alt="{label}"></a>'
            f"<ul>{details}</ul>{evidence}"
            f"<p>{html.escape(tr('视图几何一致性 {score}', score=check.get('geometryCeiling', '—')))}　{note}</p></article>"
        )
    css = """*{box-sizing:border-box}body{font:15px/1.6 system-ui,sans-serif;background:#f3f5f8;color:#142e38;margin:0 auto;max-width:1500px;padding:3vw}
h1,h2,p{margin:0 0 8px}span,p{color:#475e69}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:24px}
header{display:flex;gap:30px;align-items:center;padding:16px 0 30px;flex-wrap:wrap}header img{width:min(355px,90vw);max-height:320px;object-fit:contain}
article{background:#fff;padding:22px;border-radius:10px;border:1px solid #dbe5e7}article img{width:100%;display:block;object-fit:contain;max-height:650px}article p{font-size:14px;color:#84501c}
"""
    page = (
        '<!doctype html><html lang="' + current_locale() + '"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        "<title>" + html.escape(tr("组件四视图")) + " · AssetStudio</title><style>\n" + css + "</style>"
        '<header><a href="source.png"><img src="source.png" alt="' + html.escape(tr("原始输入"), quote=True) + '"></a>'
        "<div><h1>" + html.escape(tr("组件四视图")) + "</h1>\n"
        "<p>" + html.escape(tr("左上斜视，右上俯视，左下正视，右下右视。点击图片检查原始分辨率。")) + "</p>\n"
        "<p>" + html.escape(tr("图像模型依据完整原图逐件生成。遮挡面为推断。轮廓一致性不能确认结构细节。")) + "</p>"
    )
    (folder / "review.html").write_text(
        page + summary + "</div></header><main>" + "".join(parts) + "</main></html>", encoding="utf8"
    )
    data["reviewPath"] = str(folder / "review.html")


def _check_locked_views(draft, out, selected, boxes=None):
    with Image.open(draft) as before, Image.open(out) as after:
        if before.size != after.size:
            raise ValueError(tr("定向重绘后画幅发生变化"))
        a, b = np.asarray(before.convert("RGB")), np.asarray(after.convert("RGB"))
    h, w = a.shape[0] // 2, a.shape[1] // 2
    issues = []
    if boxes:
        from .component_projection import repair_edges

        allowed = selected_views(*a.shape[:2], selected, boxes)
        if np.any((a != b).any(axis=2) & ~allowed):
            raise ValueError(tr("定向重绘改变了框外像素，请检查生成图"))
    for i, name in enumerate(VIEWS):
        y, x = i // 2 * h, i % 2 * w
        changed = not np.array_equal(a[y : y + h, x : x + w], b[y : y + h, x : x + w])
        if changed != (name in selected):
            raise ValueError(tr("定向重绘结果与所选视角不符，请复核 {name}", name=name))
        if boxes and name in boxes:
            tile = np.s_[y : y + h, x : x + w]
            issues.extend(repair_edges(name, a[tile], b[tile], allowed[tile]))
    return issues


def _generate_sheet(item, spec, source, source_sha, views, out, prior, *, store=None):
    description, details, seed = (
        spec["description"],
        spec["details"],
        spec.get("seed", 42),
    )
    if resolve_image_backend(store) is None:
        raise Problem(422, tr("没有可用的图像模型。请在「AI 渠道」配置图像模型（图像 API Key 或生图 MCP 扩展），或由 Agent 用自己的出图工具画好每件的四视图，通过 sheet_path 传入。组件生成已停止，不会裁图或绕过生图通道。"))
    prompt = (
        description.strip() + "。逐项保留这些可见细节：" + "、".join(details) + "。"
    )
    if len(views) == 4:
        prompt += "对照原图同一格的视角重绘，每格沿用原来观察方向，不能把正视或侧视旋转成俯视。"
    top_front = spec.get("top_front", "left")
    orientation = {"top_front": top_front} if "top_front" in spec else {}
    if spec.get("size_y_up") and (spec.get("view_notes") or orientation):
        x, y, z = spec["size_y_up"]
        top_aspect = x / z if top_front == "down" else z / x
        prompt += (
            f"保持零件固有长宽高。各投影外轮廓宽高比分别约为俯视{top_aspect:.2f}、"
            f"正视{x / y:.2f}、右视{z / y:.2f}。勿把比例数字写在图上。"
        )
    radial = spec.get("radial_counts")
    for key, count in (radial or {}).items():
        prompt += f"{ORTHO_LABELS[key]}的环形阵列正对镜头，沿圆周均布恰好{count}个单元，相邻夹角{360 / count:.3g}度。"
    if file_digest(source) != source_sha:
        raise ValueError(tr("原图已变化，请重建参考集"))
    guidance = {}
    if spec.get("view_notes"):
        labels = {"iso": "左上斜视", "top": "右上俯视", "front": "左下正视", "right": "右下右视"}
        for angle, note in spec["view_notes"].items():
            prompt += f"{labels[angle]}：{note.strip()}。"
        guidance["viewNotes"] = spec["view_notes"]
    draft = None
    if "correction" in spec:
        verify_origin(prior, source_sha, store=store)
        draft = store.resolve(prior["sheetPath"]) if store is not None else Path(prior["sheetPath"])
        prompt += "本轮最重要的修正要求：" + spec["correction"]
        guidance.update({
            "correction": spec["correction"],
            "draftSha256": prior["sheetSha256"],
        })
    selected = spec.get("redraw_views")
    if selected:
        guidance["redrawViews"] = selected
        if spec.get("redraw_boxes"):
            guidance["redrawBoxes"] = spec["redraw_boxes"]
    for attempt in range(2):
        edge_issues = []
        if draft is not None:
            if file_digest(draft) != prior["sheetSha256"]:
                raise ValueError(tr("修订所依据的生成图已被外部修改，请从整图重新生成"))
            if selected:
                drawn = _redraw_via_channel(
                    store, source, out, prompt, seed,
                    draft=draft, redraw_views=selected, redraw_boxes=spec.get("redraw_boxes"), **orientation,
                )
                edge_issues = _check_locked_views(draft, out, selected, spec.get("redraw_boxes"))
            else:
                drawn = _redraw_via_channel(store, source, out, prompt, seed, draft=draft, **orientation)
            if file_digest(draft) != prior["sheetSha256"]:
                raise ValueError(tr("生成过程中上版参考被修改，请重新生成"))
        elif spec.get("isolate_first"):
            iso_desc = description.strip() + "，" + "、".join(details)
            drawn = _redraw_via_channel(store, source, out, prompt, seed, isolate=iso_desc, **orientation)
            portrait = out.with_name("isolation.png")
            if not portrait.is_file() or file_digest(portrait) in {source_sha, file_digest(out)}:
                raise ValueError(tr("独立特写缺失或重复，请重新生成"))
            item["isolationPath"] = str(portrait)
            guidance["isolationSha256"] = file_digest(portrait)
        else:
            drawn = _redraw_via_channel(store, source, out, prompt, seed, **orientation)
        if file_digest(source) != source_sha:
            raise ValueError(tr("生成期间原图已变化，请重建参考集"))
        check = _sheet_check(out, views, radial, spec.get("size_y_up"), spec.get("landmarks"), top_front=top_front)
        comparisons = check["isolation"]["comparison"]
        if len(comparisons) == len(VIEWS) and all(
            v["silhouetteIoU"] >= 0.995 and v["meanRgbError"] <= 1
            for v in comparisons.values()
        ):
            raise ValueError(tr("图像模型返回了原始整图，请重写组件描述后再生成"))
        if not check["requiresRegeneration"] or attempt:
            break
        guidance["rejectedSeed"] = seed
        failed = [
            k
            for k, row in check.get("radialCounts", {}).items()
            if row["status"] == "mismatch"
        ]
        if check["projection"]["status"] == "mismatch":
            failed.extend(check["projection"]["redrawViews"])
        guidance["rejectedViews"] = sorted(
            set(check["isolation"]["wholeViewMatches"]) | set(failed)
        )
        guidance["retryReason"] = _failure_reason(check)
        retry_views = guidance["rejectedViews"]
        if selected and any(key not in selected for key in retry_views):
            # A retry cannot change a locked projection.
            guidance["retrySkipped"] = "locked_view"
            break
        first = out.rename(out.with_name("rejected.png"))
        portrait = out.with_name("isolation.png")
        # Reuse only the same call's verified model output. A few failed
        # projections need not cost the unaffected directions/close-up.
        if draft is None and (spec.get("view_notes") or spec.get("isolate_first")) and 0 < len(retry_views) <= 2:
            draft = first
            first_sha = file_digest(first)
            prior = {
                "sheetSha256": first_sha,
                "views": {k: {"source": drawn["source"], "seed": seed, "sheetSha256": first_sha} for k in VIEWS},
            }
            selected = retry_views
            guidance.update(draftSha256=first_sha, redrawViews=selected, autoCorrection=True)
        elif portrait.is_file():
            portrait.rename(out.with_name("rejected-isolation.png"))
        log = out.with_name("redraw.log")
        if log.exists():
            log.rename(out.with_name("rejected.log"))
        seed = (seed + 1) % 2**31
        if check["projection"]["status"] == "mismatch":
            prompt = check["projection"]["correction"] + prompt
        elif failed:
            prompt = (
                "请首先修正数量："
                + guidance["retryReason"]
                + "。确保所有视角数量一致。"
                + prompt
            )
        else:
            prompt = (
                "只画一个拆下来的零部件，彻底移除完整产品、底座与所有相邻组件。"
                + prompt
            )
    if edge_issues:
        check["repairEdges"] = edge_issues
    if drawn["warning"]:
        item["warnings"].append(drawn["warning"])
    if check["requiresRegeneration"]:
        item["warnings"].append(tr("{reason}，需重新生成对应视角", reason=_failure_reason(check)))
    for key, row in check.get("radialCounts", {}).items():
        if row["status"] == "uncertain":
            item["warnings"].append(
                tr("{view}无法可靠计数，需核对是否有 {expected} 个重复单元", view=_ortho_label(key), expected=row["expected"])
            )
    digest = file_digest(out)
    src_kind, model_name = drawn["source"], drawn["model"]
    gen_meta = dict(
        model=model_name,
        description=description,
        seed=seed,
        sourceSha256=source_sha,
        sheetSha256=digest,
        **guidance,
    )
    if store is not None:
        gen_meta["signature"] = _sign_provenance(store, source_sha, digest, src_kind, model_name)
    item.update(
        sheetPath=str(out),
        sheetSha256=digest,
        check=check,
        source=src_kind,
        details=details,
        views={
            k: (
                {"source": src_kind, "seed": seed, "sheetSha256": digest}
                if not selected or k in selected
                else {
                    **prior["views"][k],
                    "sheetSha256": prior["views"][k].get(
                        "sheetSha256", prior["sheetSha256"]
                    ),
                }
            )
            for k in VIEWS
        },
        generation=gen_meta,
    )
    item["warnings"].append(tr("整图生成，遮挡面为推断。请逐件核对数量、方向、材质和细节"))


def _ingest_agent_sheet(item, spec, source_sha, views, out):
    src_path = local_file(spec["sheet_path"], image=True)
    with Image.open(src_path) as im:
        im.convert("RGB").save(out)
    digest = file_digest(out)
    if digest == source_sha:
        out.unlink(missing_ok=True)
        raise ValueError(tr("sheet_path 不能直接使用整机原图，请传入该组件的独立四视图"))
    check = _sheet_check(out, views, spec.get("radial_counts"), spec.get("size_y_up"), spec.get("landmarks"),
                         top_front=spec.get("top_front", "left"))
    comparisons = check["isolation"]["comparison"]
    if len(comparisons) == len(VIEWS) and all(
        v["silhouetteIoU"] >= 0.995 and v["meanRgbError"] <= 1
        for v in comparisons.values()
    ):
        out.unlink(missing_ok=True)
        raise ValueError(tr("组件四视图与原始整图完全一致，请传入独立组件的四视图"))
    description = spec["description"].strip()
    details = [d.strip() for d in spec["details"]]
    item.update(
        source="agent_image",
        sheetPath=str(out),
        sheetSha256=digest,
        description=description,
        details=details,
        views={k: {"source": "agent_image", "sheetSha256": digest} for k in VIEWS},
        generation={
            "model": "Agent Image Tool",
            "sourceSha256": source_sha,
            "sheetSha256": digest,
            "seed": int(spec.get("seed", 0)),
            "description": description,
            "details": details,
        },
        check=check,
    )
    if check["requiresRegeneration"]:
        item["warnings"].append(tr("{reason}，需重新生成对应视角", reason=_failure_reason(check)))
    item["warnings"].append(tr("Agent 生图工具生成，遮挡面为推断。请逐件核对数量、方向、材质和细节"))


def _make(folder, spec, views, source_sha, rows, prior, *, store=None):
    key = spec["id"]
    dest = folder / "parts" / key
    dest.mkdir(parents=True, exist_ok=False)
    out = dest / "sheet.png"
    item = {
        "id": key,
        "label": spec.get("label") or key,
        "method": spec.get("method", "auto"),
        "warnings": [],
    }
    source = _source_path(folder)
    if "mirror_of" in spec or "instance_of" in spec:
        is_mirror = "mirror_of" in spec
        donor_key = spec["mirror_of"] if is_mirror else spec["instance_of"]
        donor = next((v for v in rows if v["id"] == donor_key), None)
        if not donor or donor.get("mirrorOf") or donor.get("instanceOf"):
            raise ValueError(tr("mirror_of 必须指向前面已完成的独立组件"))
        item.update(
            source="mirror" if is_mirror else "instance",
            **({"mirrorOf": donor["id"]} if is_mirror else {"instanceOf": donor["id"]}),
            sheetPath=donor["sheetPath"],
            sheetSha256=donor["sheetSha256"],
            check=donor["check"],
        )
        for field in ("centerYUp", "sizeYUp", "pivotYUp"):
            if field in donor:
                value = list(donor[field])
                if is_mirror and field != "sizeYUp":
                    value[0] *= -1
                item[field] = value
        if is_mirror:
            item["warnings"].append(tr("共用源组件四视图，装配时沿 X 轴镜像"))
        else:
            item["warnings"].append(tr("共用源组件四视图，一次建模多处实例复用"))
    elif prior and "correction" not in spec:
        verify_origin(prior, source_sha, store=store)
        shutil.copyfile(store.resolve(prior["sheetPath"]) if store is not None else prior["sheetPath"], out)
        if file_digest(out) != prior["sheetSha256"]:
            raise ValueError(tr("生成图已被修改，请通过 description 或 seed 重新生成"))
        item.update(prior)
        item["sheetPath"] = str(out)
        if (
            "projection" not in item["check"]
            or prior.get("sizeYUp") != spec.get("size_y_up")
            or prior.get("landmarks", []) != spec.get("landmarks", [])
        ):
            item["check"] = _sheet_check(
                out, views, spec.get("radial_counts"), spec.get("size_y_up"), spec.get("landmarks"),
                top_front=spec.get("top_front", "left"),
            )
            if prior["check"].get("repairEdges"):
                item["check"]["repairEdges"] = prior["check"]["repairEdges"]
        if "isolationPath" in prior:
            portrait = out.with_name("isolation.png")
            shutil.copyfile(store.resolve(prior["isolationPath"]) if store is not None else prior["isolationPath"], portrait)
            if file_digest(portrait) != item["generation"]["isolationSha256"]:
                raise ValueError(tr("独立特写已被修改，请重新生成"))
            item["isolationPath"] = str(portrait)
    elif "sheet_path" in spec:
        _ingest_agent_sheet(item, spec, source_sha, views, out)
    else:
        _generate_sheet(item, spec, source, source_sha, views, out, prior, store=store)
    for field, prop in (
        ("centerYUp", "center_y_up"),
        ("sizeYUp", "size_y_up"),
        ("pivotYUp", "pivot_y_up"),
    ):
        if prop in spec:
            item[field] = _vector(spec[prop], prop)
    for field, prop in (
        ("rotationYDeg", "rotation_y_deg"),
        ("material", "material"),
        ("palette", "palette"),
        ("triangleBudget", "triangle_budget"),
        ("textureBudgetPx", "texture_budget_px"),
    ):
        if prop in spec:
            item[field] = spec[prop]
    if "placements" in spec:
        _pl_map = {
            "center_y_up": "centerYUp",
            "size_y_up": "sizeYUp",
            "pivot_y_up": "pivotYUp",
            "rotation_y_deg": "rotationYDeg",
            "rotation_x_deg": "rotationXDeg",
            "rotation_z_deg": "rotationZDeg",
            "mirror_x": "mirrorX",
        }
        item["placements"] = [
            ({_pl_map.get(k, k): v for k, v in pl.items()} if isinstance(pl, dict) else pl)
            for pl in spec["placements"]
        ]
    if "interfaces" in spec:
        _if_map = {
            "neighbour_id": "neighbourId",
            "attach_point_y_up": "attachPointYUp",
            "attach_normal_y_up": "attachNormalYUp",
            "mating_shape": "matingShape",
            "mating_size_m": "matingSizeM",
            "clearance_tolerance_m": "clearanceToleranceM",
        }
        item["interfaces"] = [
            ({_if_map.get(k, k): v for k, v in inf.items()} if isinstance(inf, dict) else inf)
            for inf in spec["interfaces"]
        ]
    if not ("sizeYUp" in item and "centerYUp" in item):
        item["warnings"].append(tr("组装前需要补充 center_y_up、size_y_up"))
    if item["source"] not in ("mirror", "instance"):
        from .component_evidence import placement_warnings

        if spec.get("landmarks"):
            item["landmarks"] = spec["landmarks"]
        else:
            item.pop("landmarks", None)
        item["warnings"] = [
            v
            for v in item["warnings"]
            if not v.startswith(
                ("四格轮廓冲突", "与整机原图高度", "参考与装配尺寸", "组件视角疑似重复", "投影核对", "局部核对")
            )
        ]
        if (item["check"].get("geometryCeiling") or 0) < 85:
            item["warnings"].append(
                "四格轮廓冲突，请核对正交方向和比例，必要时重新生成该件"
            )
        item["warnings"].extend(placement_warnings(item))
        item["warnings"].extend(
            "投影核对 · " + issue["message"] for issue in item["check"]["projection"]["issues"]
        )
        item["warnings"].extend(
            "局部核对 · " + issue["message"] for issue in item["check"].get("landmarks", {}).get("issues", [])
        )
        if item["check"].get("repairEdges"):
            if not item["check"]["requiresRegeneration"]:
                item["check"]["verdict"] = "review_required"
            item["warnings"].extend(
                "局部核对 · " + issue["message"] for issue in item["check"]["repairEdges"]
            )
    return item


def _record_generation_usage(folder, usage):
    """Read only completed local worker logs. Copies and mirrors never cost a model call."""
    for name in ("redraw.log", "rejected.log"):
        path = folder / name
        if not path.is_file():
            continue
        try:
            with path.open(encoding="utf8", errors="replace") as log:
                calls = 0
                for line in log:
                    if not line.startswith("{"):
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if event.get("stage") == "sampling":
                        calls += 1
                    seconds = event.get("elapsed")
                    if (event.get("stage") == "complete" and calls
                            and type(seconds) in (int, float) and 0 <= seconds <= 86400):
                        for field in ("calls", "totalCalls"):
                            usage[field] += calls
                        for field in ("seconds", "totalSeconds"):
                            usage[field] = round(usage[field] + seconds, 2)
                        break
        except FileNotFoundError:
            continue


def _inherited_usage(store, parent):
    """Resume a revision chain, including local jobs predating usage counters."""
    result = {"calls": 0, "seconds": 0, "totalCalls": 0, "totalSeconds": 0}
    seen = set()
    while parent and parent["id"] not in seen:
        seen.add(parent["id"])
        if parent.get("usageVersion") == 1:
            for field in ("totalCalls", "totalSeconds"):
                result[field] = round(result[field] + parent["generationUsage"][field], 2)
            break
        folder = _folder(store, parent["id"])
        for part in (folder / "parts").glob("*"):
            if part.is_dir() and not part.is_symlink():
                _record_generation_usage(part, result)
        ancestor = parent.get("parentId")
        if not ancestor:
            break
        try:
            prior = _read_manifest(_folder(store, ancestor) / "manifest.json")
        except FileNotFoundError:
            break
        except Problem as exc:
            if exc.status == 404:
                break
            raise
        if prior.get("id") != ancestor or prior.get("sourceSha256") != parent.get("sourceSha256"):
            break
        parent = prior
    result.update(calls=0, seconds=0)
    return result


def _generate_rows(folder, data, views, keep, *, store=None):
    rows = data["components"]
    plan = data["generationPlan"]
    # Checkpoint reused sheets before starting slow generation, even when the
    # first item in the submitted list needs redrawing. Restore order on exit.
    for spec in sorted(
        data["specs"], key=lambda s: ("mirror_of" in s or "instance_of" in s, s["id"] in plan["regenerate"])
    ):
        if spec["id"] in plan.get("deferred", ()):
            continue
        data["activeComponent"] = spec["id"]
        _save(folder, data)
        try:
            row = _make(
                folder, spec, views, data["sourceSha256"], rows, keep.get(spec["id"]),
                store=store,
            )
            is_alias = bool(row.get("mirrorOf") or row.get("instanceOf"))
            if (
                row.get("review", {}).get("accept") is not False
                and not is_alias
                and row["sheetSha256"] in data["rejectedSheets"].get(spec["id"], ())
            ):
                raise ValueError(tr("重新生成的结果与已退回图片完全相同，请修改描述或种子"))
            if row["check"].get("requiresRegeneration") and not is_alias:
                why = _failure_reason(row["check"])
                data["errors"].append(
                    {"id": spec["id"], "message": tr("{reason}。请重新生成对应视角。", reason=why)}
                )
            if not is_alias and any(
                r["sheetSha256"] == row["sheetSha256"] for r in rows
            ):
                raise ValueError(
                    tr("重复的组件四视图，请重写描述。对称实例可使用 mirror_of")
                )
            rows.append(row)
        except Exception as exc:  # noqa: BLE001 - keep other independent components recoverable
            data["errors"].append({"id": spec["id"], "message": str(exc) or type(exc).__name__})
        if spec["id"] in plan["regenerate"]:
            _record_generation_usage(folder / "parts" / spec["id"], data["generationUsage"])
    # Include the last completed row even if the owner exits writing review.html.
    data.pop("activeComponent", None)
    _save(folder, data)


def _finish(folder, data, *, review=False, store=None):
    rows = data["components"]
    order = {spec["id"]: i for i, spec in enumerate(data["specs"])}
    rows.sort(key=lambda row: order[row["id"]])
    data.pop("activeComponent", None)
    data.pop("ownerPid", None)
    data["stage"] = "incomplete" if data["errors"] else "review"
    data["rejected"] = [
        r["id"] for r in rows if r.get("review", {}).get("accept") is False
    ]
    data["pendingReview"] = [
        r["id"]
        for r in rows
        if not (r.get("mirrorOf") or r.get("instanceOf"))
        and (not r.get("review") or r["id"] in data["rejected"])
    ]
    if review:
        _review(folder, data, store=store)
    _save(folder, data)


def _interrupt(folder, data, message):
    completed = {row["id"] for row in data["components"]}
    failed = {error["id"] for error in data["errors"]}
    accounted = completed | failed
    missing = [s["id"] for s in data["specs"] if s["id"] not in accounted]
    if not missing:
        data["errors"].append(
            {"id": data["id"], "message": tr("{message}。提交 components=[] 可沿用现有图片重建复核页", message=message)}
        )
    for key in missing:
        data["errors"].append({"id": key, "message": tr("{message}。请指定该组件重新生成", message=message)})
    _finish(folder, data)


def _generate(folder, data, views, keep, store=None):
    try:
        _generate_rows(folder, data, views, keep, store=store)
        _finish(folder, data, review=True, store=store)
    except Exception as exc:  # noqa: BLE001 - background exceptions must reach the polling client
        _interrupt(folder, data, tr("生成任务中断，{reason}", reason=exc))
    return _summary(data)


def _in_locale(locale, fn, *args):
    # Queue workers outlive the request, so messages they write keep the requester's language.
    with use_locale(locale):
        return fn(*args)


def _queue_done(future, folder, data):
    # Cancellation or a broken executor can finish a future before _generate
    # gets a chance to publish a terminal snapshot.
    if future.cancelled():
        _interrupt(folder, data, tr("生成队列任务已取消"))
    elif error := future.exception():
        _interrupt(folder, data, tr("生成队列异常，{reason}", reason=error))


def _independent(specs):
    """The components that are drawn and built on their own, not copied from another one."""
    return [s for s in specs if "mirror_of" not in s and "instance_of" not in s]


def _check_kinds(specs, before):
    """Every independent component costs a picture and a build. A set that has too many already can still be revised, not grow."""
    count, most = len(_independent(specs)), const("model3d.part_kinds")
    if count > max(most, len(_independent(before))):
        raise Problem(422, tr("要单独画图的组件有 {count} 种，最多 {most} 种。请把相邻的固定部分并进同一个组件并写进它的 details，相同或对称的件用 instance_of、mirror_of。上限由用户在「设置 → 运行限制」里改",
                              count=count, most=most))


def _plan(parent, specs, inventory, reason):
    """Keep the declared scope independent of the current generation queue."""
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise Problem(422, tr("replan_reason 请简要说明重新划分组件的原图依据"))
    if inventory is not None and (
        not isinstance(inventory, dict) or not inventory
        or any(not isinstance(k, str) or not _ID.fullmatch(k)
               or not isinstance(note, str) or not note.strip()
               for k, note in inventory.items())
    ):
        raise Problem(422, tr("inventory 应为组件 id 到原图观察记录的映射，至少一件"))
    current = {s["id"]: s for s in specs}
    prior = parent or {}
    original = prior.get("planRequirements", {s["id"]: s for s in prior.get("specs", [])})
    old_inventory = prior.get("inventory", {key: row.get("label") or key for key, row in original.items()})
    scope = dict(old_inventory)
    if reason:
        if inventory is not None:
            scope = {}
        else:
            for key in original.keys() - current.keys():
                scope.pop(key, None)
    scope.update(inventory or {})
    constraints = {} if reason else deepcopy(original)
    changes = []
    for key, spec in current.items():
        scope.setdefault(key, spec.get("label") or key)
        baseline = constraints.setdefault(key, {})
        if "mirror_of" in spec or "instance_of" in spec:
            alias_field = "mirror_of" if "mirror_of" in spec else "instance_of"
            if baseline.get("details") or baseline.get(alias_field, spec[alias_field]) != spec[alias_field]:
                changes.append({"id": key, "field": alias_field})
            else:
                baseline[alias_field] = spec[alias_field]
            continue
        baseline.pop("mirror_of", None)
        baseline.pop("instance_of", None)
        details = baseline.setdefault("details", [])
        missing = [v for v in details if v not in spec["details"]]
        if missing:
            changes.append({"id": key, "field": "details", "missing": missing})
        else:
            baseline["details"] = list(spec["details"])
        counts = baseline.setdefault("radial_counts", {})
        new_counts = spec.get("radial_counts", {})
        if any(new_counts.get(k) != v for k, v in counts.items()):
            changes.append({"id": key, "field": "radial_counts", "expected": counts})
        else:
            baseline["radial_counts"] = dict(new_counts)
    if len({k.casefold() for k in scope}) != len(scope):
        raise Problem(422, tr("请核对原图清单，组件 id 忽略大小写后须唯一"))
    history = list(prior.get("replans", []))
    if reason:
        history.append({"parentId": prior.get("id"), "reason": reason.strip(),
                        "removed": sorted(old_inventory.keys() - scope.keys())})
    return {"inventory": scope, "planRequirements": constraints, "replans": history,
                "missingComponents": sorted(scope.keys() - current.keys()), "planChanges": changes}


def component_views(
    store,
    *,
    job_id=None,
    ref_image_path=None,
    ref_4view_path=None,
    components=None,
    target_length=None,
    remove=None,
    inventory=None,
    replan_reason=None,
):
    """Inspect, draft or revise one reference set. Revisions leave the parent intact."""
    parent = None
    keep = {}
    if job_id is not None:
        parent = load_set(store, job_id)
        if components is None and not remove and inventory is None and replan_reason is None:
            if any(
                v is not None for v in (ref_image_path, ref_4view_path, target_length)
            ):
                raise Problem(422, tr("查询参考集只需 job_id"))
            return _summary(parent)
        if parent["stage"] == "generating" or ref_4view_path or ref_image_path:
            raise Problem(422, tr("修订需等待上一轮结束，且不能替换整机输入"))
        if parent.get("workflow") != WORKFLOW:
            raise Problem(409, tr("历史组件集仅供查阅。请用完整原图重新生成每件四视图"))
        kind = parent["inputKind"]
        source = _source_path(_folder(store, job_id))
        if file_digest(source) != parent["sourceSha256"]:
            raise Problem(409, tr("整机图已被修改，请创建新参考集"))
        if target_length is not None and target_length != parent["targetLength"]:
            raise Problem(422, tr("修订不能改变装配尺寸"))
        target_length = parent["targetLength"]
    else:
        if (ref_image_path is None) == (ref_4view_path is None):
            raise Problem(
                422, tr("请提供 ref_image_path 单张概念图或 ref_4view_path 整机四视图")
            )
        source = local_file(ref_image_path or ref_4view_path, image=True)
        kind = "sheet" if ref_4view_path is not None else "concept"
    if target_length is None:
        raise Problem(422, tr("必须提供 target_length（0.001 到 10000 米）"))
    if type(target_length) not in (int, float) or not 0.001 <= target_length <= 10000:
        raise Problem(422, tr("target_length 需要 0.001 到 10000 米"))
    if components is None:
        components = []
    if not isinstance(components, list):
        raise Problem(422, tr("components 需要组件列表"))
    if remove is None:
        remove = []
    if not isinstance(remove, list) or not all(isinstance(k, str) for k in remove):
        raise Problem(422, tr("remove 需要组件 id 列表"))
    previous = {s["id"]: s for s in parent["specs"]} if parent else {}
    for saved in previous.values():
        saved.pop("correction", None)
        saved.pop("redraw_views", None)
        saved.pop("redraw_boxes", None)
    if len(set(remove)) != len(remove) or set(remove) - previous.keys():
        raise Problem(422, tr("remove 包含未知组件"))
    for key in remove:
        previous.pop(key)
    keep = (
        {p["id"]: p for p in parent["components"] if p["id"] in previous}
        if parent
        else {}
    )
    rejected_sheets = {
        k: [v] if isinstance(v, str) else list(v)
        for k, v in (parent or {}).get("rejectedSheets", {}).items()
    }
    changes = set()
    for spec in components:
        _check_spec(spec)
        key = spec["id"]
        if key in changes or key in remove:
            raise Problem(422, tr("重复组件 {key}", key=key))
        changes.add(key)
        change = dict(spec)
        old = previous.get(key, {})
        old_is_alias = "mirror_of" in old or "instance_of" in old
        chg_is_alias = "mirror_of" in change or "instance_of" in change
        keep_is_alias = key in keep and ("mirrorOf" in keep[key] or "instanceOf" in keep[key])
        if "correction" in change and (key not in keep or keep_is_alias):
            raise Problem(
                422, tr("correction 必须用于本机已生成的独立组件，镜像件请修改源件")
            )
        if "review" in change:
            if key not in keep or keep_is_alias:
                raise Problem(422, tr("请在生成独立组件后核对四视图。镜像件只需核对源件"))
            submitted = verify_review(keep[key], change.pop("review"))
            if keep[key].get("review", {}).get("accept") is False and submitted.get(
                "accept", True
            ):
                raise Problem(422, tr("{key} 已退回，请先重新生成再复核", key=key))
            keep[key]["review"] = submitted
            if submitted.get("accept") is False:
                history = rejected_sheets.setdefault(key, [])
                digest = keep[key]["sheetSha256"]
                if digest not in history:
                    history.append(digest)
        redraw = bool(set(change) & GENERATION_FIELDS)
        if "landmarks" in change and old_is_alias and not redraw:
            raise Problem(422, tr("镜像实例共用源件的细节检查，请只修订源件"))
        # Agents often resubmit the entire inventory when revising one part.
        # Reuse only a healthy, verified independent sheet with identical inputs.
        if (
            redraw and key in keep and not old_is_alias
            and keep[key].get("review", {}).get("accept", True)
            and not keep[key]["check"].get("requiresRegeneration")
            and all(change[k] == old.get(k) for k in GENERATION_FIELDS & change.keys())
            and ("size_y_up" not in change or change["size_y_up"] == old.get("size_y_up"))
        ):
            redraw = False
        if chg_is_alias or (redraw and old_is_alias):
            old = {
                k: v
                for k, v in old.items()
                if k in ("label", "center_y_up", "size_y_up", "pivot_y_up", "rotation_y_deg", "method")
            }
        previous[key] = {**old, **change}
        if redraw or chg_is_alias:
            if "correction" not in change:
                keep.pop(key, None)
        elif key in keep:
            row = keep[key]
            row.update(
                label=previous[key].get("label") or key,
                method=previous[key].get("method", "auto"),
            )
            row["warnings"] = [w for w in row["warnings"] if "center_y_up" not in w]
    if len({k.casefold() for k in previous}) != len(previous):
        raise Problem(422, tr("组件 id 忽略大小写后也必须唯一"))
    specs = sorted(previous.values(), key=lambda x: ("mirror_of" in x or "instance_of" in x))
    for spec in specs:
        alias_target = spec.get("mirror_of") or spec.get("instance_of")
        if not alias_target and (
            not spec.get("description", "").strip() or not spec.get("details")
        ):
            raise Problem(
                422,
                tr("{id} 需要 description 和 details，描述组件和必须保留的结构细节", id=spec["id"]),
            )
        if alias_target and (
            alias_target not in previous
            or "mirror_of" in previous[alias_target]
            or "instance_of" in previous[alias_target]
        ):
            raise Problem(422, tr("镜像必须关联一个独立组件"))
    _check_kinds(specs, parent["specs"] if parent else [])
    plan = _plan(parent, specs, inventory, replan_reason)
    plan["generationUsage"] = _inherited_usage(store, parent)
    plan["usageVersion"] = 1
    independent = _independent(specs)
    deferred = [s["id"] for s in independent if s["id"] not in keep and s["id"] not in changes]
    redraw = [
        s for s in independent
        if s["id"] not in deferred and ("correction" in s or s["id"] not in keep)
    ]
    plan["generationPlan"] = {
        "independentSheets": len(independent),
        "mirrorInstances": len(specs) - len(independent),
        "reusedSheets": len(independent) - len(redraw) - len(deferred),
        "regenerate": [s["id"] for s in redraw],
        "minimumModelCalls": len(redraw) + sum(
            1 for s in redraw if s.get("isolate_first") and "correction" not in s
        ),
    }
    errors = []
    if deferred:
        plan["generationPlan"]["deferred"] = deferred
        prior_errors = {e["id"]: e for e in parent["errors"]}
        for key in deferred:
            errors.append(prior_errors.get(key, {"id": key, "message": tr("上轮未完成，请指定该组件重新生成")}))
    ident = "cs_" + uuid4().hex[:20]
    folder = _folder(store, ident)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=store.stage) as tmp:
        staging = Path(tmp) / "set"
        staging.mkdir()
        with Image.open(source) as im:
            im.convert("RGBA").save(_source_path(staging))
        views = _load_source(_source_path(staging), kind)
        frame = _frame(views, target_length)
        sources = {}
        for key, (rgb, mask) in views.items():
            name = f"input_{key}.png"
            Image.fromarray(rgb).save(staging / name)
            sources[key] = {
                "path": str(folder / name),
                "size": [int(mask.shape[1]), int(mask.shape[0])],
            }
        backend = resolve_image_backend(store)
        data = {
            **plan,
            "id": ident,
            "workflow": WORKFLOW,
            "imageModel": backend["model"] if backend else None,
            "imageProvider": backend["source"] if backend else None,
            "rejectedSheets": rejected_sheets,
            "pendingReview": [],
            "parentId": job_id,
            "inputKind": kind,
            "sourcePath": str(_source_path(folder)),
            "sourceSha256": file_digest(_source_path(staging)),
            "sourceViews": sources,
            "stage": "generating" if specs else "planning",
            "targetLength": target_length,
            "imageRedrawAvailable": backend is not None,
            "components": [],
            "errors": errors,
            "specs": specs,
            "count": len(specs),
            "manifestPath": str(folder / "manifest.json"),
        }
        if specs:
            data["ownerPid"] = os.getpid()
        if frame:
            data["sizeYUp"] = [frame.W, frame.H, frame.L]
            data["topFlip"] = [frame.flip_l, frame.flip_w]
        _save(staging, data)
        _publish_path(staging, folder)
    if not specs:
        return _summary(data)
    needs_server_redraw = [s for s in redraw if "sheet_path" not in s]
    if needs_server_redraw:
        if not data["imageRedrawAvailable"]:
            # Fail fast with a per-component diagnostic while keeping valid
            # items in a mixed revision immediately available for inspection.
            return _generate(folder, data, views, keep, store=store)
        snapshot = deepcopy(_summary(data))
        try:
            from . import projects
            locale = current_locale()
            ctx = projects.copy_project_context(store)
            future = _QUEUE.submit(ctx.run, _in_locale, locale, _generate, folder, data, views, keep, store)
        except RuntimeError as exc:
            _interrupt(folder, data, tr("生成任务未能加入队列，{reason}", reason=exc))
            return _summary(data)
        future.add_done_callback(lambda done: _in_locale(locale, _queue_done, done, folder, data))
        return snapshot
    return _generate(folder, data, views, keep, store=store)
