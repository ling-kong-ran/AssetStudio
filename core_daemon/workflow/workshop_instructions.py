"""What the agent of a workshop step (workshop_steps.py) is told: the tools it has, the skills of the step, what is open or picked, and
the request."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Mapping

from .. import agent_files, projects, triangle_budget
from ..i18n import tr
from ..store import Problem

CHECKED_AFTERWARDS = ("AssetStudio checks the result by itself when you are done and hands back what it finds. Do not audit it, export "
                      "it for a test or ask for a review unless the request says so.")

TOOLS = {
    "motion": (
        "You are working in AssetStudio's motion workshop with the MCP tools motion, character_assembly, assets, studio_media and studio_info.\n"
        "- With `assetId` the request is about that motion: what you make is a version of it. Without it you make a new one.\n"
        "- `joints` are the bones and `span` the seconds the user picked in it: nothing else in the motion may change.\n"
        "- Put motions on the character `targetModelId` when it is given and the request asks for one."
    ),
    "vfx": (
        "You are working in AssetStudio's effects workshop with the MCP tools vfx, model_3d, assets, studio_media and studio_info.\n"
        "- model_3d(action='blender_build', params={'script': ...}) makes a mesh for shape.asset. vfx(action='blender_texture') bakes a picture or flipbook with Blender. Texture actions use brightness times alpha as a mask or, with params.rgba=true, keep colour with alpha coverage.\n"
        "- A new effect: vfx(action='plan', prompt=...), then vfx(action='add_to_scene', target='vfx', params={'spec': spec}) with the returned spec. Textures it lists under texturesToDraw are drawn first with generate_texture and entered in graph.textures by their textureId.\n"
        "- A change to `itemId`: pass its current graph and revision to plan as params.graph and params.revision, then the graph of the returned spec to vfx(action='update_item', target='vfx', item_id=..., params={'patch': {'vfx': graph}}). Locked layers stay as they are; with `layerId` only that layer may change.\n"
        "- References the user attached go into params.pictures of plan with shows='reference': a picture as image_path, a video as video_path, which the server splits into its telling moments. "
        "The same ones go into params.pictures of generate_texture, and there with shows='current' the picture of a texture that is drawn anew."
    ),
    "scene": (
        "You are working in AssetStudio's scene director with the MCP tools scene, vfx, assets, studio_media and studio_info.\n"
        "- Work in the scene that is open. Change only what the request is about; the other actors, effects, sounds and shots stay as they are."
    ),
    "model_3d": "You are working in AssetStudio's 3D workshop with the MCP tools model_3d, assets, studio_media and studio_info.",
}


def text(ctx: Any, state: Mapping[str, Any], context: Mapping[str, Any], folder: Path, *, again: bool, so_far: list[str]) -> str:
    """`context`: what is open in the workshop, and `createNew` for a request about nothing that is there. `folder`: where the session
    works; the pictures of the request are put there, because its program may read nothing else. `again`: an earlier session of this step
    was interrupted. `so_far`: what it had made or changed by then, as "kind: id"."""
    store = ctx.store
    guidance = ctx.guidance()
    if so_far:
        guidance += "\n- This session already made or changed the following (kind: id). Go on from there, do not make it again: " + ", ".join(so_far)
    lines = [TOOLS[ctx.domain], CHECKED_AFTERWARDS, *projects.agent_lines(store), guidance]
    attached = [*agent_files.attachment_lines(store, state.get("attachments") or [], folder), *_judged(state, folder)]
    of_domain = _on_a_model if ctx.domain == "model_3d" else _on_an_item
    lines += of_domain(store, state, context, folder, attached, again)
    return "\n".join(lines)


def _judged(state: Mapping[str, Any], folder: Path) -> list[str]:
    """The pictures in which the faults to correct were found, by the names that the notes on them use."""
    if not state.get("corrections"):
        return []
    lines = []
    for number, item in enumerate((state.get("report") or {}).get("items") or (), 1):
        if source := item.get("imagePath"):
            shutil.copyfile(source, there := folder / f"judged_{number}.png")
            lines.append(f"  - {item['label']}: {there}")
    return ["- Pictures of your previous result, which the corrections are about. Look at them first:\n" + "\n".join(lines)] if lines else []


def _on_an_item(_store: Any, state: Mapping[str, Any], context: Mapping[str, Any], _folder: Path, attached: list[str], again: bool) -> list[str]:
    lines = []
    if again:
        lines.append("- Retry notice: previous run was interrupted; resume remaining work without repeating finished steps.")
    if open_now := [f"{k}={v}" for k, v in context.items() if v is not None and str(v).strip() != ""]:
        lines.append("- Active workspace context: " + ", ".join(open_now))
    lines += attached
    if corrections := state.get("corrections"):
        lines.append("- Intent rule: the item named in the context is your previous result for this request. Correct it, do not start over:\n" + corrections)
    elif context.get("createNew"):
        lines.append("- Explicit intent: CREATE A BRAND-NEW standalone item from scratch (do NOT modify or link to any existing active item).")
    elif any(context.get(k) for k in ("assetId", "itemId")):
        lines.append("- Intent rule: the user marked the item named in the context. The request changes that item; do not make another one.")
    lines.append(f"- User request: {state.get('prompt') or 'Inspect and process the attached file(s) using this workshop.'}")
    lines.append("Execute directly via MCP tools and reply concisely in the user's language with the outcome and any new/updated ID.")
    return lines


def _on_a_model(store: Any, state: Mapping[str, Any], context: Mapping[str, Any], folder: Path, attached: list[str], again: bool) -> list[str]:
    lines = []
    if again:
        lines.append("- Retry notice: previous run was interrupted; cwd retains earlier snips, reference images, and scripts. Resume remaining work without redoing finished steps.")
    if ident := context.get("assetId"):
        record, path = store.asset(ident), store.asset_path(ident)
        if record is None or path is None or not path.is_file():
            raise Problem(404, tr("当前 3D 模型文件不存在"))
        lines += [f"- Active viewport asset ID: {ident}", f"- Active model name: {record.get('name') or ident}", f"- Active GLB path: {path}"]
    else:
        lines.append("- Active viewport: empty (no model loaded).")
    if job := state.get("jobId"):
        lines.append(f"- Related job ID: {job}")
    if parts := state.get("parts"):
        lines.append(f"- Parts the user marked: {', '.join(parts)}. Only these may change.")
    if state.get("editPlan"):
        from .model3d import edit_views

        lines.extend(edit_views.for_worker(store, state, folder))
    snips = []
    for number, snip in enumerate(state.get("snips") or (), start=1):
        shutil.copyfile(snip["image"], there := folder / f"snip_{number}.png")
        snips.append(f"- {snip['label']}: {there}")
    if snips:
        lines.append("- Viewport red-circled snips (inspect first):\n" + "\n".join(snips))
    if reference := state.get("referencePath"):
        shutil.copyfile(reference, there := folder / "reference.png")
        lines.append(f"- Attached reference image: {there}")
    lines += attached
    if budget := triangle_budget.budget_text(state.get("budget")):
        lines.append(budget)
    if corrections := state.get("corrections"):
        lines.append("- The active model is your previous result for this request. Correct it, do not start over:\n" + corrections)
    request = state.get("prompt") or ("Inspect and process the attached local file(s) in the 3D workshop." if attached else
                                      "Fix clipping, floating parts, or alignment shown in the circled snips.")
    lines.append(f"- User request: {request}")
    lines.append("Change the model as the request says and keep the parts it does not name. A question is answered without changing "
                 "anything. Reply concisely in the user's language with the outcome and the new asset ID (if any).")
    return lines
