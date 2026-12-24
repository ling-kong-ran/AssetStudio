"""The old names of what starts an agent program. The code is in `ai/`; what is left here goes with its last caller."""
from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any, Callable

from . import agent_files, planner, projects
from .ai import agent
from .ai.agent import reset_session, session_folders
from .ai.commands import CODEX_DISABLED_FEATURES, UNTRUSTED_CONTENT_NOTICE
from .ai.events import extract_output_text
from .ai.programs import (
    active_cli_label, build_isolated_env, codex_command, get_cli_settings, is_local_mcp_reachable, list_cli_capabilities,
    require_cli_allowed, resolve_cli, save_cli_settings, turn_timeout, website_cli,
)
from .ai.work import Outside
from .i18n import tr
from .store import Problem, Store


def invoke_json(
    prompt_text: str,
    *,
    store: Store | None = None,
    timeout: float = 60.0,
    model: str | None = None,
    study_png: bytes | None = None,
    cli: str | None = None,
    output_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One question to the agent program, without tools. `model` is meant for Antigravity."""
    try:
        name, _ = resolve_cli(store, cli)
    except Problem as exc:
        raise Problem(503, str(exc), code=exc.code) from exc  # the program is missing, not something in the request
    if name == "claude":
        prompt_text = prompt_text.replace("Use view_file to inspect", "Use the Read tool to inspect")
    folder = agent_files.make_scratch_dir(store, "assetstudio_cli_plan_")
    try:
        if study_png is not None:
            (folder / "study.png").write_bytes(study_png)
        said = agent.run_session(Outside(store), prompt_text, folder, scope=None, seconds=timeout, program=name,
                                 models={"antigravity": model} if model else None, schema=output_schema)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if not said.text:
        raise Problem(502, tr("规划服务未返回有效结果"), code="AGENT_SILENT")
    return planner._strip_fences_and_parse_json(said.text)


def run_mcp_turn(
    store: Store,
    instruction: str,
    *,
    timeout: float = 180.0,
    mcp_port: int | None = None,
    cli: str | None = None,
    scope: str = "all",
    session_id: str | None = None,
    work_dir_override: Path | None = None,
    turn_id: str | None = None,
    resume_id_override: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    skills: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """`agent.run_agent` for work that has no `ctx` yet. Without `skills` it gets all of them. The assistant still passes `mcp_port`,
    which is the port this process listens on anyway, and `resume_id_override`, which only a retry has and a retry starts anew."""
    ctx = Outside(store, say=on_event, program=cli, **({"stopped": cancel_event.is_set} if cancel_event else {}))
    done = agent.run_agent(ctx, instruction, scope=scope, skills="all" if skills is None else skills, folder=work_dir_override,
                           session=session_id if work_dir_override is None else None, turn=turn_id, minutes=timeout / 60)
    return {"cli": done.by.id, "label": done.by.label, "toolLogs": done.tools[:20], "media": done.media,
            "reply": done.text or tr("已通过 {label} 执行完毕，请在工作区查看效果。", label=done.by.label)}


# ---------------------------------------------------------------------------
# Unified scoped workshop Agent runner (shared across motion / vfx / sfx / ui / scene)
# ---------------------------------------------------------------------------

_WORKSHOP_SCOPE_INSTRUCTIONS: dict[str, str] = {
    "motion": (
        "You are operating in AssetStudio Motion Workshop (MCP scope=motion: motion, character_assembly, assets, studio_media, studio_info).\n"
        "Use MCP `motion` tools directly with high-craft game animation standards:\n"
        "1. Create vs Modify: ONLY modify `assetId` when the user asks to tweak/fix/refine the current motion (inspect via `motion(get_doc)` / `motion(analyze)`; if `sourcePlan` exists, edit its keyframes and call `keyframe_build` WITH `asset_id=<assetId>` to create a child revision; for mocap clips use `commit_doc`/`edit_joint`/`stylize`/`trim_loop`/`blend_layers`/`mirror`). "
        "If the user describes a DIFFERENT/NEW motion (or `createNew=True`), create a brand-new standalone motion (OMIT `asset_id` so it does NOT attach as a child revision of the previous motion!).\n"
        "2. Built-in mocap first when matching: check `motion(list_presets)` — if CC0 mocap presets fit (alone or via `sequence` / `blend_layers`), prefer them for organic locomotion quality.\n"
        "3. Custom motions — ALWAYS prefer Analytical 2-Bone IK mode (`motion(action='keyframe_build', params={name, fps:30, duration, keyframes:[{time, ease:'smooth'|'snap_in'|'snap_out'|'linear', pose:{crouch, jump, hip_shift:[x,z], hips_rot, spine_rot, chest_rot, neck_rot, head_rot, left_foot_pos:[x,y,z], right_foot_pos:[x,y,z], left_hand:{pos:[x,y,z], pole:[x,y,z], grip_axis:[x,y,z]}, right_hand:{pos:[x,y,z], pole:[x,y,z], grip_axis:[x,y,z]}}}]})`) over raw FK Euler guesswork. "
        "Coordinate frame: Y-up, +Z forward, +X character-left, feet on y=0.05, hips rest y=0.94, shoulder y~1.43. "
        "Apply real animation principles: anticipation windup, hip/chest counter-rotation, weight shift (`hip_shift` + `crouch`), explosive `snap_in` strikes, 4-6 frame impact hold + `snap_out` recoil, tight 0.18-0.24m two-handed grip spacing, and grounded stance feet.\n"
        "4. Self-audit before finishing: after creating or revising a custom motion, run `motion(action='audit_quality', asset_id=<new_id>, params={'numFrames':12, 'makeMp4':false, 'runLinter':true})`, inspect the rendered `frontSheetPath` and `sideSheetPath` contact sheets if readable, and run at least one refinement pass if feet float/sink, limbs clip, or poses look stiff.\n"
        "5. Retarget onto `targetModelId` when requested."
    ),
    "vfx": (
        "You are operating in AssetStudio VFX Workshop (MCP scope=vfx: vfx, assets, studio_media, studio_info).\n"
        "Use MCP `vfx` tools directly:\n"
        "1. Create new VFX (when user describes a new/different effect or `createNew=True`): call `vfx(action='plan', prompt=...)` and then ALWAYS call `vfx(action='add_to_scene', target='vfx', params={'spec': spec})` with the returned spec; textures it lists under texturesToDraw are drawn first with generate_texture and entered in graph.textures by their textureId. Only load a preset by its actual ID when the user explicitly selected it.\n"
        "2. Modify active VFX (ONLY when user refers to or tweaks the current `itemId` and `createNew` is not set): call `vfx(action='update_item', target='vfx', item_id=..., params={'patch': {...}})` for explicit field changes. For design edits read the current graph from the workspace and pass it as params.graph with params.revision to plan. Preserve locked layers and use the graph of the returned spec as patch.vfx. Send texture changes through generate_texture or set_texture.\n"
        "3. References the user attached go into params.pictures of plan with shows='reference': a picture as image_path, a video as video_path, which the server splits into its telling moments. Do not split videos yourself."
    ),
    "sfx": (
        "You are operating in AssetStudio SFX Workshop (MCP scope=sfx: sfx, assets, studio_info).\n"
        "Use MCP `sfx` tools directly: `sfx(list_classes)`, `sfx(list_library)`, `sfx(synthesize)` (for any new sound or variations, with prompt, sound_class, params={material, weight, variations, ...}), `sfx(master_audio)` (when mastering/refining an existing `assetId`), and `sfx(auto_foley)` for cue plans. When the user describes a new/different sound or `createNew=True`, synthesize a fresh clip instead of mastering the previous one."
    ),
    "ui": (
        "You are operating in AssetStudio UI Vector Workshop (MCP scope=ui: ui, assets, studio_media, studio_info).\n"
        "Use MCP `ui` tools directly: inspect with `ui(state)` / `ui(get_tree)` / `ui(list_themes)` / `ui(list_templates)` / `ui(list_icons)`. "
        "When the user describes a new screen/HUD/modal (or `createNew=True`), create a NEW artboard (or `create_project` if asking for a whole new UI kit) instead of overwriting the active artboard; when the user asks to tweak the current artboard/node/theme, edit `artboardId`/`nodeId` via `ui(batch_design)`, `ui(set_tokens)`, or `ui(apply_theme)`."
    ),
    "scene": (
        "You are operating in AssetStudio Scene Director (MCP scope=scene: scene, vfx, assets, studio_media, studio_info).\n"
        "Use MCP `scene` and `vfx` tools directly to stage actors, cameras, VFX, audio, and export bundles."
    ),
}


def workshop_turn(
    store: Store,
    *,
    scope: str,
    prompt: str,
    turn_id: str,
    context: dict[str, Any],
    attachments: list[dict[str, Any]],
    cancel_event: threading.Event,
    work_dir: Path,
    cli: str | None = None,
    skills: tuple[str, ...] | None = None,
    corrections: str = "",
    is_retry: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """The body of a workshop's agent step: one CLI session with that workshop's tools. What it made or changed is
    recorded by the tools themselves (`turn_work`)."""
    lines = [_WORKSHOP_SCOPE_INSTRUCTIONS[scope], *projects.agent_lines(store)]
    if is_retry:
        lines.append("- Retry notice: previous run was interrupted; resume remaining work without repeating finished steps.")
    ctx_bits = [f"{k}={v}" for k, v in context.items() if v is not None and str(v).strip() != ""]
    if ctx_bits:
        lines.append("- Active workspace context: " + ", ".join(ctx_bits))
    lines.extend(agent_files.attachment_lines(store, attachments))
    if corrections:
        lines.append("- Intent rule: the item named in the context is your previous result for this request. Correct it, do not start over:\n" + corrections)
    elif context.get("createNew"):
        lines.append("- Explicit intent: CREATE A BRAND-NEW standalone item from scratch (do NOT modify or link to any existing active item).")
    elif any(context.get(k) for k in ("assetId", "itemId", "artboardId")):
        lines.append("- Intent rule: auto-detect create vs modify from the user's request — create a NEW standalone item if the user describes a new/different subject; modify the active item only when the user asks to tweak/fix/refine it.")
    lines.append(f"- User request: {prompt or 'Inspect and process the attached file(s) using this workshop.'}")
    lines.append("Execute directly via MCP tools and reply concisely in the user's language with the outcome and any new/updated ID.")
    return run_mcp_turn(
        store, "\n".join(lines), timeout=turn_timeout(store), cli=cli, scope=scope, work_dir_override=work_dir,
        turn_id=turn_id, cancel_event=cancel_event, skills=skills, on_event=on_event,
    )
