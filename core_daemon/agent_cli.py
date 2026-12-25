"""The old names of what starts an agent program. The code is in `ai/`; what is left here goes with its last caller."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from . import agent_files, projects
from .ai import Outside, agent, answer
from .ai.agent import reset_session, session_folders
from .ai.commands import UNTRUSTED_CONTENT_NOTICE
from .ai.events import extract_output_text
from .ai.programs import (
    active_cli_label, codex_model, get_cli_settings, is_local_mcp_reachable, list_cli_capabilities, named_in_run, require_cli_allowed,
    resolve_cli, save_cli_settings, turn_timeout, website_cli,
)
from .ai.work import here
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
    """`answer.ask` for a question to the agent program whose caller checks the answer: outside a run `timeout` covers the answers that
    are sent back too. `model` is meant for Antigravity."""
    ctx = here(store)
    try:
        name, _ = resolve_cli(store, cli or ctx.program)
    except Problem as exc:
        raise Problem(503, str(exc), code=exc.code) from exc  # the program is missing, not something in the request
    asked = answer.Program(ctx, {"study.png": study_png} if study_png is not None else {}, timeout, program=name,
                           models={"antigravity": model} if model else None)
    try:
        return answer.settle(ctx, asked, prompt_text, dict, output_schema)[0]
    finally:
        asked.close()


def run_mcp_turn(
    store: Store,
    instruction: str,
    *,
    timeout: float = 180.0,
    cli: str | None = None,
    scope: str = "all",
    session_id: str | None = None,
    work_dir_override: Path | None = None,
    turn_id: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    native_skills: bool = True,
) -> dict[str, Any]:
    """`agent.run_agent` for work that has no `ctx` yet."""
    ctx = Outside(store, say=on_event, program=cli, **({"stopped": cancel_event.is_set} if cancel_event else {}))
    done = agent.run_agent(ctx, instruction, scope=scope, native_skills=native_skills, folder=work_dir_override,
                           session=session_id if work_dir_override is None else None, turn=turn_id, minutes=timeout / 60)
    return {"cli": done.by.id, "label": done.by.label, "toolLogs": done.tools[:20], "media": done.media,
            "reply": done.text or tr("已通过 {label} 执行完毕，请在工作区查看效果。", label=done.by.label)}


# ---------------------------------------------------------------------------
# Unified scoped workshop Agent runner (motion, vfx, scene)
# ---------------------------------------------------------------------------

CHECKED_AFTERWARDS = ("AssetStudio checks the result by itself when you are done and hands back what it finds. Do not audit it, export "
                      "it for a test or ask for a review unless the request says so.")

_WORKSHOP_SCOPE_INSTRUCTIONS: dict[str, str] = {
    "motion": (
        "You are working in AssetStudio's motion workshop with the MCP tools motion, character_assembly, assets, studio_media and studio_info.\n"
        "- Work on `assetId` when the request is about the current motion. A motion about something else is a new one: leave asset_id out, or it becomes a version of the current motion.\n"
        "- Put motions on the character `targetModelId` when it is given and the request asks for one."
    ),
    "vfx": (
        "You are working in AssetStudio's effects workshop with the MCP tools vfx, assets, studio_media and studio_info.\n"
        "- A new effect: vfx(action='plan', prompt=...), then vfx(action='add_to_scene', target='vfx', params={'spec': spec}) with the returned spec. Textures it lists under texturesToDraw are drawn first with generate_texture and entered in graph.textures by their textureId.\n"
        "- A change to `itemId`: pass its current graph and revision to plan as params.graph and params.revision, then the graph of the returned spec to vfx(action='update_item', target='vfx', item_id=..., params={'patch': {'vfx': graph}}). Locked layers stay as they are.\n"
        "- References the user attached go into params.pictures of plan with shows='reference': a picture as image_path, a video as video_path, which the server splits into its telling moments."
    ),
    "scene": (
        "You are working in AssetStudio's scene director with the MCP tools scene, vfx, assets, studio_media and studio_info.\n"
        "- Work in the scene that is open. Change only what the request is about; the other actors, effects, sounds and shots stay as they are."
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
    guidance: str = "",
    corrections: str = "",
    is_retry: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """The body of a workshop's agent step: one CLI session with that workshop's tools and the skills of the step
    (`guidance`). What it made or changed is recorded by the tools themselves (`turn_work`)."""
    lines = [_WORKSHOP_SCOPE_INSTRUCTIONS[scope], CHECKED_AFTERWARDS, *projects.agent_lines(store), guidance]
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
    elif any(context.get(k) for k in ("assetId", "itemId")):
        lines.append("- Intent rule: auto-detect create vs modify from the user's request — create a NEW standalone item if the user describes a new/different subject; modify the active item only when the user asks to tweak/fix/refine it.")
    lines.append(f"- User request: {prompt or 'Inspect and process the attached file(s) using this workshop.'}")
    lines.append("Execute directly via MCP tools and reply concisely in the user's language with the outcome and any new/updated ID.")
    return run_mcp_turn(
        store, "\n".join(lines), timeout=turn_timeout(store), cli=cli, scope=scope, work_dir_override=work_dir,
        turn_id=turn_id, cancel_event=cancel_event, native_skills=False, on_event=on_event,
    )
