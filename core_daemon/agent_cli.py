"""The old names of what starts an agent program. The code is in `ai/`; what is left here goes with its last caller."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from .ai import Outside, agent, answer
from .ai.agent import reset_session, session_folders
from .ai.commands import UNTRUSTED_CONTENT_NOTICE
from .ai.programs import (
    active_cli_label, is_local_mcp_reachable, list_cli_capabilities, resolve_cli, save_cli_settings, website_cli,
)
from .ai.work import here
from .i18n import tr
from .store import Problem, Store


def invoke_json(
    prompt_text: str,
    *,
    store: Store | None = None,
    model: str | None = None,
    study_png: bytes | None = None,
    cli: str | None = None,
    output_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`answer.ask` for a question to the agent program whose caller checks the answer. `model` is meant for Antigravity."""
    ctx = here(store)
    try:
        name, _ = resolve_cli(store, cli or ctx.program)
    except Problem as exc:
        raise Problem(503, str(exc), code=exc.code) from exc  # the program is missing, not something in the request
    asked = answer.Program(ctx, {"study.png": study_png} if study_png is not None else {}, program=name,
                           models={"antigravity": model} if model else None)
    try:
        return answer.settle(ctx, asked, prompt_text, dict, output_schema)[0]
    finally:
        asked.close()


def run_mcp_turn(
    store: Store,
    instruction: str,
    *,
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
                           session=session_id if work_dir_override is None else None, turn=turn_id)
    return {"cli": done.by.id, "label": done.by.label, "toolLogs": done.tools, "media": done.media,
            "reply": done.text or tr("已通过 {label} 执行完毕，请在工作区查看效果。", label=done.by.label)}
