"""Single-turn creative and visual calls, using the selected dialogue model without agent tools."""

import os

from . import planner
from .ai import answer, channels
from .ai.work import here
from .i18n import tr
from .store import Problem


def require_model(mode="auto"):
    if mode == "local" or not planner._should_use_agy():
        raise Problem(503, tr("文字设计需要已连接的模型，请检查 Agent 设置"), code="AI_OFFLINE")


def plan_model():
    return (
        os.getenv("ASSET_STUDIO_VFX_MODEL") or os.getenv("ASSET_STUDIO_AGY_MODEL") or ""
    ).strip() or "gemini-4-neon-low"


def design_model():
    """For the one call that decides how an effect looks: the strong model, unless the user chose one."""
    return (
        os.getenv("ASSET_STUDIO_VFX_MODEL") or os.getenv("ASSET_STUDIO_AGY_MODEL") or ""
    ).strip() or "gemini-4-neon-high"


def active(store):
    if store is None or not planner._should_use_agy():
        return None
    return channels.get_active_llm_config(store)


def request(config, instruction, *, timeout, study_png=None, store=None, max_tokens=16000, model=None):
    """The old name of `ai.ask` for a question whose caller checks the answer: `config` is the channel, None for the agent program,
    and `model` the one Antigravity takes."""
    ctx = here(store)
    if config:
        if study_png:  # part of the request here, it lies in no folder
            instruction = instruction.replace("Use view_file to inspect the supplied ./study.png in the current directory.", "Inspect the attached image.")
        asked = answer.Channel(ctx, config, [("", study_png)] if study_png else [], timeout, room=max_tokens)
    else:
        model = model or (plan_model() if study_png is None else None)
        asked = answer.Program(ctx, {"study.png": study_png} if study_png else {}, timeout, models={"antigravity": model} if model else None)
    try:
        return answer.settle(ctx, asked, instruction, dict)[0]
    finally:
        asked.close()
