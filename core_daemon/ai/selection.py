"""Keep a workflow's program and dialogue endpoints across queues, children and retries."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..i18n import tr
from ..store import Problem
from . import channels, chat, programs


def endpoint(channel: dict[str, Any]) -> dict[str, Any]:
    key = [channel[k] for k in ("id", "model", "protocol", "baseUrl")]
    return {"id": channel["id"], "model": channel["model"], "transport": channel["protocol"],
            "identity": hashlib.sha256(json.dumps(key).encode()).hexdigest(),
            "formats": sorted(chat.channel_types(channel))}


def selection_for_run(store: Any, data: dict[str, Any]) -> dict[str, Any]:
    """Persist no credentials or local paths. Keep automatic program selection automatic."""
    choice = data.get("cli") or programs.get_cli_settings(store)["preferredCli"]
    selected: dict[str, Any] = {}
    if choice and choice != "auto":
        if choice not in programs.PROGRAMS:
            raise Problem(422, tr("任务参数无效"))
        model = data.get("cliModel") or programs.named_in_run(choice).get("cliModel") or programs.default_model(choice)
        spec = programs.PROGRAMS[choice]
        selected.update(cli=choice, model=model, transport="ACP" if spec.acp else "CLI",
                        formats=sorted(chat.IMAGES | {chat.WAV, chat.MP4} if spec.acp else chat.IMAGES))
    listing = channels.list_ai_providers(store)
    providers = listing["providers"]
    dialogue = next((p for p in providers if p["id"] == listing["activeLlm"] and p["capability"] == "dialogue"), None)
    review = next((p for p in providers if p["capability"] == "multimodal" and p["enabled"] and
                   (p["configured"] or p.get("keyError"))), dialogue)
    for role, channel in (("answers", dialogue), ("reviews", review)):
        selected[role] = endpoint(channel) if channel else None
    return selected


def confirmed(store: Any, saved: dict[str, Any], cli: str | None) -> dict[str, Any]:
    """The selection of a run that a person continues or starts again, which confirms anew who works on it: the program `cli` they have
    selected now in the place of another one, and today's channels in the place of those that are gone or lead somewhere else.
    What can still be used stays, whatever has become the default since."""
    listed = {row["id"]: row for row in channels.list_ai_providers(store)["providers"]}
    now = selection_for_run(store, {"cli": cli} if cli else {})
    kept = {role: saved[role] if saved[role] is None or (saved[role]["id"] in listed and
                                                          endpoint(listed[saved[role]["id"]])["identity"] == saved[role]["identity"])
            else now[role] for role in ("answers", "reviews")}
    program = now if cli and saved.get("cli") not in (None, cli) else saved
    return {**{key: value for key, value in program.items() if key not in kept}, **kept}


def channel_for(ctx: Any, review: bool) -> dict[str, Any] | None:
    """Find a pinned channel by id even if the global default changed. Read its key only now."""
    selection = getattr(ctx, "selection", None)
    if not selection:
        return (channels.get_reviewer_config if review else channels.get_active_llm_config)(ctx.store)
    saved = selection["reviews" if review else "answers"]
    if saved is None:
        return None
    found = next((p for p in channels.list_ai_providers(ctx.store)["providers"] if p["id"] == saved["id"]), None)
    if found is None or endpoint(found)["identity"] != saved["identity"]:
        raise Problem(409, tr("媒体评审通道或模型已更改，请重新确认后再试。"), code="MEDIA_CHANGED")
    return channels.dialogue_config(ctx.store, found)
