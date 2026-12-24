"""Agent programs, models and picture services are reached in one place, `core_daemon/ai/`.

Other modules use only what the package exports. A module that starts a program or talks to a server itself stands in a
list below; whoever adds one says there why it does not belong to the package.
"""
import ast
from pathlib import Path

import pytest

from core_daemon import ai

DAEMON = Path(__file__).resolve().parents[2] / "core_daemon"

WATCHED = ("httpx", "requests", "aiohttp", "urllib.request", "http.client", "subprocess", "mcp.client", "playwright",
           "core_daemon.run_program")
STARTERS = {"asyncio": ("create_subprocess_",), "os": ("system", "popen", "startfile", "spawn", "exec", "posix_spawn")}

# (module, what it uses) -> why this is not work of an agent, a model or a picture service
STAYS = {
    ("run_program", "subprocess"): "the shared way to run a program with limits",
    ("workflow/procs", "subprocess"): "reads and ends process trees",
    ("blender", "core_daemon.run_program"): "Blender in the background",
    ("bake_backend", "subprocess"): "asks the graphics driver how much memory is free",
    ("gpu_diff_opt", "subprocess"): "the optimisation on the graphics card runs in a Python with PyTorch",
    ("motion_mocap", "subprocess"): "motion capture runs in its own Python",
    ("motion_t2m", "subprocess"): "the local motion model runs in its own Python",
    ("motion_t2m", "httpx"): "a motion service, which answers with a file of motion",
    ("sfx_master", "subprocess"): "ffmpeg",
    ("vfx/stage", "subprocess"): "Node builds the stage page",
    ("vfx/stage", "playwright"): "the browser that draws effects",
    ("publish", "subprocess"): "opens the editor the person works in",
    ("editors", "subprocess"): "asks an editor for its version",
    ("editor_updates", "subprocess"): "installs an editor",
    ("editor_updates", "http.client"): "looks for new versions of the editors",
    ("editor_updates", "urllib.request"): "looks for new versions of the editors",
    ("editor_updates", "os.startfile"): "opens a page in the browser of the person",
    ("remote_mcp", "subprocess"): "asks for the addresses of this computer",
    ("cloud_client", "httpx"): "the AssetStudio account",
    ("presets/store", "httpx"): "downloads assets from the AssetStudio cloud",
    ("skill_store", "httpx"): "downloads skills",
    ("workflow/channels/webhook", "httpx"): "tells the person's own server about a run",
}
# These move to core_daemon/ai/ or go. Both lists only get shorter.
REACH_INSIDE = {  # (module, the file of the package it uses)
    ("agent_model_jobs", "channels"),
    ("ai_keys", "image_channels"),
    ("ai_keys", "net"),
    ("blueprint_vision", "channels"),
    ("component_sheets", "channels"),
    ("concept_drafts", "channels"),
    ("flow_media/config", "channels"),
    ("mcp_compact", "channels"),
    ("media", "channels"),
    ("media", "image_channels"),
    ("production", "channels"),
    ("scene_compose", "channels"),
    ("sfx_judge", "net"),
    ("studio_agent", "channels"),
    ("studio_agent", "chat"),
    ("turnaround_draw", "channels"),
    ("vfx_model", "channels"),
    ("vfx_model", "chat"),
    ("vfx_model", "net"),
}
STILL_TO_MOVE = {
    ("agent_cli", "core_daemon.run_program"),
    ("agent_cli", "subprocess"),
    ("agent_model_jobs", "core_daemon.run_program"),
    ("agent_model_jobs", "subprocess"),
    ("ai_keys", "httpx"),
    ("ai_keys", "mcp.client"),
    ("blueprint_vision", "subprocess"),
    ("blueprint_vision", "urllib.request"),
    ("component_parallel", "core_daemon.run_program"),
    ("component_parallel", "subprocess"),
    ("flow_media/browser", "playwright"),
    ("flow_media/browser", "subprocess"),
    ("flow_media/codex", "subprocess"),
    ("flow_media/provider", "playwright"),
    ("studio_agent", "httpx"),
    ("studio_agent", "urllib.request"),
    ("workflow/model3d/agent_step", "core_daemon.run_program"),
}


def _resolved(node: ast.ImportFrom, package: str) -> str:
    """The module of `from ... import`, written out in full."""
    if not node.level:
        return node.module or ""
    base = package.split(".")[: len(package.split(".")) - node.level + 1]
    return ".".join([*base, *([node.module] if node.module else [])])


def _starter(module: str, name: str) -> bool:
    return name.startswith(STARTERS.get(module, ()))


def outside(source: str, package: str = "core_daemon") -> set[str]:
    """What the text of a module uses to start programs or to talk to servers."""
    tree, names, found = ast.parse(source), set(), set()
    aliases: dict[str, str] = {}  # the name in this module -> os or asyncio
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
            aliases |= {a.asname or a.name: a.name for a in node.names if a.name in STARTERS}
        elif isinstance(node, ast.ImportFrom):
            module = _resolved(node, package)
            names |= {module, *(f"{module}.{a.name}" for a in node.names)}
            found |= {f"{module}.{a.name}" for a in node.names if _starter(module, a.name)}
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if called in ("import_module", "__import__"):
                names.add(node.args[0].value)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = aliases.get(node.value.id, "")
            if _starter(module, node.attr):
                found.add(f"{module}.{node.attr}")
    return found | {w for w in WATCHED if any(n == w or n.startswith(w + ".") for n in names)}


def reached(source: str, package: str = "core_daemon") -> set[str]:
    """What the text of a module uses of `core_daemon.ai` that the package does not export."""
    tree, names, bound = ast.parse(source), set(), set()  # bound: the names of the package itself in this module
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
            bound |= {a.asname for a in node.names if a.asname and a.name == "core_daemon.ai"}
        elif isinstance(node, ast.ImportFrom):
            module = _resolved(node, package)
            names |= {f"{module}.{a.name}" for a in node.names}
            bound |= {a.asname or a.name for a in node.names if f"{module}.{a.name}" == "core_daemon.ai"}
    names |= {f"core_daemon.ai.{node.attr}" for node in ast.walk(tree)
              if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in bound}
    inside = {name.split(".")[2] for name in names if name.startswith("core_daemon.ai.")}
    return inside - set(ai.__all__) - {"*"}


def modules():
    for path in sorted(DAEMON.rglob("*.py")):
        inside = path.relative_to(DAEMON)
        if inside.parts[0] not in ("ai", "scripts", "tests"):
            yield inside.with_suffix("").as_posix(), path.read_text(encoding="utf-8"), ".".join(["core_daemon", *inside.parent.parts])


def test_only_what_the_package_exports_is_used():
    found = {(name, used) for name, text, package in modules() for used in reached(text, package)}
    assert found - REACH_INSIDE == set(), "use a name that core_daemon.ai exports"
    assert REACH_INSIDE - found == set(), "no longer used: take them off the list"


def test_every_way_out_of_the_daemon_is_known():
    found = {(name, used) for name, text, package in modules() for used in outside(text, package)}
    known = set(STAYS) | STILL_TO_MOVE
    assert not set(STAYS) & STILL_TO_MOVE
    assert found - known == set(), "new ways to start a program or to reach a server"
    assert known - found == set(), "no longer used: take them off the list"


@pytest.mark.parametrize(("source", "package", "used"), [
    ("import httpx", "core_daemon", {"httpx"}),
    ("def f():\n    from urllib import request as r", "core_daemon", {"urllib.request"}),
    ("from urllib import parse, error", "core_daemon", set()),
    ("from mcp.client.streamable_http import streamable_http_client", "core_daemon", {"mcp.client"}),
    ("from mcp.server.fastmcp import FastMCP", "core_daemon", set()),
    ("from ..run_program import run", "core_daemon.vfx", {"core_daemon.run_program"}),
    ("from . import run_program", "core_daemon", {"core_daemon.run_program"}),
    ("import importlib\nimportlib.import_module('playwright.sync_api')", "core_daemon", {"playwright"}),
    ("import os as o\no.execvp('a', [])\no.path.join('a')", "core_daemon", {"os.execvp"}),
    ("from asyncio import create_subprocess_exec", "core_daemon", {"asyncio.create_subprocess_exec"}),
])
def test_every_way_of_writing_it_is_seen(source, package, used):
    assert outside(source, package) == used


@pytest.mark.parametrize(("source", "package", "used"), [
    ("from .ai import channels", "core_daemon", {"channels"}),
    ("from ...ai.net import post_json", "core_daemon.workflow.model3d", {"net"}),
    ("import core_daemon.ai.chat", "core_daemon", {"chat"}),
    ("def f():\n    from .. import ai as shared\n    shared.channels.x()", "core_daemon.vfx", {"channels"}),
    ("from .. import ai_keys", "core_daemon.vfx", set()),
])
def test_every_way_into_the_package_is_seen(source, package, used):
    assert reached(source, package) == used
