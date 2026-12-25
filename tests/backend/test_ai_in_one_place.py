"""Agent programs, models and picture services are reached in one place, `core_daemon/ai/`.

Other modules use only what the package exports. A module that starts a program or talks to a server itself stands in the
first list below; whoever adds one says there why it does not belong to the package.
"""
import ast
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import pytest

from core_daemon import ai

DAEMON = Path(__file__).resolve().parents[2] / "core_daemon"

WATCHED = ("httpx", "requests", "aiohttp", "urllib3", "websockets", "urllib.request", "http.client", "openai", "anthropic",
           "google.genai", "mcp.client", "playwright", "subprocess", "asyncio.subprocess", "core_daemon.run_program")
STARTERS = {"asyncio": ("create_subprocess_",), "os": ("system", "popen", "startfile", "spawn", "exec", "posix_spawn")}
LOOP_STARTERS = {"subprocess_exec", "subprocess_shell"}  # methods of every asyncio loop

# (module, what it uses) -> why this is not work of an agent, a model or a picture service
STAYS = {
    ("run_program", "subprocess"): "the shared way to run a program with limits",
    ("workflow/procs", "subprocess"): "reads and ends process trees",
    ("blender", "core_daemon.run_program"): "Blender in the background",
    ("package_script", "core_daemon.run_program"): "scripts of workflow packages in the Python of the app",
    ("bake_backend", "core_daemon.run_program"): "asks the graphics driver how much memory is free",
    ("gpu_diff_opt", "subprocess"): "the optimisation on the graphics card runs in a Python with PyTorch",
    ("motion_mocap", "core_daemon.run_program"): "motion capture runs in its own Python",
    ("motion_t2m", "core_daemon.run_program"): "the local motion model runs in its own Python",
    ("motion_t2m", "httpx"): "a motion service, which answers with a file of motion",
    ("sound_design/files", "core_daemon.run_program"): "ffmpeg",
    ("engine_place", "core_daemon.run_program"): "Unity, Godot and Unreal in the background",
    ("headless", "core_daemon.run_program"): "Node builds the pages that draw",
    ("headless", "playwright"): "the browser that draws effects, interfaces and scenes",
    ("vfx/stage", "playwright"): "says why an effect was not drawn",
    ("ui_design/look", "playwright"): "says why an interface was not drawn",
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
# These use what core_daemon.ai exports, or go. The list only gets shorter.
REACH_INSIDE = {  # (module, the file of the package it uses)
    ("agent_model_jobs", "channels"),
    ("api", "flow"),
    ("blueprint_vision", "answer"),
    ("blueprint_vision", "channels"),
    ("blueprint_vision", "chat"),
    ("blueprint_vision", "net"),
    ("blueprint_vision", "work"),
    ("cloud_client", "net"),  # `Passing`
    ("component_sheets", "channels"),
    ("concept_drafts", "channels"),
    ("designing", "work"),
    ("mcp_compact", "channels"),
    ("media", "pictures"),
    ("media", "work"),
    ("presets/store", "net"),  # `Passing`
    ("production", "channels"),
    ("studio_agent", "channels"),
    ("turnaround_draw", "channels"),
    ("vfx_model", "answer"),
    ("vfx_model", "channels"),
    ("vfx_model", "work"),
    ("workflow/model3d/agent_step", "answer"),
    ("workflow/package/paid", "net"),  # `Passing`
    ("workflow/pictures", "pictures"),
    # The older ways to start a program, and whoever calls them or looks something up through agent_cli.
    *((module, file) for file, modules_ in {
        "answer": ("agent_cli",),
        "work": ("agent_cli",),
        "agent": ("agent_cli", "agent_model_jobs", "api", "component_parallel", "production", "workflow/model3d/agent_step"),
        "commands": ("agent_cli", "provider_login"),
        "events": ("agent_cli", "component_parallel_assembly", "component_steps"),
        "programs": ("agent_cli", "agent_model_jobs", "component_parallel", "component_parallel_assembly", "mcp_workflows",
                     "model_critic", "production", "studio_agent", "workflow/graphs/model_3d",
                     "workflow/api", "workflow/model3d/agent_step", "workflow/model3d/build", "workflow/runtime", "workflow/website_steps",
                     "workflow/workshop_steps"),
    }.items() for module in modules_),
}


def _package(path: Path) -> str:
    return ".".join(["core_daemon", *path.relative_to(DAEMON).parent.parts])


def _resolved(node: ast.ImportFrom, package: str) -> str:
    """The module of `from ... import`, written out in full."""
    if not node.level:
        return node.module or ""
    base = package.split(".")[: len(package.split(".")) - node.level + 1]
    return ".".join([*base, *([node.module] if node.module else [])])


def _bound(nodes, package: str) -> dict[str, set[str]]:
    """The names that imports give a module, and what each stands for, written out in full."""
    names = defaultdict(set)
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                names[a.asname or a.name.split(".")[0]].add(a.name if a.asname else a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                names[a.asname or a.name].add(f"{_resolved(node, package)}.{a.name}")
    return names


def _outside_functions(node: ast.AST):
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            yield child
            yield from _outside_functions(child)


@lru_cache(maxsize=None)
def _offers(path: Path) -> dict[str, set[str]]:
    """What other modules can use through this one, because it imports it."""
    return _bound(_outside_functions(ast.parse(path.read_text(encoding="utf-8"))), _package(path))


def _origins(name: str, seen: frozenset = frozenset()) -> set[str]:
    """Where a name comes from when it is used through another module of the daemon. What `core_daemon.ai` offers is its own."""
    parts = name.split(".")
    if parts[0] != "core_daemon" or name in seen:
        return {name}
    for end in range(len(parts) - 1, 0, -1):
        place = DAEMON.joinpath(*parts[1:end])
        path = next((p for p in (place.with_suffix(".py"), place / "__init__.py") if p.is_file()), None)
        if path and parts[:end] != ["core_daemon", "ai"]:
            found = {".".join([full, *parts[end + 1:]]) for full in _offers(path).get(parts[end], ())}
            return set().union(*(_origins(full, seen | {name}) for full in found)) if found else {name}
    return {name}


def _chain(node: ast.AST) -> list[str]:
    """`a.b.c` as its parts; nothing when it does not start with a name."""
    if isinstance(node, ast.Name):
        return [node.id]
    before = _chain(node.value) if isinstance(node, ast.Attribute) else []
    return [*before, node.attr] if before else []


def _uses(source: str, package: str) -> set[str]:
    """Every module, and every name in one, that the text of a module uses, written out in full."""
    nodes = list(ast.walk(ast.parse(source)))
    names, bound = set(), _bound(nodes, package)
    for node in nodes:
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names |= {_resolved(node, package), *(f"{_resolved(node, package)}.{a.name}" for a in node.names)}
        elif isinstance(node, ast.Attribute):
            first, *rest = _chain(node) or [""]
            names |= {".".join([full, *rest]) for full in bound.get(first, ())} | ({node.attr} & LOOP_STARTERS)
        elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if called in ("import_module", "__import__"):
                names.add(node.args[0].value)
    return set().union(*map(_origins, names))


def outside(source: str, package: str = "core_daemon") -> set[str]:
    """What the text of a module uses to start programs or to talk to servers."""
    names = _uses(source, package)
    found = names & LOOP_STARTERS
    for name in names:
        module, _, rest = name.partition(".")
        if rest.startswith(STARTERS.get(module, ())):
            found.add(f"{module}.{rest.split('.')[0]}")
    return found | {w for w in WATCHED if any(n == w or n.startswith(w + ".") for n in names)}


def reached(source: str, package: str = "core_daemon") -> set[str]:
    """What the text of a module uses of `core_daemon.ai` that the package does not export."""
    inside = {name.split(".")[2] for name in _uses(source, package) if name.startswith("core_daemon.ai.")}
    return inside - set(ai.__all__) - {"*"}


def modules():
    for path in sorted(DAEMON.rglob("*.py")):
        inside = path.relative_to(DAEMON)
        if inside.parts[0] not in ("ai", "scripts", "tests"):
            yield inside.with_suffix("").as_posix(), path.read_text(encoding="utf-8"), _package(path)


def test_only_what_the_package_exports_is_used():
    found = {(name, used) for name, text, package in modules() for used in reached(text, package)}
    assert found - REACH_INSIDE == set(), "use a name that core_daemon.ai exports"
    assert REACH_INSIDE - found == set(), "no longer used: take them off the list"


def test_every_way_out_of_the_daemon_is_known():
    found = {(name, used) for name, text, package in modules() for used in outside(text, package)}
    assert found - set(STAYS) == set(), "new ways to start a program or to reach a server"
    assert set(STAYS) - found == set(), "no longer used: take them off the list"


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
    ("import asyncio\nasyncio.subprocess.create_subprocess_exec('a')", "core_daemon", {"asyncio.subprocess"}),
    ("import asyncio\nasyncio.get_running_loop().subprocess_exec(None, 'a')", "core_daemon", {"subprocess_exec"}),
    ("import urllib\nurllib.request.urlopen('a')", "core_daemon", {"urllib.request"}),
    ("def f():\n    import httpx as m\ndef g():\n    from . import sound as m\n    m.play()", "core_daemon", {"httpx"}),
    ("from google import genai\nimport openai, urllib3", "core_daemon", {"google.genai", "openai", "urllib3"}),
])
def test_these_ways_of_writing_it_are_seen(source, package, used):
    assert outside(source, package) == used


@pytest.mark.parametrize(("source", "package", "used"), [
    ("from .ai import channels", "core_daemon", {"channels"}),
    ("from ...ai.net import send", "core_daemon.workflow.model3d", {"net"}),
    ("import core_daemon.ai.chat", "core_daemon", {"chat"}),
    ("def f():\n    from .. import ai as shared\n    shared.channels.x()", "core_daemon.vfx", {"channels"}),
    ("from .. import ai_keys", "core_daemon.vfx", set()),
])
def test_these_ways_into_the_package_are_seen(source, package, used):
    assert reached(source, package) == used


@pytest.fixture
def neighbours(tmp_path, monkeypatch):
    """A small daemon in place of the real one, so that the cases do not depend on what the real modules import."""
    for name, text in {
        "tool.py": "import os, subprocess\nfrom urllib import request as web\nfrom . import run_program\nfrom .ai import ask, net\n"
                   "def play():\n    from urllib import request\ndef request():\n    pass\n",
        "deep/__init__.py": "from ..tool import run_program as runner\n",
        "deep/circle.py": "from .circle import again\n",
        "ai/__init__.py": "from .answer import ask\n",
        "ai/answer.py": "", "ai/net.py": "import httpx\n", "run_program.py": "import subprocess\n",
    }.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(f"{__name__}.DAEMON", tmp_path)
    monkeypatch.setattr(ai, "__all__", ["ask"])


@pytest.mark.parametrize(("source", "package", "used", "inside"), [
    ("from . import tool\ntool.run_program.run(['a'])", "core_daemon", {"core_daemon.run_program"}, set()),
    ("from .. import tool as t\nt.subprocess.run(['a'])\nt.web.urlopen('a')", "core_daemon.deep", {"subprocess", "urllib.request"}, set()),
    ("import core_daemon.tool\ncore_daemon.tool.os.system('a')", "core_daemon", {"os.system"}, set()),
    ("from .tool import subprocess as s", "core_daemon", {"subprocess"}, set()),
    ("from . import deep\ndeep.runner.run(['a'])", "core_daemon", {"core_daemon.run_program"}, set()),
    ("from . import tool\ntool.net.send('a')", "core_daemon", set(), {"net"}),
    ("from .ai import net\nnet.httpx.get('a')", "core_daemon", {"httpx"}, {"net"}),
    ("from . import ai, tool\nai.ask('a')\ntool.ask('a')\ntool.play()\ntool.request()", "core_daemon", set(), set()),
    ("from .deep.circle import again", "core_daemon", set(), set()),
])
def test_what_is_used_through_another_module_is_seen(neighbours, source, package, used, inside):
    assert outside(source, package) == used
    assert reached(source, package) == inside
