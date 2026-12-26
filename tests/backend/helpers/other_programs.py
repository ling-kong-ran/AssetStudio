"""Scripts in place of the agent programs. Everything `core_daemon.ai` writes for the real program is written all the same, and the
script runs in its folder, with its environment and its limits."""
from __future__ import annotations

import sys
import textwrap
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from core_daemon.ai import commands, programs
from core_daemon.store import Store

MCP_URL = "http://127.0.0.1:4178/mcp?scope=model_3d"


def installed(monkeypatch, *names: str) -> None:
    """These programs and no others are on this computer. Nothing can be started where they are said to lie."""
    found = {binary: f"/programs/{name}" for name in names for binary in programs.PROGRAMS[name].binaries[:1]}
    monkeypatch.setattr(programs, "_which_cli", found.get)


def started_instead(monkeypatch, name: str, what: Path | Callable[[str, Path], list[str]]) -> list[dict[str, Any]]:
    """`name` alone is installed, and `what` starts in its place: a script that gets the text as its argument, or a function
    `(text, folder) -> argv`. Gives the list of the starts, with what `commands.build` was given and what it made."""
    installed(monkeypatch, name)
    starts, build = [], commands.build

    def other(store, cli_name, cli_exe, text, folder, **options):
        made = build(store, cli_name, cli_exe, text, folder, **options)
        starts.append({"cli": cli_name, "text": text, "folder": folder, "made": made, **options})
        argv = [sys.executable, str(what), text] if isinstance(what, Path) else what(text, folder)
        return replace(made, argv=argv, stdin=None)

    monkeypatch.setattr(commands, "build", other)
    return starts


def command(cli: str, folder: Path, text: str = "do the job", *, store: Store | None = None, url: str = MCP_URL, **options) -> tuple[Any, ...]:
    """What starts `cli` in `folder` with our tools: its words, what it finds in its environment, and the file with the key."""
    folder.mkdir(parents=True, exist_ok=True)
    made = commands.build(store or Store(folder.parent / "data"), cli, f"/bin/{cli}", text, folder,
                          **{"tools": (url, "tok"), "native_skills": True, **options})
    return made.argv, made.env, made.secret


def chosen_script(store: Store, tmp_path: Path, name: str, code: str) -> None:
    """Makes a Python script the custom CLI the user has chosen and allowed."""
    script = tmp_path / f"{name}.py"
    script.write_text(textwrap.dedent(code), encoding="utf-8")
    programs.save_cli_settings(store, preferred_cli="custom", allow_unrestricted={"custom": True}, custom_cli_name=name,
                              custom_cli_command=sys.executable, custom_cli_args=f'"{script}" --prompt {{prompt}}')
