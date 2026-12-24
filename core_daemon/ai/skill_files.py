"""Puts the app's skills, as they are in effect on this computer, where an agent program reads its own."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Literal, Sequence

from .. import agent_files, agent_skills
from ..i18n import tr
from ..presets import store as preset_store
from ..store import Problem, Store
from .programs import PROGRAMS


def install_native_skills(store: Store, cli_name: str, work_dir: Path, skills: Sequence[str] | Literal["all"]) -> Path | None:
    """Put these skills where `cli_name` finds them. Each of these programs wants a folder per skill holding `SKILL.md` with
    `name` and `description` in its front matter, which is what a skill (`agent_skills.files_in_effect`) is made of.

    Returns the plugin folder for Claude Code, for the others the folder in `work_dir` where they discover their own
    skills. None when there is nothing to put, or no verified location for the CLI.
    """
    rel = PROGRAMS[cli_name].skills
    if not skills or not rel and cli_name != "claude":
        return None
    there = [entry["slug"] for entry in preset_store.bundled(agent_skills.FAMILY).values()]
    if not there:
        raise Problem(500, tr("内置技能目录不存在：{root}", root=agent_skills.skills_root()))
    wanted = there if skills == "all" else skills
    if unknown := sorted(set(wanted) - set(there)):
        raise Problem(500, tr("没有这个内置技能：{names}", names="、".join(unknown)))
    texts = {skill: agent_skills.files_in_effect(store, skill) for skill in wanted}
    if not rel:
        return _claude_skill_plugin(store, texts)
    _write_folders(Path(work_dir) / rel, texts)
    return Path(work_dir) / rel


def _write_folders(root: Path, folders: dict[str, dict[str, bytes]]) -> None:
    """Make each of these folders under `root` hold exactly its files. What an earlier session got may lie there: a file is
    written only when its bytes differ, one the version in effect does not have is removed. Nothing beside them is touched."""
    for name, files in folders.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            if old.is_file() and old.name not in files:
                old.unlink()
        for name, data in files.items():
            dst = folder / name
            if not (dst.is_file() and dst.read_bytes() == data):
                dst.write_bytes(data)


CLAUDE_PLUGIN = "assetstudio"  # Claude Code lists a skill as `assetstudio:<skill>`
# What the Skill tool could start besides our skills is switched off: those that come with Claude Code (some start further
# sessions) and the one of its built-in plugin. A `!` command inside a skill's text is not run either.
CLAUDE_SKILL_SETTINGS: dict[str, Any] = {
    "disableBundledSkills": True, "skillOverrides": {"plugin-authoring": "off"}, "disableSkillShellExecution": True,
}
_CLAUDE_PLUGIN_LOCK = threading.Lock()


def _claude_skill_plugin(store: Store, skills: dict[str, dict[str, bytes]]) -> Path:
    """The skills as a Claude Code plugin. Skills in the folder of the session would only be read together with the settings there,
    which the agent can write. The plugin lies beside those folders, where the agent may read it and nothing else.
    Its name is a hash of the content, so an edit or another step never changes the folder of a running session;
    `agent_files.sweep_stale_scratch_dirs` removes the ones no longer used."""
    folders = {".claude-plugin": {"plugin.json": json.dumps({"name": CLAUDE_PLUGIN}).encode()},
               **{f"skills/{skill}": files for skill, files in skills.items()}}
    content = hashlib.sha256()
    for folder, files in sorted(folders.items()):
        for name, data in sorted(files.items()):
            content.update(f"{folder}/{name}\0{len(data)}\0".encode() + data)
    root = agent_files.scratch_root(store).resolve() / f"claude_skills_{content.hexdigest()[:agent_files.BUILD_KEY]}"
    with _CLAUDE_PLUGIN_LOCK:
        _write_folders(root, folders)
        os.utime(root)
    return root
