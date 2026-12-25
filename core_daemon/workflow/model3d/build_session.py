"""The session of the agent program that builds one part with Blender. It leaves the model and the script that makes it."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Mapping

from ... import agent_files, ai
from ...i18n import tr
from ...store import Problem

NOTES_FILE = "notes.md"


def build(ctx: Any, instruction: str, folder: Path, *, title: str, files: Mapping[str, Path] = {}, earlier: Path | None = None) -> dict[str, str]:
    """One session with the tools of the 3D workshop that must leave output.glb and build.py in `folder`.

    `files` are laid there first, and what is worth going on from of `earlier`, the folder of a session that broke off. `title` names the
    part to the person. The Blender tools put what they build into the folder (`agent_files.hand_to_workflow`); a session that runs out of
    time still counts when its model and script are there.
    """
    for name, source in files.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    if earlier is not None:
        script = folder / "previous" / "build.py"
        instruction = f"{_handed_on(earlier, folder / 'previous')}\n\n{instruction}"
    else:
        script = folder / "previous_build.py"
    if script.is_file():
        instruction += "\nPrevious script (reference only):\n" + script.read_text(encoding="utf-8")
    instruction += (
        "\n\nCall model_3d(action=\"blender_build\", params={\"script\": \"<inline Blender Python>\", "
        "\"preserve_parts\": true, \"render_4view\": false, \"bake_ao\": false, \"bake_pbr\": false}). "
        "The application saves build.py and output.glb together. Do not write or copy files, discover tools, "
        "load project context or start another workflow. Use one build if it satisfies the contract. "
        "Only revise on a concrete error. Return the successful asset ID.\n"
        f"The current folder is {folder.resolve()}."
    )
    try:
        ai.run_session(ctx, "\n\n".join(filter(None, (ctx.guidance(), instruction))), folder, scope="model_3d", documents=True, models=ctx.models,
                       patient=True)
    except Problem as exc:
        if exc.code != "AGENT_TIMEOUT" or not ((folder / "output.glb").is_file() and (folder / "build.py").is_file()):
            raise
        ctx.log(tr("{name}：时间用完了，用已经建好的最后一版", name=title))
    result = last_build(ctx.store, folder)
    if not Path(result["glbPath"]).is_file():
        raise Problem(502, tr("{name}：AI 没有留下建好的模型文件", name=title), code="AGENT_NO_MODEL")
    if not Path(result["scriptPath"]).is_file():
        raise Problem(502, tr("{name}：AI 没有留下建模脚本", name=title), code="AGENT_NO_SCRIPT")
    return result


def last_build(store: Any, folder: Path) -> dict[str, str]:
    """What a session has left in `folder`: the build its agent names in output.json, else the last one. The files need not be there."""
    glb = folder / "output.glb"
    versioned = (folder / ".builds" / "latest.json").is_file()
    choice = folder / "output.json"
    try:
        if versioned:
            agent_files.restore_workflow_build(store, folder)  # the agent may have edited build.py since
    except (OSError, KeyError, TypeError, ValueError, Problem) as exc:
        raise Problem(409, str(exc), code="INVALID_BUILD_RECEIPT") from exc
    if choice.is_file():
        try:
            chosen = json.loads(choice.read_text(encoding="utf-8"))
            if not isinstance(chosen, dict) or not chosen.get("assetId"):
                raise ValueError("output.json must contain a non-empty assetId")
            if versioned:
                if not agent_files.restore_workflow_build(store, folder, str(chosen["assetId"])):
                    raise ValueError(f"{chosen['assetId']} is none of the models built here")
            else:
                shutil.copyfile(store.asset_path(str(chosen["assetId"])), glb)
        except (OSError, KeyError, TypeError, ValueError, Problem) as exc:
            raise Problem(422, f"output.json in {folder.name} names no usable model: {exc}") from exc
    return {"dir": str(folder), "glbPath": str(glb), "scriptPath": str(folder / "build.py")}


def _handed_on(earlier: Path, previous: Path) -> str:
    """Lays what a session that broke off had made into `previous`, and says what is there."""
    previous.mkdir(exist_ok=True)
    said = ["An earlier attempt was interrupted. Continue from its work instead of starting over."]
    for path, text in ((earlier / "build.py", "Its last script is in previous/build.py ({size} bytes)."),
                       *((path, "Its last render is previous/{name}.") for path in sorted(earlier.glob("render*.png"))[-1:]),
                       (earlier / NOTES_FILE, "Its notes with the open items are in previous/notes.md.")):
        if path.is_file() and not path.is_symlink():
            shutil.copyfile(path, previous / path.name)
            said.append(text.format(name=path.name, size=path.stat().st_size))
    return " ".join(said)
