"""How a workflow node has an agent program answer or build.

`ask_json` is a question (`ai/answer.py`), `build_glb` a long session with the AssetStudio MCP that leaves a model and its script.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Mapping

from ... import agent_files, agent_skills
from ...ai import agent, answer, programs
from ...i18n import tr
from ...store import Problem
from .. import gates, packs

NOTES_FILE = "notes.md"


def run_input(ctx: Any) -> dict[str, Any]:
    """What the run was started with. Every child, recovery and fresh review keeps to the program chosen there."""
    root = ctx.records.run(ctx.root_run_id) if getattr(ctx, "root_run_id", None) else None
    return (root or {}).get("input") or {}


def _models(ctx: Any) -> dict[str, str] | None:
    model = run_input(ctx).get("cliModel")
    return {"codex": model} if model else None


def _guidance(ctx: Any, work_dir: Path) -> str:
    """What the step declares that whoever works on it has to know."""
    return packs.for_current_node(agent_skills.workflow_guidance(ctx.store, *ctx.skills(), work_dir))


def run_cli(
    instruction: str,
    work_dir: Path,
    *,
    cli: str | None,
    scope: str,
    timeout: float,
    done: threading.Event | None = None,
) -> str:
    """One session of the run's program in `work_dir`, its final text. One on the model starts with the guidance of its step.
    The rest is as in `agent.run_session`."""
    ctx: Any = gates.context()
    on_the_model = scope == "model_3d"
    if on_the_model and (guidance := _guidance(ctx, work_dir)):
        instruction = f"{guidance}\n\n{instruction}"
    return agent.run_session(ctx, instruction, work_dir, scope=scope, seconds=timeout, documents=on_the_model, program=ctx.program or cli,
                             models=_models(ctx), pauses=agent.PAUSES, done=done).text


def _stage_files(work_dir: Path, files: Mapping[str, Path]) -> None:
    for name, source in files.items():
        target = work_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def ask_json(
    name: str,
    instruction: str,
    *,
    files: Mapping[str, Path] = {},
    check: Callable[[dict], dict],
    timeout: float = 420.0,
    cli: str | None = None,
    fresh_reviewer: bool = False,
    output_schema: dict[str, Any] | None = None,
    reuse: str | None = None,
) -> dict:
    """A question to the agent program about `files`, with the guidance of the step and the tools of the 3D workshop.

    `check` validates and normalises, raising ValueError(text); the text goes back to the model, at most twice.
    With `reuse` (the caller's scope, such as a plan round), an answer that passed `check` is kept for this run
    and returned again, checked anew, when the same request with the same files and schema is asked after a
    later step of the node failed. A different request, scope, file or run asks the model.
    """
    ctx: Any = gates.context()
    kept, given = None, []  # the answer as it was given, because `check` may edit it in place
    if reuse is not None:
        digest = hashlib.sha256(json.dumps([instruction, output_schema], sort_keys=True, default=str).encode())
        for label, source in sorted(files.items()):
            digest.update(label.encode() + b"\0" + hashlib.sha256(Path(source).read_bytes()).digest())
        kept = f"answer:{name}:{reuse}:{digest.hexdigest()}"
        stored = ctx.records.once_get(ctx.run_id, kept)
        if stored and stored["state"] == "done":
            try:
                result = check(stored["value"])
            except ValueError as exc:
                ctx.log(f"{name}: kept answer no longer passes ({str(exc)[:200]}), asking again")
            else:
                ctx.log(f"{name}: reusing the answer already accepted for this request")
                return result

    def checked(data: dict) -> dict:
        given[:] = [json.dumps(data)]
        try:
            return check(data)
        except answer.Repair:  # what is asked for now is only a part of the answer
            given.clear()
            raise

    asked = answer.Program(ctx, files, timeout, tools=True, models=_models(ctx),
                           program=ctx.program or (programs.another(ctx.store, cli) if fresh_reviewer else cli))
    try:
        result, _ = answer.settle(ctx, asked, instruction, checked, output_schema,
                                  before=_guidance(ctx, asked.folder) if ctx.run_id else "")
    finally:
        asked.close()
    if kept is not None and given:
        ctx.records.once_done(ctx.run_id, kept, json.loads(given[0]))
    return result


def _handoff(resume_dir: Path) -> str:
    parts = ["An earlier attempt was interrupted. Continue from its work instead of starting over."]
    script = resume_dir / "build.py"
    if script.is_file():
        parts.append(f"Its last script is in previous/build.py ({script.stat().st_size} bytes).")
    renders = sorted((resume_dir).glob("render*.png"))
    if renders:
        parts.append(f"Its last render is previous/{renders[-1].name}.")
    if (resume_dir / NOTES_FILE).is_file():
        parts.append("Its notes with the open items are in previous/notes.md.")
    return " ".join(parts)


def _keep_chosen(store: Any, work_dir: Path, glb: Path) -> None:
    """The agent may name an earlier build in output.json; an answer that names no model leaves the last one."""
    choice = work_dir / "output.json"
    versioned = (work_dir / ".builds" / "latest.json").is_file()
    if versioned:
        # The CLI may have edited build.py after the last successful call.
        agent_files.restore_workflow_build(store, work_dir)
    if not choice.is_file():
        return
    try:
        raw_choice = json.loads(choice.read_text(encoding="utf-8"))
        if not isinstance(raw_choice, dict) or not raw_choice.get("assetId"):
            raise ValueError("output.json must contain a non-empty assetId")
        asset_id = str(raw_choice["assetId"])
        if versioned:
            agent_files.restore_workflow_build(store, work_dir, asset_id)
        else:
            shutil.copyfile(store.asset_path(asset_id), glb)
    except (ValueError, KeyError, TypeError, OSError, Problem) as exc:
        raise Problem(422, f"output.json in {work_dir.name} names no usable model: {exc}") from exc


def build_glb(
    name: str,
    instruction: str,
    *,
    files: Mapping[str, Path] = {},
    resume_dir: Path | None = None,
    timeout: float = 1500.0,
    cli: str | None = None,
) -> dict:
    """One CLI session with the AssetStudio MCP (scope model_3d) that must leave output.glb and build.py.

    The Blender tools put what they build into the session's folder (`agent_files.hand_to_workflow`); a session that
    runs out of time still counts when its model and script are there.
    """
    ctx: Any = gates.context()
    work_dir = ctx.new_dir()
    _stage_files(work_dir, files)
    text = instruction
    if resume_dir is not None and Path(resume_dir).is_dir():
        previous = work_dir / "previous"
        previous.mkdir(exist_ok=True)
        for src in [resume_dir / "build.py", resume_dir / NOTES_FILE, *sorted(resume_dir.glob("render*.png"))[-1:]]:
            if src.is_file() and not src.is_symlink():
                shutil.copyfile(src, previous / src.name)
        if (previous / "build.py").is_file():
            text += "\nPrevious script (reference only):\n" + (previous / "build.py").read_text(encoding="utf-8")[:24000]
        text = f"{_handoff(Path(resume_dir))}\n\n{text}"
    if (work_dir / "previous_build.py").is_file() and resume_dir is None:
        text += "\nPrevious script (reference only):\n" + (work_dir / "previous_build.py").read_text(encoding="utf-8")[:24000]
    text += (
        "\n\nCall model_3d(action=\"blender_build\", params={\"script\": \"<inline Blender Python>\", "
        "\"preserve_parts\": true, \"render_4view\": false, \"bake_ao\": false, \"bake_pbr\": false}). "
        "The application saves build.py and output.glb together. Do not write or copy files, discover tools, "
        "load project context or start another workflow. Use one build if it satisfies the contract. "
        "Only revise on a concrete error. Return the successful asset ID.\n"
        f"The current folder is {work_dir.resolve()}."
    )
    glb, script = work_dir / "output.glb", work_dir / "build.py"
    try:
        run_cli(text, work_dir, cli=cli, scope="model_3d", timeout=timeout)
    except Problem as exc:
        if exc.code != "AGENT_TIMEOUT" or not (glb.is_file() and script.is_file()):
            raise
        ctx.log(tr("{name}：时间用完了，用已经建好的最后一版", name=name))
    _keep_chosen(ctx.store, work_dir, glb)
    if not glb.is_file():
        raise Problem(502, tr("{name}：AI 没有留下建好的模型文件", name=name), code="AGENT_NO_MODEL")
    if not script.is_file():
        raise Problem(502, tr("{name}：AI 没有留下建模脚本", name=name), code="AGENT_NO_SCRIPT")
    return {"glbPath": str(glb), "scriptPath": str(script), "dir": str(work_dir)}
