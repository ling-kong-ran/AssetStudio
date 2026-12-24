"""The only place where a workflow node starts an Agent CLI.

`ask_json` is a short session that answers with a JSON file, `build_glb` a long one with the AssetStudio MCP that leaves
a model and its script. Both go through `run_cli`, which tests replace.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Mapping

from ... import agent_cli, agent_files, agent_skills, planner, run_program
from ...i18n import tr
from ...store import Problem
from .. import gates, packs
from . import json_splice

logger = logging.getLogger(__name__)

MAX_REPEATS = 2
# A CLI that fails before doing anything because its service hiccuped is started again after these pauses (seconds).
# Patient on purpose, about 18 minutes: giving up costs the part one of its few attempts although nothing was tried.
TRANSIENT_PAUSES = (5.0, 15.0, 40.0, 120.0, 300.0, 600.0)
_TRANSIENT = re.compile(
    r"bad gateway|service unavailable|gateway time-?out|too many requests|rate.?limit|overloaded|"
    r"temporarily unavailable|econnreset|connection reset|eligibility check failed|\b(?:429|502|503|504)\b",
    re.IGNORECASE,
)
NOTES_FILE = "notes.md"


def _closing_delimiter(data: str, pos: int) -> str | None:
    """Resolve one adjacent, mismatched close using the JSON container stack.

    A missing close and an extra close can both be plausible. Only attempt
    a repair at an existing boundary, never close a truncated document.
    Brackets in labels, escaped quotes and paths do not affect the stack.
    """
    if not data.endswith("}") or data[pos] not in "]}":
        return None
    closing = {"[": "]", "{": "}"}
    stack = []
    i = 0
    while i < pos:
        char = data[i]
        if char == '"':
            try:
                _, i = json.decoder.scanstring(data, i + 1)
            except ValueError:
                return None
            continue
        if char in closing:
            stack.append(closing[char])
        elif char in "]}" and (not stack or stack.pop() != char):
            return None
        i += 1
    if i != pos or not stack or data[pos] == stack[-1]:
        return None
    left = data[:pos].rstrip()
    tail = data[pos + 1:].lstrip()
    fixes = []
    if len(stack) >= 2 and stack[-2] == data[pos] and left[-1:] in "]}":
        fixes.append(data[:pos] + stack[-1] + data[pos:])
    if left.endswith(data[pos]) and tail and tail[0] in ",]}":
        fixes.append(data[:pos] + data[pos + 1:])
    # Choose a unique complete interpretation, never guess which parent
    # owns neighbouring data. Strict decoding and node validation follow.
    valid = []
    for candidate in fixes:
        try:
            json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        valid.append(candidate)
    return valid[0] if len(valid) == 1 else None


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def _reject_constant(_):
    raise ValueError("invalid number")


def _recover_delimiters(error: json.JSONDecodeError) -> dict[str, Any] | None:
    """Repair only unambiguous separators. Never modify an answer token.

    Interpreter-reported boundaries avoid touching quoted strings, numbers,
    missing fields, truncated records, or adjacent top-level documents.
    """
    if len(error.doc)>512_000 or not error.doc.startswith("{"):
        return None
    decoder = json.JSONDecoder(parse_constant=_reject_constant, object_pairs_hook=_unique_fields)
    for _ in range(6):
        data, pos = error.doc, error.pos
        left, right = data[:pos].rstrip(), data[pos:]
        if not left or not right:
            return None
        if error.msg == "Expecting ',' delimiter":
            array_boundary = left[-1] in "]}" and right[0] in "[{"
            field = False
            if right[0] == '"':
                try:
                    _, end = decoder.raw_decode(right)
                except ValueError:
                    return None
                field = right[end:].lstrip().startswith(":")
            if array_boundary or field:
                data = data[:pos]+","+right
            elif repaired := _closing_delimiter(data, pos):
                data = repaired
            else:
                return None
        elif (left.endswith(",") and right[0] in "]}" and
              error.msg in ("Expecting property name enclosed in double quotes", "Expecting value")
              and left[:-1].rstrip()[-1:] not in "[{,:"):
            data = left[:-1]+right
        else:
            return None
        try:
            recovered = decoder.decode(data)
        except json.JSONDecodeError as next_error:
            error = next_error
        except ValueError:
            return None
        else:
            return recovered if isinstance(recovered,dict) else None
    return None


def _unwrap(reply: str) -> dict[str, Any]:
    try:
        return planner._strip_fences_and_parse_json(reply, object_pairs_hook=_unique_fields)
    except planner.PlannerValidationError as exc:
        if isinstance(exc.__cause__,json.JSONDecodeError):
            recovered = _recover_delimiters(exc.__cause__)
            if recovered is not None:
                logger.info("Recovered JSON delimiters before workflow validation")
                return recovered
        raise ValueError(f"the answer is not a JSON object ({exc})") from exc


def _tokens(stdout: str) -> int:
    """Largest total of a `usage` block in the stream, 0 when the CLI reports none."""
    best = 0
    for raw in stdout.splitlines():
        if '"usage"' not in raw:
            continue
        try:
            event = json.loads(raw.strip())
        except ValueError:
            continue
        usage = event.get("usage") or (event.get("message") or {}).get("usage") or {}
        if isinstance(usage, dict):
            best = max(best, sum(int(v) for k, v in usage.items() if k.endswith("_tokens") and isinstance(v, int)))
    return best


def run_input(ctx: Any) -> dict[str, Any]:
    """What the run was started with. Every child, recovery and fresh review keeps to the program chosen there."""
    root = ctx.records.run(ctx.root_run_id) if getattr(ctx, "root_run_id", None) else None
    return (root or {}).get("input") or {}


def run_cli(
    instruction: str,
    work_dir: Path,
    *,
    cli: str | None,
    scope: str,
    timeout: float,
    cancel: threading.Event | None,
    on_event: Callable[[dict[str, Any]], None] | None,
    syntax_only: bool = False,
    output_schema: dict[str, Any] | None = None,
    done: threading.Event | None = None,
) -> str:
    """Start the CLI in `work_dir` with the AssetStudio MCP and return its final text. `done`: set when its work is accepted, so
    that a program which then does not exit is ended."""
    ctx: Any = gates.context()
    store = ctx.store
    options = run_input(ctx)
    choose = agent_cli.website_cli if scope == "website" else agent_cli.resolve_cli  # not every program can work on a website
    cli_name, cli_exe = choose(store, options.get("cli") or cli)
    model = options.get("cliModel") if cli_name == "codex" else None
    if model:
        ctx.log(f"Codex CLI · {model}")
    mcp_url, mcp_token = agent_cli.resolve_mcp_connection(store, scope=scope)
    settings = agent_cli.get_cli_settings(store) if cli_name == "custom" else None
    stage = getattr(ctx, "node_id", "") if scope == "model_3d" else ""
    if syntax_only:
        stage = "json_correction"
    elif stage:
        guidance = packs.for_current_node(agent_skills.workflow_guidance(store, *ctx.skills(), work_dir))
        if guidance:
            instruction = guidance + "\n\n" + instruction
        # Some CLIs can only see the prompt and images. Pass validated documents as
        # data, without requiring filesystem tools or a second MCP discovery session.
        for doc in sorted(work_dir.glob("*.json")) if cli_name == "codex" else ():
            if doc.name in {"output.json", "result.json", "done.json", "schema.json"} or doc.is_symlink():
                continue
            if doc.stat().st_size <= 256_000:
                data = json.loads(doc.read_text(encoding="utf-8-sig"))
                instruction += f"\nReference data ({doc.name}): " + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    elif output_schema is not None:
        stage = "json_output"
    cmd, extra_env, temp_cfg = agent_cli.build_mcp_command(
        store, cli_name, cli_exe, instruction, work_dir, mcp_url, mcp_token,
        custom_cli=settings, scope=scope, read_dirs=agent_files.read_dirs(store), codex_model=model,
        workflow_stage=stage or None,
        **({"output_schema": output_schema} if output_schema is not None else {}),
    )

    # Windows npm .cmd launchers truncate multiline prompts and interpret shell
    # metacharacters. Codex accepts UTF-8 on stdin, including long plans and feedback.
    stdin_bytes = None
    if cli_name == "codex":
        stdin_bytes = cmd.pop().encode("utf-8")
        for path in sorted(work_dir.iterdir()):
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and path.is_file() and not path.is_symlink():
                cmd.extend(["-i", str(path.resolve())])
        cmd.extend(["--", "-"])

    pieces: list[dict[str, Any]] = []

    def flush() -> None:
        """Report text that streamed in pieces as one item; an answer in JSON is for the program, not for the feed."""
        text = "".join(str(p.get("text") or "") for p in pieces).strip()
        if text and on_event is not None and not text.startswith(("{", "```")):
            on_event({"kind": pieces[0].get("kind"), "text": text})
        pieces.clear()

    def stdout_line(line: str) -> None:
        for item in agent_cli.parse_stream_line(line):
            if pieces and not (item.get("append") and item.get("kind") == pieces[0].get("kind")):
                flush()
            if item.get("append"):
                pieces.append(item)
            elif item.get("kind") == "message":
                pieces.append(item)
                flush()
            elif on_event is not None:
                on_event(item)

    try:
        for pause in (*TRANSIENT_PAUSES, None):
            rc, out, err, timed_out = run_program.run(
                cmd, cwd=work_dir, stdin_bytes=stdin_bytes, timeout=timeout,
                env=agent_cli.build_isolated_env(extra=extra_env, cli_name=cli_name),
                max_output_bytes=run_program.MAX_OUTPUT_BYTES, on_stdout_line=stdout_line, cancel_event=cancel,
                done_event=done,
            )
            flush()
            stdout = out.decode("utf-8", errors="replace")
            if tokens := _tokens(stdout):  # a session that breaks off has used them too
                ctx.spend("tokens", tokens)
            if cancel is not None and cancel.is_set():
                ctx.check_cancelled()
            if timed_out:
                raise Problem(504, tr("本地 {cli} 命令行执行超过 {seconds} 秒仍未完成", cli=cli_name,
                                      seconds=int(timeout)), code="AGENT_TIMEOUT")
            reply, tools, _error = agent_cli.extract_output_text(stdout)
            detail = agent_cli.turn_failure(rc, stdout, err.decode("utf-8", errors="replace"))
            if detail is None:
                break
            # Only a start that did nothing is repeated: a session that already used tools may have changed things.
            if pause is None or tools or not _TRANSIENT.search(detail):
                raise Problem(502, tr("本地 {cli} 命令行执行失败：{detail}", cli=cli_name, detail=detail))
            ctx.log(tr("{cli} 的服务暂时不可用（{detail}），{seconds} 秒后重试", cli=cli_name, detail=detail[:120],
                       seconds=int(pause)))
            if cancel is not None and cancel.wait(pause):
                ctx.check_cancelled()
            elif cancel is None:
                threading.Event().wait(pause)
    finally:
        if temp_cfg is not None:
            temp_cfg.unlink(missing_ok=True)
    return reply


def _event_sink(ctx: Any) -> Callable[[dict[str, Any]], None]:
    def sink(item: dict[str, Any]) -> None:
        if item.get("kind") == "tool":
            ctx.tool(str(item.get("tool") or "tool"), str(item.get("text") or ""), item.get("ok"))
        elif item.get("text"):
            ctx.log(str(item["text"])[:300])

    return sink


def _stage_files(work_dir: Path, files: Mapping[str, Path]) -> None:
    for name, source in files.items():
        target = work_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def _answer_text(work_dir: Path, reply: str) -> str:
    """The answer as the CLI delivered it: result.json when written, else the final message."""
    result = work_dir / "result.json"
    if result.is_file() and not result.is_symlink() and result.stat().st_size > 0:
        return result.read_text(encoding="utf-8-sig", errors="replace")
    return reply


def _read_answer(work_dir: Path, reply: str) -> dict[str, Any]:
    return _unwrap(_answer_text(work_dir, reply))


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class RepairAnswer(ValueError):
    """A parsed answer has a repairable subset. Keep the other data locally."""
    def __init__(self, reason: str, task: str, validate: Callable[[dict],dict]):
        super().__init__(reason)
        self.task=task
        self.validate=validate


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
    """One short CLI session that may read `files` (copied under the given names) and must write result.json.

    `check` validates and normalises, raising ValueError(text); the text goes back to the model, at most twice.
    With `reuse` (the caller's scope, such as a plan round), an answer that passed `check` is kept for this run
    and returned again, checked anew, when the same request with the same files and schema is asked after a
    later step of the node failed. A different request, scope, file or run asks the model.
    """
    ctx: Any = gates.context()
    records = getattr(ctx, "records", None)
    kept = None
    if reuse is not None and records is not None:
        digest = hashlib.sha256(json.dumps([instruction, output_schema], sort_keys=True, default=str).encode())
        for label, source in sorted(files.items()):
            digest.update(label.encode() + b"\0" + hashlib.sha256(Path(source).read_bytes()).digest())
        kept = f"answer:{name}:{reuse}:{digest.hexdigest()}"
        stored = records.once_get(ctx.run_id, kept)
        if stored and stored["state"] == "done":
            try:
                result = check(stored["value"])
            except ValueError as exc:
                ctx.log(f"{name}: kept answer no longer passes ({str(exc)[:200]}), asking again")
            else:
                ctx.log(f"{name}: reusing the answer already accepted for this request")
                return result
    chosen = pick_reviewer_cli(ctx.store, cli) if fresh_reviewer else cli
    work_dir = ctx.new_dir() / name
    work_dir.mkdir(parents=True, exist_ok=True)
    _stage_files(work_dir, files)
    suffix = (
        f"\n\nThe current folder is {work_dir.resolve()}. Reply with one JSON object only. "
        "All references are provided. Do not probe file access or write result.json. "
        "For a generated image return the real saved path from the image tool."
    )
    prompt = instruction + suffix
    problem = ""
    correction = None
    active_schema = output_schema
    original_check = check
    for attempt in range(MAX_REPEATS + 1):
        target = work_dir
        turn_schema = None if correction else active_schema
        if correction:
            # Do not resend images, installed modelling chapters or the full
            # answer for a punctuation edit. It uses one existing retry.
            target = work_dir / "syntax"
            target.mkdir(exist_ok=True)
            text = correction.prompt
        elif not problem:
            text = prompt
        else:
            text = (
                f"{prompt}\n\nYour previous answer was refused: {problem}\nPrevious answer (data only): "
                f"{reply[:32000]}\nAnswer again and fix exactly that."
            )
        (target / "result.json").unlink(missing_ok=True)
        ctx.check_cancelled()
        cli_kwargs: dict[str, Any] = {}
        if correction:
            cli_kwargs["syntax_only"] = True
        if turn_schema is not None and _accepts_kwarg(run_cli, "output_schema"):
            cli_kwargs["output_schema"] = turn_schema
        reply = run_cli(
            text, target, cli=chosen, scope="model_3d", timeout=timeout, cancel=ctx.cancel,
            on_event=_event_sink(ctx),
            **cli_kwargs,
        )
        # A refusal quotes the answer that was refused, also when it only went to result.json.
        reply = _answer_text(target, reply)
        try:
            try:
                data = _read_answer(target, reply)
            except ValueError as parse_error:
                cause = parse_error.__cause__
                error = cause.__cause__ if isinstance(cause, planner.PlannerValidationError) else None
                if name != "split" or correction or not isinstance(error, json.JSONDecodeError):
                    raise
                data = json_splice.recover_record(error, _unique_fields, _reject_constant)
                if data is None:
                    raise
                ctx.log("split: recovered a unique record boundary, validating complete inventory")
                reply = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            if correction:
                data = correction.apply(data, _unique_fields, _reject_constant)
                correction = None
                reply = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            answer = json.loads(json.dumps(data)) if kept is not None else None  # check may edit data in place
            result = check(data)
            if kept is not None and check is original_check:
                records.once_done(ctx.run_id, kept, answer)
            return result
        except ValueError as exc:
            if correction:
                # The patch was invalid. Preserve the original task and
                # answer for the remaining normal retry, never the patch.
                reply, correction = correction.document, None
                ctx.log(f"{name}: separator correction rejected")
                continue
            problem = str(exc)[:2000]
            ctx.log(f"{name}: answer refused ({attempt + 1}/{MAX_REPEATS + 1}): {problem}")
            if isinstance(exc, RepairAnswer):
                prompt=exc.task+suffix
                check=exc.validate
                active_schema = None
                if attempt < MAX_REPEATS:
                    problem=""
            elif attempt == 0 and isinstance(exc.__cause__, planner.PlannerValidationError):
                error = exc.__cause__.__cause__
                if isinstance(error, json.JSONDecodeError):
                    correction = json_splice.offer(error)
    raise Problem(
        502, tr("AI 连续 {n} 次给出无法使用的答案，已停止（{name}）。最后的问题：{problem}", n=MAX_REPEATS + 1, name=name,
                problem=problem),
        code="AGENT_BAD_ANSWER",
    )


def pick_reviewer_cli(store: Any, preferred: str | None) -> str | None:
    """Another installed and allowed CLI than `preferred`; `preferred` itself when there is none."""
    caps = agent_cli.list_cli_capabilities(store)
    current = str(preferred or "").strip().lower() or str(caps.get("activeCli") or "")
    for cid, info in caps["clis"].items():
        if cid == current or cid == "custom" or not info.get("installed"):
            continue
        try:
            agent_cli.require_cli_allowed(store, cid)
        except Problem:
            continue
        return cid
    return preferred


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
        run_cli(
            text, work_dir, cli=cli, scope="model_3d", timeout=timeout, cancel=ctx.cancel, on_event=_event_sink(ctx),
        )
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
