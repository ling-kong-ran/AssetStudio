"""What one call to an AI carries, written down so that it is the same on every computer, and the comparison with the file kept for it.

A record says everything that decides how good an answer can be: the program's options, model, tools, skills and files, or the
address, headers and body of a request, and how long it may take. Left out or replaced: folders, ports, keys, ids, pictures and
the text of the skills (`<chapter file>` stands for its lines), so that editing a skill changes no record.

To record a case anew:  RECORD_AI_CALLS=1 .venv/bin/python -m pytest tests/backend/ai/test_ai_call_records.py -k "<case>"
and read the difference in git before committing it: it is what changes for the person.
"""
from __future__ import annotations

import base64
import difflib
import email
import email.policy
import io
import json
import os
import re
import tempfile
from typing import Any
from urllib.parse import quote

from PIL import Image
from places import HELPERS, ROOT

SKILLS = ROOT / "core_daemon/presets/bundled/skill"
RECORDS = HELPERS / "fixtures/ai_calls"
RECORDING = bool(os.environ.get("RECORD_AI_CALLS"))

# What the app itself runs with in these tests. A record tells which of them a program does not get.
AROUND = {
    **{f"{vendor}_API_KEY": f"key-of-{vendor.lower()}" for vendor in (
        "OPENAI", "ANTHROPIC", "GEMINI", "GOOGLE", "DEEPSEEK", "OPENROUTER", "TRIPO", "MESHY", "DASHSCOPE", "MOONSHOT", "ZHIPU")},
    "PWD": "/elsewhere", "INIT_CWD": "/elsewhere", "AGY_WORKSPACE": "/elsewhere", "AGY_PROJECT_ROOT": "/elsewhere",
    "CODEX_THREAD_ID": "outer", "CODEX_INTERNAL_ORIGINATOR_OVERRIDE": "outer", "ASSET_STUDIO_DATA_DIR": "/elsewhere", "SOMETHING_ELSE": "1",
}
_NOT_SAID = {"host", "accept", "accept-encoding", "connection", "user-agent", "content-length", "mcp-session-id", "mcp-protocol-version"}


def surroundings(monkeypatch) -> None:
    for name, value in AROUND.items():
        monkeypatch.setenv(name, value)


def _skill_lines() -> dict[str, frozenset[str]]:
    found: dict[str, set[str]] = {}
    for path in sorted(SKILLS.glob("*/*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                found.setdefault(line.rstrip(), set()).add(f"{path.parent.name}/{path.name}")
    return {line: frozenset(files) for line, files in found.items()}


_LINES = _skill_lines()


def _without_skills(lines: list[str]) -> list[str]:
    """Lines that stand in a file of a skill become the name of that file, once for lines that follow each other."""
    out: list[str] = []
    files: frozenset[str] = frozenset()

    def close() -> None:
        nonlocal files
        if files:
            out.append(f"<{' or '.join(sorted(files))}>")
        files = frozenset()

    for line in lines:
        known = _LINES.get(line.rstrip(), frozenset())
        if files and (not line.strip() or known & files):
            files = files & known or files
            continue
        close()
        if known and len(line) > 12:
            files = known
        else:
            out.append(line)
    close()
    return out


def _picture(data: bytes) -> str | None:
    try:
        with Image.open(io.BytesIO(data)) as shown:
            return f"<picture {shown.width}x{shown.height}>"
    except (OSError, ValueError):
        return None


class Text(list):
    """The lines of a longer text."""


class Plain:
    """`plain(value)` is `value` without what differs from one computer or one start to the next."""

    def __init__(self, names: dict[str, str]):
        spelled: dict[str, str] = {}
        for value, name in names.items():
            for form in {value, os.path.realpath(value) if value.startswith("/") else value}:
                spelled[form] = spelled[quote(form, safe="")] = name
        self._names = sorted(spelled.items(), key=lambda item: -len(item[0]))

    def _words(self, text: str) -> str:
        for value, name in self._names:
            text = text.replace(value, name)
        text = re.sub(r"\b(runKey|project)=[^&\"\s]+", r"\1=<\1>", text)
        text = re.sub(r"turn_[0-9a-f]{8,24}", "<turn>", text)
        text = re.sub(r"\bam_[0-9a-f]{12}\b", "<task>", text)
        text = re.sub(r"\bsa_[0-9a-f]{20}\b", "<job>", text)
        text = re.sub(r"\bPID \d+", "PID <number>", text)
        text = re.sub(re.escape(tempfile.gettempdir()) + r"[\\/]\w+[\\/]", "<temporary folder>/", text)
        text = re.sub(r"(?<=>)(?:\\[\w.-]+)+", lambda path: path[0].replace("\\", "/"), text)  # behind a folder: Windows writes it this way
        text = re.sub(r"^(可用内置.*) \(\d+\)：.*", r"\1", text)  # the presets there are
        text = re.sub(r"claude_skills_[0-9a-f]{16}", "claude_skills_<hash>", text)
        return re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "<uuid>", text)

    def __call__(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {self._words(k): "<number>" if k == "pid" or k.endswith("At") and isinstance(v, float) else self(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self(v) for v in value]
        if not isinstance(value, str):
            return value
        if value[:1] in "{[" and value[1:2]:
            try:
                return self(json.loads(value))
            except ValueError:
                pass
        if value.startswith("data:") and ";base64," in value:
            head, _, data = value.partition(";base64,")
            return f"{head} {self._data(data)}"
        if len(value) > 60 and re.fullmatch(r"[A-Za-z0-9+/]+=*", value):
            return self._data(value)
        lines = value.split("\n")
        return self._words(value) if len(lines) == 1 else Text(self._words(line) for line in _without_skills(lines))

    def _data(self, text: str) -> str:
        data = base64.b64decode(text)
        return _picture(data) or f"<{len(data)} bytes>"


def _same(name: str, chapters: dict[str, bytes]) -> bool:
    return chapters == {path.name: path.read_bytes() for path in (SKILLS / name).glob("*.md")}


def _folder(files: dict[str, str], plain: Plain) -> dict[str, Any]:
    """The files of a folder; skills by name, all of them as "<all>"."""
    out, skills = {}, {}
    for path, data in files.items():
        place, _, rest = path.partition("skills/")
        if rest.count("/") == 1:
            skills.setdefault(f"{place}skills", {}).setdefault(rest.split("/")[0], {})[rest.split("/")[1]] = base64.b64decode(data)
        else:
            raw = base64.b64decode(data)
            out[path] = _picture(raw) or plain(raw.decode("utf-8", "replace"))
    there = {folder.name for folder in SKILLS.iterdir() if (folder / "SKILL.md").is_file()}
    for place, found in skills.items():
        whole = [name if _same(name, chapters) else f"{name} (changed)" for name, chapters in found.items()]
        out[place] = "<all>" if set(whole) == there else sorted(whole)
    return dict(sorted(out.items()))


def _temporary(command: list[Any]) -> list[Any]:
    """Antigravity is kept out of the temporary folders, except the one the test itself works in."""
    for word in command:
        rules = (word.get("permissions") or {}).get("deny") if isinstance(word, dict) else None
        if rules:
            kept = [rule for rule in rules if not re.fullmatch(r"(read|write)_file\(/.+\)", rule)]
            word["permissions"]["deny"] = kept + (["read_file and write_file (<temporary folders>)"] if len(kept) < len(rules) else [])
    return command


def of_program(call: Any, plain: Plain, *, limit: float | None = None) -> dict[str, Any]:
    env = call.env
    given = {name: value for name, value in env.items()
             if os.environ.get(name) != value and name not in ("LC_CTYPE", "__CF_USER_TEXT_ENCODING")}
    for name in {"NO_PROXY", "no_proxy"} & given.keys():
        given[name] = given[name].removeprefix("*,")  # of the stand-ins (`local_only`); the rest is what the app adds
    return {
        "command": _temporary(plain(call.argv)),
        **({"input": plain(call.stdin)} if call.stdin else {}),
        "environment": dict(sorted(plain(given).items())),
        "withheld": sorted(name for name in AROUND if name not in env),
        "files": _folder(call.files, plain),
        **({"plugin": _folder(call.plugins[0], plain)} if call.plugins else {}),
        **({"limit": int(limit) if limit == int(limit) else limit} if limit is not None else {}),
    }


def in_short(record: dict[str, Any]) -> dict[str, Any]:
    """The part of a record that a caller of an engine decides: without its own words, and without what the engine always adds."""
    def short(value: Any) -> Any:
        if isinstance(value, dict):
            return {name: short(each) for name, each in value.items()}
        if isinstance(value, Text):
            return "<text>"
        if isinstance(value, list):
            return [short(each) for each in value]
        return "<text>" if isinstance(value, str) and len(value) > 200 else value

    return {name: short(value) for name, value in record.items() if name not in ("environment", "withheld", "headers")}


def _form(call: Any, plain: Plain) -> list[Any]:
    kind = {k.lower(): v for k, v in call.headers.items()}["content-type"]
    message = email.message_from_bytes(f"Content-Type: {kind}\r\n\r\n".encode() + call.raw.encode("latin-1"), policy=email.policy.HTTP)
    fields = []
    for part in message.iter_parts():
        data = part.get_payload(decode=True)
        name = part.get_param("name", header="content-disposition")
        fields.append([name, part.get_filename() or "", _picture(data) or plain(data.decode())])
    return fields


def of_request(call: Any, plain: Plain, *, limit: dict[str, float] | None = None) -> dict[str, Any]:
    headers = {name.lower(): value for name, value in call.headers.items() if name.lower() not in _NOT_SAID}
    if headers.get("content-type", "").startswith("multipart/form-data"):
        headers["content-type"], body = "multipart/form-data", _form(call, plain)
    else:
        body = plain(call.about.get("body"))
        if isinstance(body, dict) and "jsonrpc" in body:
            del body["id"]  # its number in the conversation with the server
        if isinstance(body, dict) and isinstance(body.get("tools"), list):
            body["tools"] = _tools(body["tools"])
    return {"method": call.method, "address": plain(call.path), "headers": dict(sorted(plain(headers).items())),
            **({"body": body} if body else {}), **({"limit": limit} if limit else {})}


def _tools(tools: list[Any]) -> list[Any]:
    """The tools by name, after one that is written out: all of them have the same form."""
    first, names = tools[0], []
    for tool in first["functionDeclarations"] if "functionDeclarations" in first else tools:
        names.append((tool.get("function") or tool)["name"])
    shown = {**first, "functionDeclarations": first["functionDeclarations"][:1]} if "functionDeclarations" in first else first
    return [shown, "all: " + ", ".join(names)]


def compare(case: str, record: dict[str, Any]) -> None:
    """By value: 60 and 60.0 seconds are the same limit. A record is written anew only when it says something else."""
    path = RECORDS / f"{case}.json"
    text = json.dumps(record, ensure_ascii=False, indent=1) + "\n"
    kept = path.read_text(encoding="utf-8") if path.is_file() else "null"
    if json.loads(text) == json.loads(kept):
        return
    if RECORDING:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return
    difference = "\n".join(difflib.unified_diff(kept.splitlines(), text.splitlines(), "recorded", "now", lineterm="", n=2))
    raise AssertionError(f"What this call carries has changed (ai_records.py says how to record it anew):\n{difference[:6000]}")
