"""Reads what an agent program prints: what it is doing, its last word, what it used up, and why it failed."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from .. import live_turns
from ..i18n import tr


# What Antigravity says of a step.
_FAILED = frozenset({"ERROR", "FAILED", "CANCELLED"})
_ENDED = _FAILED | {"DONE", "COMPLETED"}
_HICCUP = re.compile(
    r"bad gateway|service unavailable|gateway time-?out|too many requests|rate.?limit|overloaded|"
    r"temporarily unavailable|econnreset|connection reset|eligibility check failed|\b(?:429|502|503|504)\b",
    re.IGNORECASE,
)


def _compact_tool_args(args_obj: Any) -> str:
    if isinstance(args_obj, dict):
        parts: list[str] = []
        for k in ("action", "name", "asset_id", "assetId", "job_id", "command", "CommandLine", "path", "Path", "TargetFile", "toolName"):
            val = args_obj.get(k)
            if isinstance(val, (str, int, float)) and str(val).strip():
                text = str(val).strip()
                if k in ("path", "Path", "TargetFile") and ("/" in text or "\\" in text):
                    text = Path(text).name or text
                parts.append(f"{k}={text[:48]}")
        if parts:
            return " · ".join(parts[:3])
    elif isinstance(args_obj, str) and args_obj.strip():
        return args_obj.strip()[:80]
    return ""


def parse_stream_line(raw_line: str) -> list[dict[str, Any]]:
    """Parse one stdout line from any Agent CLI into structured live conversation events."""
    clean = live_turns.ANSI.sub("", str(raw_line or "")).strip()
    if not clean:
        return []
    if not clean.startswith("{"):
        return [{"kind": "log", "text": clean}]
    try:
        ev = json.loads(clean)
    except Exception:
        return [{"kind": "log", "text": clean}]
    if not isinstance(ev, dict):
        return []

    out: list[dict[str, Any]] = []
    ev_name = ev.get("event")
    if isinstance(ev_name, str):
        ev_low = ev_name.lower()
        if ev_low == "init":
            return [{"kind": "status", "text": tr("会话已初始化，Agent 开始分析任务…")}]
        if ev_low == "step_update":
            su = ev.get("step_update")
            if not isinstance(su, dict):
                return []
            stype = str(su.get("step_type") or "").lower()
            state = str(su.get("state") or "").upper()
            thought_delta = su.get("thought_delta") or su.get("thinking_delta")
            if isinstance(thought_delta, str) and thought_delta:
                out.append({"kind": "thought", "text": thought_delta, "append": True})
            text_delta = su.get("text_delta") or su.get("delta")
            if isinstance(text_delta, str) and text_delta:
                out.append({"kind": "message", "text": text_delta, "append": True})
            if stype == "tool":
                tinfo = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                tname = str(su.get("tool_name") or tinfo.get("name") or "tool")
                # Skip duplicate MCP wrapper events when mcp_compact already streams richer tool·action rows
                if tname == "call_mcp_tool":
                    return out
                params = tinfo.get("parameters") or tinfo.get("arguments") or su.get("parameters")
                arg_hint = _compact_tool_args(params)
                is_done = state in _ENDED
                ok_val = None if not is_done else state not in _FAILED
                dur = su.get("duration_seconds")
                measured = is_done and type(dur) in (int, float) and 0 <= dur <= sys.float_info.max
                dur_str = f" · {float(dur):.1f}s" if measured else ""
                label = f"{tname}" + (f" ({arg_hint})" if arg_hint else "") + (dur_str if is_done else " …")
                out.append({"kind": "tool", "tool": f"cli:{tname}", "ok": ok_val, "text": label,
                            **({"seconds": dur} if measured else {})})
            elif stype == "error" or state in ("ERROR", "FAILED"):
                err_txt = su.get("error") or su.get("message")
                if isinstance(err_txt, str) and err_txt.strip():
                    out.append({"kind": "error", "text": err_txt.strip()})
            return out
        if ev_low == "result":
            res_obj = ev.get("result")
            if isinstance(res_obj, dict) and res_obj.get("status") == "ERROR":
                out.append({"kind": "error", "text": str(res_obj.get("error") or "agent error")})
            else:
                txt = (
                    res_obj.get("response") if isinstance(res_obj, dict) else None
                ) or ev.get("response") or (res_obj if isinstance(res_obj, str) else None)
                if isinstance(txt, str) and txt.strip():
                    out.append({"kind": "message", "text": txt.strip()})
            return out
        if ev_low == "error":
            err_val = ev.get("error") or ev.get("message")
            msg = str(err_val.get("message") or err_val) if isinstance(err_val, dict) else str(err_val or "agent error")
            return [{"kind": "error", "text": msg}]
        if ev_low in ("tool_call", "tool_use", "tool_start", "tool_result", "tool_end"):
            tname = str(ev.get("tool") or ev.get("name") or ev.get("tool_name") or "mcp")
            arg_hint = _compact_tool_args(ev.get("arguments") or ev.get("args") or ev.get("input"))
            is_end = ev_low in ("tool_result", "tool_end") or ("ok" in ev)
            ok_val = (ev.get("ok", True) is not False) if is_end else None
            label = f"{tname}" + (f" ({arg_hint})" if arg_hint else "") + ("" if is_end else " …")
            return [{"kind": "tool", "tool": tname, "ok": ok_val, "text": label}]
        if ev_low in ("thought", "thinking", "reasoning", "thought_delta", "thinking_delta"):
            txt = ev.get("delta") or ev.get("text") or ev.get("content") or ""
            if isinstance(txt, str) and txt.strip():
                return [{"kind": "thought", "text": txt, "append": "delta" in ev_low}]
            return []
        if ev_low in ("assistant", "message", "text", "text_delta", "content_delta", "response_delta", "delta"):
            txt = ev.get("delta") or ev.get("text") or ev.get("content") or ev.get("response")
            if txt is None and isinstance(ev.get("message"), dict):
                txt = ev["message"].get("content") or ev["message"].get("text")
            if isinstance(txt, str) and txt:
                return [{"kind": "message", "text": txt, "append": "delta" in ev_low}]
            return []
        # Status / progress / unknown event with readable text
        txt = ev.get("message") or ev.get("status") or ev.get("text") or ev.get("summary")
        if isinstance(txt, str) and txt.strip():
            return [{"kind": "status", "text": txt.strip()}]
        return []

    ev_type = ev.get("type")
    if isinstance(ev_type, str):
        if ev_type == "assistant":
            msg = ev.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                for block in msg["content"]:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "thinking" and isinstance(block.get("thinking"), str) and block["thinking"].strip():
                        out.append({"kind": "thought", "text": block["thinking"].strip()})
                    elif btype == "text" and isinstance(block.get("text"), str) and block["text"].strip():
                        out.append({"kind": "message", "text": block["text"].strip()})
                    elif btype == "tool_use":
                        tname = str(block.get("name") or "tool")
                        arg_hint = _compact_tool_args(block.get("input"))
                        out.append({
                            "kind": "tool",
                            "tool": tname,
                            "ok": None,
                            "text": f"{tname}" + (f" ({arg_hint})" if arg_hint else "") + " …",
                        })
            return out
        if ev_type == "user":
            msg = ev.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                for block in msg["content"]:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        tname = str(block.get("name") or block.get("tool_use_id") or "tool")
                        is_err = bool(block.get("is_error"))
                        out.append({"kind": "tool", "tool": tname, "ok": not is_err, "text": tname})
            return out
        if ev_type == "result":
            res = ev.get("result")
            if ev.get("is_error"):
                return [{"kind": "error", "text": str(res or ev.get("error") or "agent error")}]
            if isinstance(res, str) and res.strip():
                return [{"kind": "message", "text": res.strip()}]
            return []
        if ev_type in ("error", "turn.failed"):
            failure = ev.get("message") or ev.get("error")
            return [{"kind": "error", "text": str((failure.get("message") if isinstance(failure, dict) else failure) or "agent error")}]
        if ev_type in ("item.started", "item.updated", "item.completed"):
            item = ev.get("item")
            if isinstance(item, dict):
                itype = str(item.get("type") or "")
                if itype == "reasoning" and isinstance(item.get("text"), str) and item["text"].strip():
                    return [{"kind": "thought", "text": item["text"].strip()}]
                if itype in ("agent_message", "message") and isinstance(item.get("text"), str) and item["text"].strip():
                    return [{"kind": "message", "text": item["text"].strip()}]
                if "tool" in itype or "mcp" in itype or itype == "command_execution":
                    tname = str(item.get("tool") or item.get("name") or item.get("command") or itype)
                    done = ev_type == "item.completed"
                    ok_val = (item.get("status") != "failed") if done else None
                    return [{"kind": "tool", "tool": tname, "ok": ok_val, "text": tname + ("" if done else " …")}]
            return []
        if ev_type == "system" and ev.get("subtype") == "init":
            model_name = ev.get("model") or ""
            return [{"kind": "status", "text": f"CLI ready{f' ({model_name})' if model_name else ''}"}]
        return []

    return []


def extract_output_text(stdout_text: str) -> tuple[str, list[dict[str, Any]], str | None]:
    """Extract `(final_text, tool_logs, error)` from stream-json, JSON, or plain text CLI output.

    `error` is what the turn ended with. The closing event decides: `result` of Claude Code and Antigravity,
    `turn.completed` or `turn.failed` of Codex. An error the CLI went on after, such as a reconnect, is none.
    """
    result_text: str | None = None
    stream_error: str | None = None
    assistant_chunks: list[str] = []
    tool_logs: list[dict[str, Any]] = []
    begun: dict[str, str] = {}  # tools that were started and have not reported back yet
    parsed_any_event = False

    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if not isinstance(ev, dict):
            continue

        # Antigravity stream-json format (`event`: result / error / assistant / tool_call)
        ev_name = ev.get("event")
        if isinstance(ev_name, str):
            parsed_any_event = True
            if ev_name == "result":
                res_obj = ev.get("result")
                failed = isinstance(res_obj, dict) and res_obj.get("status") == "ERROR"
                stream_error = str(res_obj.get("error") or stream_error or "agent error") if failed else None
                if isinstance(res_obj, dict) and isinstance(res_obj.get("response"), str) and res_obj["response"].strip():
                    result_text = res_obj["response"].strip()
                elif isinstance(ev.get("response"), str) and ev["response"].strip():
                    result_text = ev["response"].strip()
                elif isinstance(res_obj, str) and res_obj.strip():
                    result_text = res_obj.strip()
            elif ev_name == "error":
                err_val = ev.get("error") or ev.get("message")
                if isinstance(err_val, dict):
                    stream_error = str(err_val.get("message") or err_val)
                elif err_val:
                    stream_error = str(err_val)
            elif ev_name in ("tool_call", "tool_result"):
                stream_error = None
                tname = str(ev.get("tool") or ev.get("name") or "mcp")
                tool_logs.append({"tool": tname, "ok": ev.get("ok", True) is not False, "summary": tname})
            elif ev_name in ("step_update", "assistant", "message"):
                stream_error = None
                step = ev.get("step_update")
                if isinstance(step, dict) and str(step.get("step_type") or "").lower() == "tool":
                    info = step.get("tool_info") if isinstance(step.get("tool_info"), dict) else {}
                    tname, state = str(step.get("tool_name") or info.get("name") or "tool"), str(step.get("state") or "").upper()
                    if state in _ENDED:
                        begun.pop(tname, None)
                        tool_logs.append({"tool": tname, "ok": state not in _FAILED, "summary": tname})
                    else:
                        begun[tname] = tname
            continue

        # Claude Code & Codex JSONL formats (`type`: result / assistant / item.completed / turn.completed / turn.failed / error)
        ev_type = ev.get("type")
        if isinstance(ev_type, str):
            parsed_any_event = True
            if ev_type == "result":
                res = ev.get("result")
                if isinstance(res, str) and res.strip():
                    result_text = res.strip()
                # A turn that ran out of steps carries only a subtype such as `error_max_turns`.
                kind = str(ev.get("subtype") or "")
                failed = ev.get("is_error") or kind.startswith("error")
                listed = ev.get("errors") if isinstance(ev.get("errors"), list) else []
                stream_error = str(res or "; ".join(map(str, listed)) or ev.get("error") or kind or "agent error") if failed else None
            elif ev_type == "turn.completed":
                stream_error = None
            elif ev_type == "turn.failed":
                failure = ev.get("error")
                stream_error = str((failure.get("message") if isinstance(failure, dict) else failure) or stream_error or "agent error")
            elif ev_type == "error":
                stream_error = str(ev.get("message") or ev.get("error") or "agent error")
            elif ev_type == "assistant":
                stream_error = None
                msg = ev.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), list):
                    for block in msg["content"]:
                        if not isinstance(block, dict):
                            continue
                        if block.get("type") == "text" and isinstance(block.get("text"), str):
                            assistant_chunks.append(block["text"])
                        elif block.get("type") == "tool_use":
                            tname = str(block.get("name") or "tool")
                            tool_logs.append({"tool": tname, "ok": True, "summary": tname})
            elif ev_type in ("item.started", "item.completed"):
                stream_error = None
                item = ev.get("item")
                if isinstance(item, dict):
                    itype = str(item.get("type") or "")
                    if itype in ("agent_message", "message") and isinstance(item.get("text"), str) and ev_type == "item.completed":
                        assistant_chunks.append(item["text"])
                    elif itype in ("command_execution", "file_change") or "tool" in itype or "mcp" in itype:
                        tname, key = str(item.get("tool") or item.get("name") or itype), str(item.get("id") or itype)
                        if ev_type == "item.started":
                            begun[key] = tname
                        else:
                            begun.pop(key, None)
                            tool_logs.append({"tool": tname, "ok": item.get("status") != "failed", "summary": tname})

    tool_logs += [{"tool": tname, "ok": False, "summary": tname} for tname in begun.values()]
    if result_text:
        return result_text, tool_logs, stream_error
    if assistant_chunks:
        return "\n".join(c for c in assistant_chunks if c.strip()).strip(), tool_logs, stream_error
    if parsed_any_event:
        return "", tool_logs, stream_error
    return stdout_text.strip(), tool_logs, stream_error


def turn_failure(exit_code: int, stdout_text: str, stderr_text: str = "") -> str | None:
    """Why a CLI turn broke off, with the last thing the CLI said, or None for a turn that ran to its end.

    A turn that broke off has failed, whatever it said before: its text describes work it did not finish.
    """
    reply, _tools, error = extract_output_text(stdout_text)
    if exit_code == 0 and not error:
        return None
    reason = (error or stderr_text.strip()[-300:] or f"exit {exit_code}").strip()
    said, streaming = "", False
    for line in stdout_text.splitlines():
        for item in parse_stream_line(line):
            if item["kind"] == "log":
                said += "\n" + item["text"]
            elif item["kind"] == "message":
                said = said + item["text"] if streaming and item.get("append") else item["text"]
            streaming = item["kind"] == "message"
    last = (said or reply).strip()[-300:]
    return reason if not last or last in reason else f"{reason}\n{last}"


# How Claude Code, Codex and Antigravity (in two ways) write that they call one of our tools. Inside a text the quotes are escaped.
_CALLS_US = re.compile(r'"name":\s*"mcp__assetstudio__|"type":\s*"mcp_tool_call"|"call_mcp_tool"|"event":\s*"tool_call"')


def called_us(stdout_text: str) -> bool:
    """Whether the session used one of our tools. What a program does with its own stays in the folder of the session."""
    return bool(_CALLS_US.search(stdout_text))


def missing_catalogue_entry(failure: str, model: str) -> bool:
    """Exact Antigravity startup diagnostic for the model requested on the command line."""
    # The optional listing can be longer than turn_failure's user-facing tail.
    lines = failure.splitlines()
    return (bool(model) and bool(lines) and (len(lines) == 1 or lines[1] == "Available models:")
            and lines[0].startswith(f'invalid model selection (--model "{model}" --effort "')
            and lines[0].endswith(f'"): model {model} is not recognized as a known model or custom model in settings'))


def passes(failure: str) -> bool:
    """Whether what `turn_failure` found goes away by itself, because only the service of the program hiccuped."""
    return bool(_HICCUP.search(failure))


def extract_session_id(stdout_text: str) -> str | None:
    """Extract a native CLI conversation/session ID from stream-json output when available."""
    for raw_line in stdout_text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if not isinstance(ev, dict):
            continue
        for key in ("conversation_id", "conversationId", "session_id", "sessionId"):
            val = ev.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        res_obj = ev.get("result")
        if isinstance(res_obj, dict):
            for key in ("conversation_id", "conversationId", "session_id", "sessionId"):
                val = res_obj.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    return None


def tokens(stdout: str) -> int:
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
