"""Run one model_3d request from a JSON file against the working tree's MCP server."""

import argparse
import asyncio
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import TextIO

from mcp import ClientSession, McpError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import CallToolResult

ROOT = Path(__file__).resolve().parents[1]


def save_result(output: Path, result: dict) -> None:
    """Publish a complete snapshot, even when another process is reading it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, ensure_ascii=False, indent=2)
        for attempt in range(6):
            try:
                temporary.replace(output)
                return
            except PermissionError:
                # Windows readers may briefly hold a handle without delete sharing.
                if attempt == 5:
                    raise
                time.sleep(0.1)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def tool_result(reply: CallToolResult) -> dict:
    if reply.structuredContent is not None:
        return reply.structuredContent
    if reply.content and reply.content[0].type == "text":
        try:
            value = json.loads(reply.content[0].text)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    # Protocol errors can be plain text without a model_3d envelope.
    return reply.model_dump(mode="json", exclude_none=True)


async def execute(
    session: ClientSession, request: dict, output: Path, interval: float
) -> int:
    action = request["action"]
    args = request
    while True:
        reply = await session.call_tool("model_3d", args)
        result = tool_result(reply)
        save_result(output, result)
        if reply.isError or result.get("ok") is False:
            print(f"{action} error", flush=True)
            return 1
        if action != "component_views":
            print(f"{action} ok", flush=True)
            return 0
        data = result["data"]
        stage = data["stage"]
        print(
            f"{action} {stage} {data['id']} {data.get('activeComponent') or ''}".rstrip(),
            flush=True,
        )
        if stage != "generating":
            return 0

        # Replaying components or remove would submit a new revision.
        args = {"action": action, "job_id": data["id"]}
        if "detail" in request:
            args["detail"] = request["detail"]
        if task_id := (request.get("params") or {}).get("task_id"):
            args["params"] = {"task_id": task_id}
        await asyncio.sleep(interval)


async def run(
    data_dir: Path, request: dict, output: Path, interval: float, log: TextIO
) -> int:
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "core_daemon", "mcp", "--data-dir", str(data_dir.resolve())],
        cwd=ROOT,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    async with (
        stdio_client(server, errlog=log) as (reader, writer),
        ClientSession(reader, writer) as session,
    ):
        await session.initialize()
        return await execute(session, request, output, interval)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument(
        "--request", required=True, type=Path, help="JSON file of model_3d arguments"
    )
    parser.add_argument("--output", required=True, type=Path, help="Latest JSON result")
    parser.add_argument(
        "--interval", type=float, default=10, help="Polling interval in seconds"
    )
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a positive number of seconds")
    try:
        request = json.loads(args.request.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not isinstance(request, dict) or not isinstance(request.get("action"), str):
        parser.error("--request must contain a JSON object with an action")
    try:
        with open(os.devnull, "w", encoding="utf-8") as log:
            return asyncio.run(
                run(args.data_dir, request, args.output, args.interval, log)
            )
    except (ExceptionGroup, McpError, OSError, ValueError, RuntimeError) as exc:
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        print(f"MCP error: {str(exc)[:300]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
