"""An agent program for the two invented websites (server.mjs). The daemon starts it like Claude Code: the same arguments, the same
output, and the tool `provider_browser` over MCP. It acts by what the views show, with a script for each site in place of a model.

    agent.py <folder> <arguments of the program>

What it is told and what it does goes into <folder>/agent.jsonl. A file <folder>/linger makes it stop right after it has started a
generation, so that a test can kill it there. With <folder>/stay it does not exit after its last word.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

FOLDER, ARGUMENTS = Path(sys.argv[1]), sys.argv[2:]
TOOL = "provider_browser"
MOVED = ("PAGE_CHANGED", "STALE_VIEW")  # nothing was done, and there is a new view to decide from


def note(**what: Any) -> None:
    with (FOLDER / "agent.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps({"pid": os.getpid(), **what}, ensure_ascii=False) + "\n")


def say(kind: str, **event: Any) -> None:
    print(json.dumps({"type": kind, **event}, ensure_ascii=False), flush=True)


def after(name: str) -> str:
    return ARGUMENTS[ARGUMENTS.index(name) + 1]


class Page:
    """The page as the last answer showed it."""

    def __init__(self, session: ClientSession):
        self.session, self.view = session, {}

    async def call(self, action: str, **fields: Any) -> dict[str, Any]:
        say("assistant", message={"content": [{"type": "tool_use", "name": f"mcp__assetstudio__{TOOL}", "input": {"action": action, **fields}}]})
        result = await self.session.call_tool(TOOL, {"action": action, **fields})
        answer = json.loads(result.content[0].text)
        data = answer.get("data") or {}
        note(action=action, fields=fields, ok=answer["ok"], code=answer["ok"] or answer["error"]["code"],
             picture=[item.mimeType for item in result.content[1:]], url=data.get("url"))
        if "view" in data:
            self.view = data
        return answer

    async def must(self, action: str, **fields: Any) -> dict[str, Any]:
        answer = await self.call(action, **fields)
        assert answer["ok"], answer
        return answer["data"]

    def all(self, role: str, name: str) -> list[int]:
        """The numbers of the elements in this view that are called so."""
        return [row["n"] for row in self.view["elements"] if row["role"] == role and re.search(name, row["name"])]

    async def use(self, action: str, role: str, name: str, which: int = 0, **fields: Any) -> None:
        for _ in range(8):
            found = self.all(role, name)
            assert len(found) > which, (role, name, self.view["elements"], self.view["text"])
            answer = await self.call(action, view=self.view["view"], element=found[which], **fields)
            if answer["ok"]:
                return
            assert answer["error"]["code"] in MOVED, answer
        raise AssertionError(f"the page never stood still: {role} {name}")

    async def until(self, there: Any) -> None:
        for _ in range(40):
            if there():
                return
            await self.must("wait", seconds=2)
        raise AssertionError(f"waited for too long: {self.view['text']}")

    async def download(self) -> str:
        await self.until(lambda: self.view["filed"])
        return self.view["filed"][-1]["assetId"]


def started() -> None:
    linger = FOLDER / "linger"
    note(started=True, lingers=linger.exists())
    if linger.exists():
        linger.unlink()
        time.sleep(600)


async def kiln(page: Page, task: dict[str, Any]) -> tuple[str, str]:
    """A drop area, a question before it starts, icons without a name, and a menu under the mouse."""
    if task["file"]:
        await page.use("upload", "generic", "^Drop a picture")
    await page.use("type", "textbox", "^Tell us", text=task["description"])
    await page.use("click", "radio", "^Glazed$")
    await page.use("click", "button", "^Fire it$")
    await page.use("click", "button", "^Go ahead$")
    started()
    await page.until(lambda: len(page.all("generic", "^$")) >= 3)
    await page.use("hover", "generic", "^$", which=2)
    await page.use("click", "generic", "^GLB$")
    return await page.download(), "glazed piece, 20 clay"


async def garden(page: Page, task: dict[str, Any]) -> tuple[str, str]:
    """A hidden file field, a list of the system, and a table of all works, with a button for each that is finished."""
    def mine() -> int:
        """Which of the finished works in the table is called like this task, -1 when none is."""
        done = re.findall(r"(\S+) ✓ 保存", page.view["text"])
        return done.index(task["description"]) if task["description"] in done else -1

    there = any(session["kind"] == "broke_off" for session in task["earlier"]) and task["description"] in page.view["text"]
    if not there:
        if task["file"]:
            await page.use("upload", "file", "^画像を選ぶ$")
        await page.use("type", "textbox", "^説明$", text=task["description"])
    await page.use("click", "option", "^GLB$")
    if not there:
        await page.use("click", "button", "^作る")
        started()
    await page.until(lambda: mine() >= 0)
    await page.use("click", "button", "^保存$", which=mine())
    return await page.download(), "一覧にあった作品です" if there else "GLB、20 枚"


async def work() -> None:
    server = json.loads(Path(after("--mcp-config")).read_text(encoding="utf-8"))["mcpServers"]["assetstudio"]
    async with streamablehttp_client(server["url"], headers=server["headers"]) as (reader, writer, _):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            note(tools=[tool.name for tool in (await session.list_tools()).tools], builtin=after("--tools"),
                 resources=len((await session.list_resources()).resources), instruction=after("-p"))
            page = Page(session)
            task = await page.must("task")
            note(task=task)
            await page.must("look")
            if page.all("button", "^(Come in|入る)$"):
                await page.must("finish", outcome="needs_person", what="sign_in", reason="The page asks for a sign-in.")
                return
            asset_id, reason = await {"Kiln Yard": kiln, "土の庭": garden}[page.view["title"]](page, task)
            await page.must("finish", outcome="model", asset_id=asset_id, reason=reason)


def judge(prompt: str) -> None:
    """The short question of the sign-in check: JSON about the page in the prompt, without any tool."""
    shown = json.loads(prompt[prompt.index('{"url"'):])
    signed_in = not any(row["name"] in ("Come in", "入る") for row in shown["elements"])
    note(judged=shown["url"], signedIn=signed_in)
    say("result", subtype="success", is_error=False, result=json.dumps({"signedIn": signed_in}))


if __name__ == "__main__":
    if "--mcp-config" in ARGUMENTS:
        asyncio.run(work())
        say("result", subtype="success", is_error=False, result="Done.")
        if (FOLDER / "stay").exists():
            time.sleep(600)
    else:
        judge(sys.stdin.read())
