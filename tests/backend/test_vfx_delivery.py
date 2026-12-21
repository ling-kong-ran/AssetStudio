"""MCP planning of effects compiles to GLB. Finished presets are cloud presets (test_vfx_library_delivery.py)."""
import asyncio
import json

from core_daemon import vfx_export
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store

PROMPTS = ("橙色篝火", "爆炸", "蓝色六角护盾，循环", "紫色闪电，第12帧命中，持续1秒", "冰刺，第14帧生效，持续2秒")


def test_mcp_offline_plans_compile(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    server = create_compact_mcp(Store(tmp_path))

    async def run():
        async def request(prompt):
            response = await server.call_tool("vfx", {"action":"plan","prompt":prompt})
            return response[1] if isinstance(response,tuple) else json.loads(response[0].text)

        for prompt in PROMPTS:
            reply = await request(prompt)
            assert reply["ok"], reply
            plan = reply["data"]["plan"]
            for field in ("name","kind","color","category","tags"):
                assert plan[field]
            vfx_export.build_item(vfx_export.Gltf([plan]),plan)
        assert not (await request("不包含任何可识别类型的描述"))["ok"]
    asyncio.run(run())
