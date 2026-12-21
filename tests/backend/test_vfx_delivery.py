"""MCP planning of effects compiles to GLB. Finished presets are cloud presets (test_vfx_library_delivery.py)."""
import asyncio
import json

from core_daemon import vfx_export
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store

EXPLICIT_PLANS = (
    {
        "title": "橙色篝火",
        "kind": "flame",
        "color": "#ff7a22",
        "category": "环境特效",
        "design": {"version": 1, "frames": 60, "radius": 2.0, "seed": 11, "loop": True},
        "parts": [
            {"shape": "flame", "layout": "center", "motion": "burn", "order": "all", "tone": "base",
             "count": 1, "size": 1.2, "spin": 0, "speed": 1, "opacity": 0.9},
        ],
    },
    {
        "title": "冲击波",
        "kind": "shockwave",
        "color": "#f5cb77",
        "category": "战斗特效",
        "design": {"version": 1, "frames": 45, "radius": 3.0, "seed": 19, "loop": False, "event": 10},
        "parts": [
            {"shape": "wave", "layout": "center", "motion": "wave", "order": "all", "tone": "light",
             "count": 1, "size": 1.8, "spin": 0, "speed": 1.4, "opacity": 0.95},
        ],
    },
    {
        "title": "蓝色六角护盾",
        "kind": "shield",
        "color": "#22aaff",
        "category": "战斗特效",
        "design": {"version": 1, "frames": 60, "radius": 2.2, "seed": 23, "loop": True},
        "parts": [
            {"shape": "cell", "layout": "radial", "motion": "pulse", "order": "all", "tone": "base",
             "count": 6, "size": 0.7, "spin": 0.4, "speed": 1, "opacity": 0.85},
        ],
    },
    {
        "title": "紫色闪电",
        "kind": "lightning",
        "color": "#a855f7",
        "category": "战斗特效",
        "design": {"version": 1, "frames": 30, "radius": 2.5, "seed": 31, "loop": False, "event": 12},
        "parts": [
            {"shape": "bolt", "layout": "center", "motion": "strike", "order": "all", "tone": "light",
             "count": 2, "size": 1.6, "spin": 0, "speed": 1, "opacity": 1.0},
        ],
    },
    {
        "title": "冰刺爆发",
        "kind": "frost",
        "color": "#66e0ff",
        "category": "战斗特效",
        "design": {"version": 1, "frames": 60, "radius": 2.0, "seed": 41, "loop": False, "event": 14},
        "parts": [
            {"shape": "shard", "layout": "radial", "motion": "burst", "order": "out", "tone": "base",
             "count": 5, "size": 0.9, "spin": 0, "speed": 1.2, "opacity": 0.9},
        ],
    },
)


def test_mcp_offline_plans_compile(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    server = create_compact_mcp(Store(tmp_path))

    async def run():
        async def request(args):
            response = await server.call_tool("vfx", args)
            return response[1] if isinstance(response, tuple) else json.loads(response[0].text)

        for spec in EXPLICIT_PLANS:
            reply = await request({"action": "plan", "params": spec})
            assert reply["ok"], reply
            plan = reply["data"]["plan"]
            for field in ("name", "kind", "color", "category", "graph"):
                assert plan[field]
            vfx_export.build_item(vfx_export.Gltf([plan]), plan)
        # Without an explicit structured plan, local/offline mode must refuse prose-only prompts.
        assert not (await request({"action": "plan", "prompt": "橙色篝火"}))["ok"]
        assert not (await request({"action": "plan", "prompt": "不包含任何可识别类型的描述"}))["ok"]
    asyncio.run(run())
