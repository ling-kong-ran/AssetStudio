"""Tests for M6: built-in assetstudio-modeling skills, task_get skill delivery, and MCP resources."""
from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path

from core_daemon import skill_store
from core_daemon.agent_skills import skills_root
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _skill_versions import install_version  # noqa: E402
from test_fidelity import _shape, _sheet, _views  # noqa: E402

SKILLS_DIR = skills_root() / "assetstudio-modeling"
OLD_SKILL = skills_root() / "blender-hardsurface-mcp" / "SKILL.md"
EXPECTED_SKILLS = (
    "read-and-split",
    "blockout-to-form",
    "hard-surface-detail",
    "materials",
    "game-delivery",
    "score-and-iterate",
)
FORBIDDEN_RE = re.compile(
    r"AAA|零误差|飞艇|airship|steampunk|猫头鹰|owl|怀表|宝箱|treasure|greatsword|无人机|drone|提灯|lantern",
    re.IGNORECASE,
)


async def _call(server, name: str, args: dict) -> dict:
    res = await server.call_tool(name, args)
    blocks = res[0] if isinstance(res, tuple) else res
    return json.loads(blocks[0].text)


def test_skill_files_exist_concise_and_rule_compliant() -> None:
    assert not OLD_SKILL.exists(), "Old blender-hardsurface-mcp/SKILL.md must be deleted"
    index_p = SKILLS_DIR / "INDEX.md"
    assert index_p.is_file()
    index_text = index_p.read_text(encoding="utf-8")
    assert len(index_text.splitlines()) <= 120
    assert not FORBIDDEN_RE.search(index_text)

    for name in EXPECTED_SKILLS:
        p = SKILLS_DIR / f"{name}.md"
        assert p.is_file(), f"Missing skill file: {p}"
        text = p.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= 120, f"{name}.md has {len(lines)} lines (> 120)"
        assert not FORBIDDEN_RE.search(text), f"{name}.md matched forbidden wording"
        assert name in index_text

    # Required rules in score-and-iterate.md
    si_text = (SKILLS_DIR / "score-and-iterate.md").read_text(encoding="utf-8")
    assert "90" in si_text
    assert "10" in si_text
    assert "constructionViews" in si_text
    assert "padding" in si_text.lower() or "gaming" in si_text.lower()


def test_task_get_and_studio_info_skill_delivery(tmp_path: Path) -> None:
    store = Store(tmp_path / "data")
    mcp = create_compact_mcp(store)
    sheet = _sheet(_views(_shape()), tmp_path / "ref.png")

    started = asyncio.run(
        _call(mcp, "model_3d", {"action": "task_start", "params": {"ref_image_path": str(sheet), "prompt": "测试"}})
    )
    assert started["ok"] is True
    tid = started["data"]["taskId"]

    # task_get includes INDEX.md and read-and-split.md by default
    got = asyncio.run(_call(mcp, "model_3d", {"action": "task_get", "params": {"task_id": tid}}))
    assert got["ok"] is True
    assert got["data"]["skillsIndex"] == (SKILLS_DIR / "INDEX.md").read_text(encoding="utf-8")
    assert got["data"]["firstSkill"]["name"] == "read-and-split"
    assert got["data"]["firstSkill"]["content"] == (SKILLS_DIR / "read-and-split.md").read_text(encoding="utf-8")

    # include_skills=False omits skills (for benchmark Row C)
    got_no_sk = asyncio.run(
        _call(mcp, "model_3d", {"action": "task_get", "params": {"task_id": tid, "include_skills": False}})
    )
    assert got_no_sk["ok"] is True
    assert got_no_sk["data"]["skillsIndex"] is None
    assert got_no_sk["data"]["firstSkill"] is None

    # No path: a folder of the installation is one that the agent may not read, and its CLI lists the skills by itself.
    assert "skillsDir" not in got["data"] and str(SKILLS_DIR) not in json.dumps(got)

    # As they are in effect on this computer: what the user changed, in the version that is installed.
    skill_store.save_override(store, "assetstudio-modeling", "read-and-split", "# My first step\n")
    published = {p.name: p.read_text(encoding="utf-8") for p in SKILLS_DIR.glob("*.md")}
    install_version(store, "assetstudio-modeling", 2, {**published, "INDEX.md": "# Index, v2\n"})
    task_get = {"action": "task_get", "params": {"task_id": tid}}
    got = asyncio.run(_call(mcp, "model_3d", task_get))["data"]
    assert got["skillsIndex"] == "# Index, v2\n"
    assert got["firstSkill"] == {"name": "read-and-split", "content": "# My first step\n"}
    # A version may have neither; the task is claimed all the same.
    install_version(store, "assetstudio-modeling", 3, {k: v for k, v in published.items() if k not in ("INDEX.md", "read-and-split.md")})
    got = asyncio.run(_call(mcp, "model_3d", task_get))
    assert got["ok"] is True and got["data"]["skillsIndex"] is None and got["data"]["firstSkill"] is None
    skill_store.update_settings(store, {"withdrawnVersions": {"assetstudio-modeling": [2, 3]}})

    # studio_info(action="skill") fetches every skill and rejects missing / unsafe names
    for name in ("INDEX", *EXPECTED_SKILLS):
        r = asyncio.run(_call(mcp, "studio_info", {"action": "skill", "params": {"name": name}}))
        assert r["ok"] is True, r
        assert r["data"]["content"]

    missing = asyncio.run(_call(mcp, "studio_info", {"action": "skill", "params": {"name": "does-not-exist"}}))
    assert missing["ok"] is False
    assert "404" in str(missing["error"]["code"])

    trav = asyncio.run(_call(mcp, "studio_info", {"action": "skill", "params": {"name": "../INDEX"}}))
    assert trav["ok"] is False
    assert "404" in str(trav["error"]["code"])

    # Legacy alias assetstudio://skills/blender-hardsurface was removed; canonical resources work.
    async def _read_resources():
        r_idx = await mcp.read_resource("assetstudio://skills/INDEX")
        r_one = await mcp.read_resource("assetstudio://skills/materials")
        r_guide = await mcp.read_resource("assetstudio://guide")
        return r_idx, r_one, r_guide

    r_idx, r_one, r_guide = asyncio.run(_read_resources())
    idx_txt = r_idx[0].content if isinstance(r_idx, list) else str(r_idx)
    one_txt = r_one[0].content if isinstance(r_one, list) else str(r_one)
    guide_txt = r_guide[0].content if isinstance(r_guide, list) else str(r_guide)
    assert "read-and-split" in idx_txt
    assert "Principled BSDF" in one_txt
    assert "task_get" in guide_txt and "deliver" in guide_txt

    legacy_skill = asyncio.run(_call(mcp, "studio_info", {"action": "skill", "params": {"name": "blender-hardsurface"}}))
    assert legacy_skill["ok"] is False
