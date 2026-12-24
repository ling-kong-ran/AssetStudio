"""Tests for built-in agent skills, schema call validation, stage/error inline delivery, and activity logging."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from core_daemon import agent_skills
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Store
from core_daemon.vfx import api as effects
from vfx_designs import planned

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS_ROOT = REPO_ROOT / "core_daemon" / "presets" / "bundled" / "skill"

REQUIRED_SKILLS = (
    "assetstudio-modeling",
    "assetstudio-concept-drafts",
    "assetstudio-part-sheets",
    "assetstudio-joints",
    "assetstudio-game-delivery",
    "assetstudio-motion",
    "assetstudio-character-assembly",
    "assetstudio-vfx",
    "assetstudio-sfx",
    "assetstudio-ui",
    "assetstudio-scene",
    "assetstudio-project-brief",
)

REQUIRED_REFERENCES = (
    ("assetstudio-modeling", "reference-kernel"),
    ("assetstudio-modeling", "reference-materials"),
    ("assetstudio-modeling", "reference-errors"),
    ("assetstudio-game-delivery", "reference-budgets"),
    ("assetstudio-sfx", "reference-sound-classes"),
)

# Product skills must never mention benchmark rigs, transcript paths, or agent vendor names/rankings.
LEAK_RE = re.compile(
    r"/home/workspace/blind|transcript\.jsonl|v2_claude|final_claude|v2_codex|q_claude|t_claude|"
    r"\bclaude\b|\bcodex\b|\bopenai\b|\banthropic\b|\bgemini\b",
    re.IGNORECASE,
)

# Matches tool(action="foo") or tool(action='foo') across all 11 MCP tool names
TOOL_CALL_RE = re.compile(
    r"\b(studio_info|assets|model_3d|motion|character_assembly|vfx|sfx|ui|scene|frame_notes|provider_browser)"
    r"\(\s*action\s*=\s*['\"]([a-z0-9_]+)['\"]",
)


def _call(server, name: str, args: dict) -> dict:
    res = asyncio.run(server.call_tool(name, args))
    blocks = res[0] if isinstance(res, tuple) else res
    return json.loads(blocks[0].text)


def test_all_skills_frontmatter_size_limits_and_clean_content() -> None:
    listed = {s["name"]: s for s in agent_skills.list_skills()}
    for skill_name in REQUIRED_SKILLS:
        assert skill_name in listed, f"Missing required skill: {skill_name}"
        sdir = SKILLS_ROOT / skill_name
        skill_md = sdir / "SKILL.md"
        assert skill_md.is_file(), f"Missing SKILL.md in {skill_name}"
        text = skill_md.read_text(encoding="utf-8")
        meta, body = agent_skills.parse_frontmatter(text)
        assert meta.get("name") == skill_name, f"{skill_name}/SKILL.md frontmatter name mismatch: {meta}"
        desc = meta.get("description", "").strip()
        assert desc and len(desc) >= 20, f"{skill_name}/SKILL.md missing description"
        # One sentence check: no multi-sentence period followed by whitespace + sentence
        assert not re.search(r"\.\s+[A-Z]", desc), f"{skill_name}/SKILL.md description should be one sentence: {desc!r}"
        assert body.strip()

        for md_file in sorted(sdir.glob("*.md")):
            content = md_file.read_text(encoding="utf-8")
            lines = content.splitlines()
            assert len(lines) <= 150, f"{md_file.relative_to(REPO_ROOT)} has {len(lines)} lines (> 150)"
            assert not LEAK_RE.search(content), f"{md_file.relative_to(REPO_ROOT)} leaked derivation/vendor terms"

    for skill_name, ref_name in REQUIRED_REFERENCES:
        canon, sid, cid, content = agent_skills.read_skill(skill_name, ref_name)
        assert canon == f"{skill_name}/{ref_name}"
        assert sid == skill_name and cid == ref_name
        assert len(content.splitlines()) <= 150
        assert content.strip()


def test_every_tool_action_named_in_skills_exists_in_live_schema(tmp_path: Path) -> None:
    server = create_compact_mcp(Store(tmp_path))
    tools = asyncio.run(server.list_tools())
    valid_actions = {
        t.name: set(t.inputSchema["properties"]["action"]["enum"])
        for t in tools
    }

    total_checked = 0
    for skill_name in REQUIRED_SKILLS:
        for md_file in sorted((SKILLS_ROOT / skill_name).glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            for tool_name, action in TOOL_CALL_RE.findall(text):
                total_checked += 1
                assert tool_name in valid_actions, f"Unknown tool {tool_name} in {md_file}"
                assert action in valid_actions[tool_name], (
                    f"Drift detected in {md_file.relative_to(REPO_ROOT)}: "
                    f"{tool_name}(action={action!r}) does not exist in schema"
                )
    assert total_checked >= 50, f"Expected >= 50 verified tool(action=...) calls in skills, got {total_checked}"


def test_stage_inline_delivery_once_per_job_and_session(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "local")
    server = create_compact_mcp(Store(tmp_path))

    # 1. studio_info(overview) inlines assetstudio-project-brief once, then name-only
    r1 = _call(server, "studio_info", {"action": "overview"})
    assert r1["ok"] is True
    assert r1["skill"]["name"] == "assetstudio-project-brief"
    assert r1["skill"]["inlined"] is True
    assert len(r1["skill"]["content"].splitlines()) <= agent_skills.MAX_INLINE_LINES

    r2 = _call(server, "studio_info", {"action": "overview"})
    assert r2["skill"] == {"name": "assetstudio-project-brief", "inlined": False}
    assert "content" not in r2["skill"]

    # 2. VFX workflow stage progression: plan -> assetstudio-vfx, frame_notes(vfx) -> design
    monkeypatch.setattr(effects, "planned", lambda *a, **k: planned("shield"))
    v1 = _call(server, "vfx", {"action": "plan", "prompt": "cyan arcane ring burst"})
    assert v1["ok"] is True
    assert v1["skill"]["name"] == "assetstudio-vfx"
    assert v1["skill"]["inlined"] is True
    assert len(v1["skill"]["content"].splitlines()) <= agent_skills.MAX_INLINE_LINES

    v2 = _call(server, "vfx", {"action": "list_presets", "limit": 3})
    assert v2["skill"] == {"name": "assetstudio-vfx", "inlined": False}

    fn1 = _call(server, "frame_notes", {"action": "add", "frame": 10, "comment": "brighter core", "scope": "vfx"})
    assert fn1["ok"] is True
    assert fn1["skill"]["name"] == "assetstudio-vfx/design"
    assert fn1["skill"]["inlined"] is True

    # 3. SFX workflow: list_classes -> assetstudio-sfx, auto_foley -> layering-and-foley
    s1 = _call(server, "sfx", {"action": "list_classes"})
    assert s1["skill"]["name"] == "assetstudio-sfx"
    assert s1["skill"]["inlined"] is True
    s2 = _call(server, "sfx", {"action": "synthesize", "sound_class": "ui_click", "weight": "light"})
    assert s2["skill"] == {"name": "assetstudio-sfx", "inlined": False}
    s3 = _call(server, "sfx", {"action": "auto_foley", "params": {"actors": [], "items": []}})
    assert s3["skill"]["name"] == "assetstudio-sfx/layering-and-foley"
    assert s3["skill"]["inlined"] is True

    # 4. UI workflow: create_project -> assetstudio-ui, batch_design -> batch-and-export
    u1 = _call(server, "ui", {"action": "create_project", "project_name": "TestHUD", "template_id": "combat_hud", "theme_id": "tactical_slate"})
    assert u1["ok"] is True
    assert u1["skill"]["name"] == "assetstudio-ui"
    assert u1["skill"]["inlined"] is True
    u2 = _call(server, "ui", {"action": "batch_design", "operations": [{"op": "set_tokens", "tokens": {"accent": "#22d3ee"}}]})
    assert u2["ok"] is True
    assert u2["skill"]["name"] == "assetstudio-ui/batch-and-export"
    assert u2["skill"]["inlined"] is True
    u3 = _call(server, "ui", {"action": "batch_design", "operations": [{"op": "set_tokens", "tokens": {"accent": "#38bdf8"}}]})
    assert u3["skill"] == {"name": "assetstudio-ui/batch-and-export", "inlined": False}

    # 5. Per-job isolation on concept_draft: two separate jobs each get assetstudio-concept-drafts inlined once
    d1 = _call(server, "model_3d", {"action": "concept_draft", "prompt": "rusty lantern"})
    assert d1["ok"] is True
    assert d1["skill"]["name"] == "assetstudio-concept-drafts"
    assert d1["skill"]["inlined"] is True
    d1_poll = _call(server, "model_3d", {"action": "concept_draft", "job_id": d1["data"]["id"], "operation": "status"})
    assert d1_poll["skill"] == {"name": "assetstudio-concept-drafts", "inlined": False}

    d2 = _call(server, "model_3d", {"action": "concept_draft", "prompt": "iron anvil"})
    assert d2["ok"] is True
    assert d2["data"]["id"] != d1["data"]["id"]
    assert d2["skill"]["name"] == "assetstudio-concept-drafts"
    assert d2["skill"]["inlined"] is True


@pytest.mark.parametrize("code", ["IMAGE_GEN_NOT_CONFIGURED", "IMAGE_OUTCOME_UNKNOWN", "PICTURE_WAITING", "PICTURE_LOST", "USER_ONLY_ACTION",
                                  "REVIEW_UNAVAILABLE", "CRITIC_NO_SCORE", "GPU_PYTHON_MISSING", "AUTH_REQUIRED"])
def test_the_stable_code_of_an_error_brings_its_section(tmp_path: Path, code: str) -> None:
    tracker = agent_skills.SkillDeliveryTracker(Store(tmp_path))
    refused = {"ok": False, "error": {"code": "HTTP_409", "message": "x", "details": {"code": code}}}
    ref, inlined, _ = tracker.attach("model_3d", "asset_deliver", refused)
    assert ref == f"assetstudio-modeling/reference-errors#{code}" and inlined
    assert refused["skill"]["content"].startswith("## " + code) and "user" in refused["skill"]["content"]
    assert "charge_again" not in refused["skill"]["content"]  # no call takes it
    # Without one the status still brings the general section.
    plain = {"ok": False, "error": {"code": "HTTP_409", "message": "x"}}
    assert tracker.attach("model_3d", "asset_deliver", plain)[0].endswith("#HTTP_409")


def test_a_preview_without_a_review_is_not_ready_to_deliver() -> None:
    def chapter(review):
        check = {"turnaround": {"ready": True}, "review": review}
        data = {"turnaround": {"status": "ready"}, "revisions": [{"check": check}, {"check": check}]}
        return agent_skills.resolve_stage_chapter("model_3d", "asset_preview", {"ok": True, "data": data})

    assert chapter({"available": True, "pass": True}) == "assetstudio-game-delivery"
    for review in ({"available": False, "reason": "no model"}, {"available": True, "pass": False}):
        assert chapter(review) == "assetstudio-modeling/review-and-iterate"


def test_error_recovery_inlined_once_and_activity_log_records_skills(tmp_path: Path) -> None:
    server = create_compact_mcp(Store(tmp_path))

    # First USER_ONLY_ACTION inlines recovery section from reference-errors
    e1 = _call(server, "model_3d", {"action": "concept_draft", "operation": "approve"})
    assert e1["ok"] is False
    assert e1["error"]["code"] == "USER_ONLY_ACTION"
    assert e1["skill"]["name"] == "assetstudio-modeling/reference-errors#USER_ONLY_ACTION"
    assert e1["skill"]["inlined"] is True
    assert "USER_ONLY_ACTION" in e1["skill"]["content"]

    # Second USER_ONLY_ACTION in same session carries only the reference name
    e2 = _call(server, "model_3d", {"action": "concept_draft", "operation": "approve"})
    assert e2["ok"] is False
    assert e2["skill"] == {"name": "assetstudio-modeling/reference-errors#USER_ONLY_ACTION", "inlined": False}

    # HTTP_404 recovery inlined once
    nf1 = _call(server, "assets", {"action": "get", "asset_id": "nonexistent_asset_123"})
    assert nf1["ok"] is False
    assert nf1["skill"]["name"] == "assetstudio-modeling/reference-errors#HTTP_404"
    assert nf1["skill"]["inlined"] is True
    nf2 = _call(server, "assets", {"action": "get", "asset_id": "nonexistent_asset_456"})
    assert nf2["skill"] == {"name": "assetstudio-modeling/reference-errors#HTTP_404", "inlined": False}

    # studio_info(action="skill") lists all skills when name omitted, and reads specific chapters
    listed = _call(server, "studio_info", {"action": "skill"})
    assert listed["ok"] is True
    listed_names = {s["name"] for s in listed["data"]["skills"]}
    assert set(REQUIRED_SKILLS).issubset(listed_names)
    assert "skill" not in listed  # studio_info(skill) does not attach an extra inline skill

    req = _call(server, "studio_info", {"action": "skill", "params": {"name": "assetstudio-sfx/reference-sound-classes", "job_id": "sa_testjob1"}})
    assert req["ok"] is True
    assert req["data"]["name"] == "assetstudio-sfx/reference-sound-classes"
    assert "footstep" in req["data"]["content"]

    # MCP resources also work for new <skill> and <skill>/<chapter> URIs
    async def _read_res():
        r_vfx = await server.read_resource("assetstudio://skills/assetstudio-vfx")
        r_kern = await server.read_resource("assetstudio://skills/assetstudio-modeling/reference-kernel")
        return r_vfx, r_kern

    r_vfx, r_kern = asyncio.run(_read_res())
    vfx_txt = r_vfx[0].content if isinstance(r_vfx, list) else str(r_vfx)
    kern_txt = r_kern[0].content if isinstance(r_kern, list) else str(r_kern)
    assert "add_to_scene" in vfx_txt
    assert "Part(name" in kern_txt

    # Activity log records both delivered and explicitly requested skills per job/session
    snap = server._activity_log.snapshot(limit=50)
    skills_log = snap["skills"]
    assert "session:default" in skills_log["byJob"]
    assert "assetstudio-modeling/reference-errors#USER_ONLY_ACTION" in skills_log["byJob"]["session:default"]["delivered"]
    assert "assetstudio-modeling/reference-errors#HTTP_404" in skills_log["byJob"]["session:default"]["delivered"]
    assert "assetstudio-vfx" in skills_log["byJob"]["session:default"]["requested"]
    assert "assetstudio-modeling/reference-kernel" in skills_log["byJob"]["session:default"]["requested"]
    assert "job:sa_testjob1" in skills_log["byJob"]
    assert "assetstudio-sfx/reference-sound-classes" in skills_log["byJob"]["job:sa_testjob1"]["requested"]
    assert any(item.get("skillDelivered") == "assetstudio-modeling/reference-errors#USER_ONLY_ACTION" for item in snap["items"])


def _packed_assets(root: Path) -> dict[str, str]:
    """What build/core.spec packs into core_daemon/presets/bundled, {destination: source}, for a repository at `root`."""
    spec = (REPO_ROOT / "build" / "core.spec").read_text(encoding="utf-8")
    start, end = spec.index("bundled = root"), spec.index("\ndatas = [\n")
    scope: dict = {"root": root}
    exec(spec[start:end], scope)  # noqa: S102 - the build's own lines
    assert "*bundled_datas," in spec[end:] and "presets" not in spec[end:]
    packed = {dest: source for source, dest in scope["bundled_datas"]}
    assert len(packed) == len(scope["bundled_datas"])
    return packed


def test_the_installer_packs_every_bundled_asset_once_and_a_published_skill_in_place_of_ours(tmp_path) -> None:
    bundled = REPO_ROOT / "core_daemon" / "presets" / "bundled"
    ours = _packed_assets(REPO_ROOT)
    assert set(ours) == {f"core_daemon/presets/bundled/{p.parent.name}/{p.name}" for p in bundled.glob("*/*") if p.is_dir()}
    assert {f"core_daemon/presets/bundled/skill/{name}" for name in REQUIRED_SKILLS} <= set(ours)

    for place in ("core_daemon/presets/bundled/skill/one", "core_daemon/presets/bundled/skill/two",
                  "core_daemon/presets/bundled/vfx/one", ".cache/published-presets/skill/one"):
        (tmp_path / place).mkdir(parents=True)
    assert _packed_assets(tmp_path) == {
        "core_daemon/presets/bundled/skill/one": str(tmp_path / ".cache/published-presets/skill/one"),
        "core_daemon/presets/bundled/skill/two": str(tmp_path / "core_daemon/presets/bundled/skill/two"),
        "core_daemon/presets/bundled/vfx/one": str(tmp_path / "core_daemon/presets/bundled/vfx/one"),
    }


def test_every_skill_and_its_first_chapter_can_be_read() -> None:
    # Exercise the exact skill verification logic used in build/core_entry.py
    skills_list = agent_skills.list_skills()
    assert len(skills_list) >= len(REQUIRED_SKILLS)
    for sk in skills_list:
        _, _, _, idx = agent_skills.read_skill(sk["name"])
        assert idx.strip()
        if sk["chapters"]:
            _, _, _, ch = agent_skills.read_skill(sk["name"], sk["chapters"][0])
            assert ch.strip()


def test_checked_joint_records_as_a_list_choose_the_joint_chapter():
    hit = {"ok": True, "data": {"revisions": [{"check": {"joints": {"joints": [{"name": "Lid", "hits": [{"other": "Body"}]}]}}}]}}
    assert agent_skills.resolve_stage_chapter("model_3d", "asset_preview", hit) == "assetstudio-joints/sweep-and-fix"
    clear = {"ok": True, "data": {"revisions": [{"check": {"joints": {"joints": [{"name": "Lid", "hits": []}]}}}]}}
    assert agent_skills.resolve_stage_chapter("model_3d", "asset_preview", clear) != "assetstudio-joints/sweep-and-fix"


def test_a_fault_while_choosing_a_skill_leaves_the_tool_result_alone(monkeypatch):
    def boom(*args, **kwargs):
        raise AttributeError("'list' object has no attribute 'values'")

    monkeypatch.setattr(agent_skills, "resolve_stage_chapter", boom)
    res = {"ok": True, "nextHint": "go on"}
    assert agent_skills.SkillDeliveryTracker().attach("model_3d", "asset_preview", res)[:2] == (None, False)
    assert res["ok"] is True
    assert res["nextHint"] == "go on"
    assert "skill" not in res
    assert any("skill attachment failed" in w and "AttributeError" in w for w in res.get("warnings") or [])


def test_a_ui_screenshot_needs_the_app(tmp_path):
    """Without the app there is no picture, and the call says so; with it the picture is a file."""
    import base64
    import threading
    import time

    store = Store(tmp_path / "data")
    server = create_compact_mcp(store)
    assert _call(server, "ui", {"action": "create_project", "project_name": "HUD", "template_id": "combat_hud", "theme_id": "tactical_slate"})["ok"]
    closed = _call(server, "ui", {"action": "capture", "wait_seconds": 0.1})
    assert not closed["ok"] and closed["error"]["details"]["code"] == "UI_PAGE_NOT_OPEN"
    assert "Open the app on the UI page" in closed["error"]["message"] and "export_format='svg'" in closed["error"]["message"]
    # A window that opens later learns of the new document and does not take a screenshot nobody waits for.
    assert store.claim("window")["command"]["type"] == "ui.sync" and store.claim("window") is None

    def window(answer):
        for _ in range(600):
            job = store.claim("window")
            if job:
                assert job["command"]["type"] == "ui.capture"
                store.ack(job["id"], "window", job["lease"], answer)
                return
            time.sleep(0.02)

    def capture(answer):
        app = threading.Thread(target=window, args=(answer,))
        app.start()
        out = _call(server, "ui", {"action": "capture", "wait_seconds": 10})
        app.join()
        return out

    picture = b"\x89PNG picture"
    taken = capture({"ok": True, "revision": "", "data": {
        "ok": True, "artboardId": "ab", "width": 4, "height": 2, "dataUrl": "data:image/png;base64," + base64.b64encode(picture).decode()}})
    assert taken["ok"] and taken["data"]["artboardId"] == "ab" and "dataUrl" not in json.dumps(taken)
    assert Path(taken["data"]["screenshotPath"]).read_bytes() == picture
    refused = capture({"ok": False, "revision": "", "error": "save your changes first"})
    assert not refused["ok"] and "save your changes first" in refused["error"]["message"]
