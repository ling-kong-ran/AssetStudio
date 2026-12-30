"""The built-in skills say only what the tools can do, and reach each agent once: the skills of a workflow step in its
instructions, any other chapter with the call it is about. The files a CLI finds itself are in test_agent_cli_native_skills.py."""
from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import pkgutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

from core_daemon import agent_skills, mcp_scopes, motion_edit, motion_library, production, script_check, single_asset
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.presets import store as preset_store
from core_daemon.store import Store
from core_daemon.vfx import api as effects
from core_daemon.workflow import registry, workshop_instructions, workshop_steps
from places import ROOT
from vfx_designs import planned

SKILLS = agent_skills.skills_root()
FILES = sorted(p for row in agent_skills.list_skills() for p in (SKILLS / row["name"]).glob("*.md"))
CALL = re.compile(r"\b(studio_info|assets|model_3d|motion|character_assembly|vfx|sfx|ui|scene|frame_notes|provider_browser)"
                  r"\(\s*action\s*=")
# Not a skill of the product, or something that only happened while one was written.
LEAK = re.compile(r"/home/workspace/blind|transcript\.jsonl|v2_claude|final_claude|v2_codex|q_claude|t_claude|"
                  r"\bclaude\b|\bcodex\b|\bopenai\b|\banthropic\b|\bgemini\b", re.IGNORECASE)


def _call(server, name: str, args: dict) -> dict:
    res = asyncio.run(server.call_tool(name, args))
    return json.loads((res[0] if isinstance(res, tuple) else res)[0].text)


def _written_calls(text: str):
    """Every tool call a text shows: the tool, its action and the names of its arguments (None when it is only sketched)."""
    for found in CALL.finditer(text):
        depth, end = 0, found.end()
        for end in range(text.index("(", found.start()), len(text)):
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            if depth == 0:
                break
        source = re.sub(r"\btrue\b|\bfalse\b", "None", re.sub(r"(?m)\s//.*$", "", text[found.start():end + 1])).replace("\\|", "|")
        action = re.search(r"action\s*=\s*['\"]([a-z0-9_]+)['\"]", source)
        try:
            names = [k.arg for k in ast.parse(source, mode="eval").body.keywords]
        except SyntaxError:
            names = None
        if action:
            yield found.group(1), action.group(1), names


@pytest.fixture(scope="module")
def tools(tmp_path_factory) -> dict:
    server = create_compact_mcp(Store(tmp_path_factory.mktemp("tools")))
    return {t.name: t.inputSchema["properties"] for t in asyncio.run(server.list_tools())}


# --- What the texts say ----------------------------------------------------------------------------------------------

def test_every_file_has_a_title_and_names_only_files_that_exist():
    known = {ref for row in agent_skills.list_skills() for ref in (row["name"], *(f"{row['name']}/{c}" for c in row["chapters"]))}
    for path in FILES:
        meta, body = agent_skills.parse_frontmatter(path.read_text(encoding="utf-8"))
        assert re.search(r"(?m)^# \S", body), path
        assert not LEAK.search(body), path
        if path.name == "SKILL.md":
            assert meta["name"] == path.parent.name
            assert meta["description"].startswith("Use when ") and not re.search(r"\.\s+[A-Z]", meta["description"]), path
        assert not re.search(r"(?i)\bread `?[a-z-]+\.md", body), f"{path}: an agent reads a chapter by its name, not by a file"
        # The effects a call names ship with the app, or stand for one: <preset_id>.
        named = re.findall(r'"([^"]+)"', " ".join(re.findall(r'"vfxIds":\s*\[([^\]]*)\]', body)))
        assert {ident for ident in named if not ident.startswith("<")} <= {row["slug"] for row in preset_store.bundled("vfx").values()}, path
        assert set(re.findall(r"\bassetstudio-[a-z-]+(?:/[a-z-]+)?", body)) <= known, path


def test_every_call_in_a_skill_fits_the_tool(tools):
    checked = 0
    for path in FILES:
        for tool, action, names in _written_calls(path.read_text(encoding="utf-8")):
            assert action in tools[tool]["action"]["enum"], (path, tool, action)
            assert set(names or ()) <= set(tools[tool]), (path, tool, action, names)
            checked += names is not None
    assert checked >= 60


def test_the_values_a_skill_lists_are_those_of_the_program():
    text = (SKILLS / "assetstudio-modeling" / "edit-model.md").read_text(encoding="utf-8")
    rows = [line.split("|") for line in text.splitlines() if line.startswith("| `")][1:]
    assert {re.findall(r"`(\w+)`", row[1])[0] for row in rows} == set(production.REFINE_FIELDS)
    for row in rows:
        operation, = re.findall(r"`(\w+)`", row[1])
        assert set(re.findall(r"`(\w+)`", row[2])) <= set(production.REFINE_FIELDS[operation]), operation

    text = (SKILLS / "assetstudio-modeling" / "geometry-and-forms.md").read_text(encoding="utf-8")
    assert f"more than {single_asset.OVERLAP_WARNING_PCT}% of the smaller" in text

    text = (SKILLS / "assetstudio-motion" / "edit-and-export.md").read_text(encoding="utf-8")
    for value in (*motion_edit.HAND_POSE_PRESETS, *(m for m in motion_library._BLEND_MASK_SLOTS)):
        assert f"`{value}`" in text, value


# --- Who gets what ---------------------------------------------------------------------------------------------------

def test_the_skills_of_a_step_exist_and_belong_to_a_step_that_asks_a_model():
    registry.load_builtin()
    steps = [(defn, node) for defn in registry.all() for graph in defn.graphs.values() for node in graph.nodes if node.skills]
    assert steps
    for defn, node in steps:
        assert node.by == "ai" and node.guided, (defn.id, node.id)
        for ref in node.skills:
            assert agent_skills.read_ref(None, ref, None)["content"], (defn.id, node.id, ref)


def test_a_workshop_reads_only_about_tools_it_has():
    for scope, shop in workshop_steps.WORKSHOPS.items():
        for ref in shop.skills:
            text = agent_skills.read_ref(None, ref, None)["content"]
            assert {tool for tool, _, _ in _written_calls(text)} <= mcp_scopes.SCOPES[scope], (scope, ref)


def test_the_agent_of_a_workshop_is_told_of_the_tools_it_has_and_of_no_other():
    every = set().union(*filter(None, mcp_scopes.SCOPES.values()))
    for scope, text in workshop_instructions.TOOLS.items():
        assert {tool for tool in every if re.search(rf"\b{tool}\b", text)} == mcp_scopes.SCOPES[scope], scope


def test_a_malformed_reference_is_an_error(subtests):
    for ref in ["", "skill/", "skill#part", "../secret", "skill/../../x", "Skill/chapter"]:
        with subtests.test(ref=ref):
            with pytest.raises(ValueError, match="skill reference"):
                agent_skills.split_ref(ref)


def test_a_chapter_comes_once_for_each_job_and_session(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSET_STUDIO_PLANNER_MODE", "offline")
    monkeypatch.setattr(effects, "planned", lambda *a, **k: planned("shield"))
    server = create_compact_mcp(Store(tmp_path))
    first = _call(server, "vfx", {"action": "plan", "prompt": "cyan arcane ring burst"})["skill"]
    assert first["name"] == "assetstudio-vfx" and first["inlined"]
    whole = agent_skills.parse_frontmatter((agent_skills.skills_root() / "assetstudio-vfx" / "SKILL.md").read_text(encoding="utf-8"))[1]
    assert first["content"] == whole.strip(), "a chapter is never cut"
    assert _call(server, "vfx", {"action": "list_presets", "limit": 3})["skill"] == {"name": "assetstudio-vfx", "inlined": False}
    assert _call(server, "sfx", {"action": "list"})["skill"]["name"] == "assetstudio-sfx"

    drafts = [_call(server, "model_3d", {"action": "concept_draft", "prompt": p}) for p in ("rusty box", "iron anvil")]
    assert [d["skill"]["inlined"] for d in drafts] == [True, True] and drafts[0]["data"]["id"] != drafts[1]["data"]["id"]
    again = _call(server, "model_3d", {"action": "concept_draft", "job_id": drafts[0]["data"]["id"], "operation": "status"})
    assert again["skill"] == {"name": "assetstudio-concept-drafts", "inlined": False}


def test_the_agent_of_a_step_is_not_told_again_what_its_instructions_hold(tmp_path):
    tracker = agent_skills.SkillDeliveryTracker(Store(tmp_path))

    def attached(tool, action, declared):
        res = {"ok": True, "data": {}}
        tracker.attach(tool, action, res, {"turnId": "t1"}, ctx={"declared": declared})
        return res.get("skill")

    whole = ["assetstudio-motion"]
    assert attached("motion", "list_presets", whole) is None
    assert attached("motion", "retarget", whole)["inlined"] is True  # a further chapter of a skill it has
    assert attached("motion", "retarget", whole)["inlined"] is False
    assert attached("character_assembly", "save", whole) is None  # a skill the step does not declare
    assert attached("motion", "contract", []) is None


def test_the_way_out_of_an_error_comes_once_and_the_log_keeps_it(tmp_path):
    server = create_compact_mcp(Store(tmp_path))
    ref = "assetstudio-modeling/reference-errors#"
    for tool, args, code in (("model_3d", {"action": "concept_draft", "operation": "approve"}, "USER_ONLY_ACTION"),
                             ("assets", {"action": "get", "asset_id": "none"}, "HTTP_404")):
        first, second = (_call(server, tool, args) for _ in range(2))
        assert first["error"]["code"] == code and first["skill"]["inlined"] and code in first["skill"]["content"]
        assert second["skill"] == {"name": ref + code, "inlined": False}

    read = _call(server, "studio_info", {"action": "skill", "params": {"name": "assetstudio-modeling/reference-kernel", "job_id": "sa_1"}})
    assert read["data"]["name"] == "assetstudio-modeling/reference-kernel" and "Part(name" in read["data"]["content"] and "skill" not in read
    resource = asyncio.run(server.read_resource("assetstudio://skills/assetstudio-vfx"))
    assert "add_to_scene" in next(iter(resource)).content
    assert len(_call(server, "studio_info", {"action": "skill"})["data"]["skills"]) == len(agent_skills.list_skills())
    for name in ("does-not-exist", "../assetstudio-vfx", "materials"):
        assert _call(server, "studio_info", {"action": "skill", "params": {"name": name}})["error"]["code"] == "HTTP_404", name

    log = server._activity_log.snapshot(limit=50)["skills"]["byJob"]
    assert {ref + "USER_ONLY_ACTION", ref + "HTTP_404"} <= set(log["session:default"]["delivered"])
    assert "assetstudio-modeling/reference-kernel" in log["job:sa_1"]["requested"]


def test_the_stable_code_of_an_error_brings_its_section(tmp_path: Path, subtests) -> None:
    for code in ["IMAGE_GEN_NOT_CONFIGURED", "USER_ONLY_ACTION", "REVIEW_UNAVAILABLE", "CRITIC_NO_SCORE", "GPU_PYTHON_MISSING", "AUTH_REQUIRED"]:
        with subtests.test(code):
            tracker = agent_skills.SkillDeliveryTracker(Store(tmp_path))
            refused = {"ok": False, "error": {"code": "HTTP_409", "message": "x", "details": {"code": code}}}
            ref, inlined, _ = tracker.attach("model_3d", "asset_deliver", refused)
            assert ref == f"assetstudio-modeling/reference-errors#{code}" and inlined
            assert refused["skill"]["content"].startswith("## " + code) and "user" in refused["skill"]["content"]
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


def test_checked_joints_choose_the_joint_chapter():
    def chapter(hits):
        check = {"joints": {"joints": [{"name": "Lid", "hits": hits}]}}
        return agent_skills.resolve_stage_chapter("model_3d", "asset_preview", {"ok": True, "data": {"revisions": [{"check": check}]}})

    assert chapter([{"other": "Body"}]) == "assetstudio-joints/sweep-and-fix" != chapter([])


def test_the_material_chapters_come_when_the_materials_are_due():
    def chapter(ready, **check):
        check = {"turnaround": {"ready": ready}, "review": {"available": True, "pass": True}, **check}
        return agent_skills.resolve_stage_chapter("model_3d", "asset_preview", {"ok": True, "data": {"revisions": [{"check": check}] * 2}})

    awaiting = {"materialReport": {"status": "awaiting_authored_materials"}}
    assert chapter(True, **awaiting) == "assetstudio-modeling/reference-materials"
    assert chapter(True, materialCheck={"passed": False}) == "assetstudio-modeling/materials"
    # The shape comes first, and finished materials lead on to the delivery.
    assert chapter(False, **awaiting) == "assetstudio-modeling/review-and-iterate"
    assert chapter(True, materialReport={"status": "textured"}, materialCheck={"passed": True}) == "assetstudio-game-delivery"


def test_a_fault_while_choosing_a_skill_leaves_the_tool_result_alone(monkeypatch):
    def boom(*args, **kwargs):
        raise AttributeError("'list' object has no attribute 'values'")

    monkeypatch.setattr(agent_skills, "resolve_stage_chapter", boom)
    res = {"ok": True, "nextHint": "go on"}
    assert agent_skills.SkillDeliveryTracker().attach("model_3d", "asset_preview", res)[:2] == (None, False)
    assert res["ok"] is True and res["nextHint"] == "go on" and "skill" not in res
    assert any("skill attachment failed" in w and "AttributeError" in w for w in res["warnings"])


# --- In the installer -------------------------------------------------------------------------------------------------

def _packed_assets(root: Path) -> dict[str, str]:
    """What build/core.spec packs into core_daemon/presets/bundled, {destination: source}, for a repository at `root`."""
    spec = (ROOT / "build" / "core.spec").read_text(encoding="utf-8")
    start, end = spec.index("bundled = root"), spec.index("\ndatas = [\n")
    scope: dict = {"root": root}
    exec(spec[start:end], scope)  # noqa: S102 - the build's own lines
    assert "*bundled_datas," in spec[end:] and "presets" not in spec[end:]
    packed = {dest: source for source, dest in scope["bundled_datas"]}
    assert len(packed) == len(scope["bundled_datas"])
    return packed


def test_frozen_workflow_modules_follow_platform_support():
    required = script_check.FREE | script_check.GUARDED | script_check.ALSO["python"]
    assert script_check.python_script_modules("win32") == required - {"pty"}
    assert script_check.python_script_modules("linux") == script_check.python_script_modules("darwin") == required


def test_the_installer_packs_the_modules_that_only_compiled_ones_load_and_its_self_test_uses_them(monkeypatch):
    pytest.importorskip("embreex")
    tree = ast.parse((ROOT / "build" / "core.spec").read_text(encoding="utf-8"))
    hidden = next(word.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                  for word in node.keywords if word.arg == "hiddenimports")

    scripts = next(node.value for node in tree.body if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "script_modules")

    def modules(package, **_how):
        places = importlib.util.find_spec(package).submodule_search_locations or []
        return [package, *(f"{package}.{found.name}" for found in pkgutil.iter_modules(places))]

    names = {"collect_submodules": modules, "sys": sys, "python_script_modules": script_check.python_script_modules}
    for name, line in (("script_modules", scripts), ("packed", hidden)):
        names[name] = eval(compile(ast.Expression(line), "core.spec", "eval"), names)  # noqa: S307 - the build's own lines
    packed = names["packed"]
    assert {"numpy", "scipy.ndimage", "PIL.Image", "wave", "subprocess"} <= set(packed)  # what a script of a workflow package may import
    cast = ("import json, sys; import numpy as np; from core_daemon.solid_bake import _Scene; _Scene(np.zeros((1, 3, 3)));"
            "print(json.dumps([name for name in sys.modules if name.partition('.')[0] == 'embreex']))")
    loaded = json.loads(subprocess.run([sys.executable, "-c", cast], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    assert len(loaded) > 1 and set(loaded) <= set(packed)

    place = importlib.util.spec_from_file_location("core_entry", ROOT / "build" / "core_entry.py")
    entry = importlib.util.module_from_spec(place)
    place.loader.exec_module(entry)
    entry.check_rays()
    monkeypatch.setitem(sys.modules, "embreex.mesh_construction", None)
    with pytest.raises(ImportError, match="embreex"):
        entry.check_studio_runtime()


def test_the_installer_packs_every_data_file_of_the_daemon():
    spec = (ROOT / "build" / "core.spec").read_text(encoding="utf-8")
    scope: dict = {"root": ROOT}
    lists = spec[spec.index("bundled = root"):spec.index("\n]\n", spec.index("\ndatas = [\n")) + 3]
    exec(lists, scope)  # noqa: S102 - the build's own lines
    packed = set()
    for source, dest in scope["datas"]:
        place = Path(source)
        found = [place] if place.is_dir() else [*place.parent.glob(place.name)]
        assert ".cache" in place.parts or found, source
        packed |= {f"{dest}/{p.relative_to(place).as_posix()}" for one in found if one.is_dir() for p in one.rglob("*")}
        packed |= {f"{dest}/{one.name}" for one in found if one.is_file()}
    needed = {p.relative_to(ROOT).as_posix() for p in (ROOT / "core_daemon").rglob("*")
              if p.is_file() and p.suffix != ".py" and "__pycache__" not in p.parts and not p.name.endswith(".source.json")}
    assert needed <= packed, sorted(needed - packed)


def test_the_installer_packs_every_bundled_asset_once_and_a_published_skill_in_place_of_ours(tmp_path):
    bundled = ROOT / "core_daemon" / "presets" / "bundled"
    ours = _packed_assets(ROOT)
    assert set(ours) == {f"core_daemon/presets/bundled/{p.parent.name}/{p.name}" for p in bundled.glob("*/*") if p.is_dir()}
    assert {f"core_daemon/presets/bundled/skill/{row['name']}" for row in agent_skills.list_skills()} <= set(ours)

    for place in ("core_daemon/presets/bundled/skill/one", "core_daemon/presets/bundled/skill/two",
                  "core_daemon/presets/bundled/vfx/one", ".cache/published-presets/skill/one"):
        (tmp_path / place).mkdir(parents=True)
    assert _packed_assets(tmp_path) == {
        "core_daemon/presets/bundled/skill/one": str(tmp_path / ".cache/published-presets/skill/one"),
        "core_daemon/presets/bundled/skill/two": str(tmp_path / "core_daemon/presets/bundled/skill/two"),
        "core_daemon/presets/bundled/vfx/one": str(tmp_path / "core_daemon/presets/bundled/vfx/one"),
    }
