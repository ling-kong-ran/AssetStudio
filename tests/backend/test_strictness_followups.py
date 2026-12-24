"""Where the program became strict, everything that feeds it had to follow. One test for each place that had not."""
from __future__ import annotations

import ast
import asyncio
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import (
    agent_cli, agent_skills, image_limits, local_reconstruction, motion_doc, motion_edit, motion_library, production, publish, reference_jobs,
    scene_runtime, scenes, sfx_engine, sfx_sources, skill_store, vfx_textures,
)
from core_daemon.api import create_app
from core_daemon.deliver import resolve_budget
from core_daemon.flow_media import references
from core_daemon.mcp_compact import create_compact_mcp
from core_daemon.store import Problem, Store
from _skill_versions import install_version
from test_motion_track_a import _humanoid_clip_bytes, _skinned_humanoid_model_bytes



TOKEN = "t" * 32
HEADERS = {"Authorization": "Bearer " + TOKEN}


def _finished(client, answer) -> dict:
    assert answer.status_code == 200, answer.text
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = client.get("/production/jobs/" + answer.json()["jobId"]).json()
        if job["status"] in ("succeeded", "failed"):
            assert job["status"] == "succeeded", job
            return job["asset"]
        time.sleep(0.05)
    raise AssertionError("the job did not end")


@pytest.fixture
def client(tmp_path):
    store = Store(tmp_path / "library")
    with TestClient(create_app(store, TOKEN), headers=HEADERS) as c:
        c.store = store
        yield c


def _import(store: Store, tmp_path: Path, data: bytes, name: str, **options) -> dict:
    path = tmp_path / f"{name}.glb"
    path.write_bytes(data)
    return production._import_asset(store, path, source="test", parent_id=None, name=name,
                                    operation=options.pop("operation", {"kind": "test"}), **options)


# --- Motions ---------------------------------------------------------------------------------------------------------

def test_category_of_a_motion_result_comes_from_the_file(tmp_path):
    clip = tmp_path / "Hero_Model.glb"
    clip.write_bytes(_humanoid_clip_bytes(name="Hero_Model"))
    assert production.motion_asset_category(clip) == "motion_clip"
    body = tmp_path / "walk_clip.glb"
    body.write_bytes(_skinned_humanoid_model_bytes())
    assert production.motion_asset_category(body) == "character_anim"


def _strange_bones(data: bytes) -> bytes:
    doc = motion_edit._load_glb(data)
    for index, node in enumerate(doc.gltf["nodes"]):
        node["name"] = f"Bone.{index:03d}"
    return motion_edit._dump_glb(doc)


def test_a_clip_without_a_rig_map_still_opens_and_says_what_it_needs(client, tmp_path):
    known = _import(client.store, tmp_path, _humanoid_clip_bytes(), "known", category="motion_clip",
                    skeleton_standard="assetstudio_mannequin")
    strange = _import(client.store, tmp_path, _strange_bones(_humanoid_clip_bytes()), "strange", category="motion_clip")
    described = client.get(f"/production/motion/analyze/{strange['id']}")
    assert described.status_code == 200, described.text
    assert described.json()["needsRigMap"] is True and described.json()["contacts"] == []
    assert described.json()["duration"] > 0
    assert client.get(f"/production/motion/doc/{strange['id']}").status_code == 200
    fine = client.get(f"/production/motion/analyze/{known['id']}")
    assert fine.status_code == 200 and fine.json()["needsRigMap"] is False


@pytest.mark.parametrize("gender", ["female", "male"])
def test_the_pose_handles_get_the_bone_map_of_the_mannequin_they_are_drawn_on(client, gender):
    answer = client.get(f"/production/motion/mannequins/{gender}/rig-map")
    assert answer.status_code == 200, answer.text
    mapping = answer.json()["effectiveMap"]
    names = {n.get("name") for n in motion_edit._load_glb(production.find_mannequin_glb(gender).read_bytes()).gltf["nodes"]}
    assert len(mapping) >= 15 and set(mapping.values()) <= names
    assert client.get("/production/motion/mannequins/robot/rig-map").status_code == 422


@pytest.mark.parametrize("operation,expected", [
    ({"kind": "x", "loop": True}, True), ({"kind": "x", "loop": False}, False), ({"kind": "x"}, None),
    ({"kind": "x", "loopBlendFrames": 6}, True), ({"kind": "x", "loopBlendFrames": 0}, None),
    ({"kind": "x", "name": "Walk_Loop"}, None), (None, None),
])
def test_only_a_record_makes_a_clip_loop(operation, expected):
    assert motion_doc.recorded_loop(operation) is expected


def test_the_loop_mark_survives_mirroring_and_reaches_the_engine(client, tmp_path):
    marks = {}
    for name, operation in (("idle", {"kind": "test", "loop": True}), ("Run_Loop", {"kind": "test"}), ("hit", {"kind": "test", "loop": False})):
        clip = _import(client.store, tmp_path, _humanoid_clip_bytes(name=name), name, category="motion_clip",
                       skeleton_standard="assetstudio_mannequin", operation=operation)
        record = client.store.asset(_finished(client, client.post(f"/production/motion/mirror/{clip['id']}"))["id"])
        assert record["category"] == "motion_clip"
        marks[name] = publish._collect_clip_loop_metadata(
            client.store.asset_path(record["id"]), client.store.operation(record["id"]))
    assert [m["loop"] for m in marks["idle"].values()] == [True]
    assert [m["loop"] for m in marks["hit"].values()] == [False]
    assert marks["Run_Loop"] == {}, "a name says nothing"


# --- Scenes ----------------------------------------------------------------------------------------------------------

GOOD = {
    "items": {"id": "fx-1", "assetId": "spark"},
    "actors": {"id": "a1", "assetId": "m1", "role": "character"},
    "audioClips": {"id": "c1", "audioId": "s1", "url": "/x", "category": "sfx"},
}


def test_a_scene_that_saves_is_one_the_app_can_open(tmp_path):
    store = Store(tmp_path)
    saved = scenes.save_scene(store, name="Harbour", scene={"name": "Harbour", **{k: [v] for k, v in GOOD.items()}})
    assert scenes.get_scene(store, saved["id"])["scene"]["actors"] == [GOOD["actors"]]


@pytest.mark.parametrize("key,row,named", [
    ("items", {"id": "fx-1"}, "assetId"), ("items", {"assetId": "spark"}, "id"), ("items", "fx-1", "items[0]"),
    ("actors", {"assetId": "m1"}, "role"), ("actors", {"assetId": "m1", "role": "hero"}, "role"),
    ("audioClips", {"audioId": "s1", "url": "/x"}, "category"), ("audioClips", {"url": "/x", "category": "sfx"}, "audioId"),
])
def test_an_incomplete_row_is_refused_when_saving_not_when_opening(tmp_path, key, row, named):
    store = Store(tmp_path)
    with pytest.raises(Problem) as err:
        scenes.save_scene(store, name="Harbour", scene={"name": "Harbour", key: [row]})
    assert err.value.status == 422 and named in str(err.value) and f"{key}[0]" in str(err.value)
    with pytest.raises(Problem, match="id"):
        scenes.save_scene(store, name="Harbour", scene={"name": "Harbour", key: [GOOD[key], GOOD[key]]})
    assert scenes.list_scenes(store) == []


# --- Sound -----------------------------------------------------------------------------------------------------------

def test_the_classes_say_which_materials_have_no_sound(monkeypatch):
    rows = {row["id"]: row for row in sfx_engine.list_sound_classes()["classes"]}
    assert rows
    for sound_class, row in rows.items():
        assert set(row["unavailableMaterials"]) <= set(row["materials"])
    monkeypatch.setattr(sfx_sources, "can_render", lambda source, sound_class, material, weight: material == "stone")
    steps = next(r for r in sfx_engine.list_sound_classes()["classes"] if r["id"] == "footstep")
    assert set(steps["unavailableMaterials"]) == set(steps["materials"]) - {"stone"}


def test_what_the_app_offers_really_renders(monkeypatch):
    monkeypatch.setenv(sfx_engine.SOURCES_ENV, "recipe")
    row = next(r for r in sfx_engine.list_sound_classes()["classes"] if r["id"] == "footstep")
    material = next(m for m in row["materials"] if m not in row["unavailableMaterials"])
    made, _ = sfx_sources.candidates("footstep", sources=("recipe",), material=material, weight="medium", seed=0)
    assert made


# --- Pictures and local reconstruction -------------------------------------------------------------------------------

def test_a_picture_the_app_archives_is_accepted_wherever_it_is_used_again(tmp_path):
    store = Store(tmp_path)
    drawn = tmp_path / "sheet.png"
    Image.new("RGB", (6000, 4200), (90, 120, 150)).save(drawn)
    archived = references.clean_image(store, drawn, **references.GENERATED)
    with Image.open(archived) as img:
        assert img.size == (6000, 4200)
    assert local_reconstruction.local_file(str(archived), image=True)
    assert reference_jobs._load_image(archived).size == (6000, 4200)
    with Image.open(references.clean_image(store, drawn)) as reference:
        assert max(reference.size) == 2048, "what is sent to a provider stays small"


@pytest.mark.parametrize("plan", [None, {}, {"metallic": 0.1}, {"metallic": 0.1, "roughness": 1.4},
                                  {"metallic": True, "roughness": 0.4}, {"metallic": "0.1", "roughness": 0.4}])
def test_a_missing_material_is_refused_before_anything_is_drawn(plan):
    with pytest.raises(Problem) as err:
        local_reconstruction.checked_material_plan(plan)
    assert err.value.status == 422 and "roughness" in str(err.value)
    local_reconstruction.checked_material_plan({"metallic": 0, "roughness": 0.6})


# --- Godot -----------------------------------------------------------------------------------------------------------

def test_godot_looks_for_a_bone_under_the_name_its_importer_gives_it():
    script = Path(scene_runtime.__file__).read_text(encoding="utf-8")
    assert "func imported_bone_name" in script
    assert "wanted := imported_bone_name(" in script and script.count("find_bone(") == script.count("find_bone(wanted)") == 1


# --- Skill packages --------------------------------------------------------------------------------------------------

def _install_skill(store: Store, version: int, without: str = "") -> Path:
    files = {"SKILL.md": f"---\nname: assetstudio-vfx\ndescription: Effects.\n---\n\n# Effects, version {version}\n",
             "design.md": "# Design\n\nWhat the workflow hands to its step.\n"}
    files.pop(without, None)
    return install_version(store, "assetstudio-vfx", version, files)


@pytest.mark.parametrize("damage", ["text", "record"])
def test_a_damaged_skill_package_is_passed_over_named_and_replaceable(tmp_path, damage):
    store = Store(tmp_path)
    _install_skill(store, 2)
    folder = _install_skill(store, 3)
    if damage == "text":
        (folder / "SKILL.md").write_text("changed", encoding="utf-8")
    else:
        (folder / "package.json").write_text("{broken", encoding="utf-8")
    picked = skill_store.resolve_official_skill(store, "assetstudio-vfx", current_app_version="1.0.0")
    assert (picked["version"], picked["source"]) == (2, "updated"), "the older intact version still works"
    assert [(d["skill"], d["version"]) for d in picked["damaged"]] == [("assetstudio-vfx", 3)]
    other = skill_store.resolve_official_skill(store, "assetstudio-motion", current_app_version="1.0.0")
    assert other["source"] == "bundled" and other["damaged"] == []


def test_a_skill_package_without_a_chapter_the_workflows_need_is_not_installed(tmp_path):
    """Nothing in the app could add the chapter to it, so every run of that workflow would stop."""
    store = Store(tmp_path)
    for version, source in ((1, "bundled"), (2, "updated")):
        if version == 2:
            _install_skill(store, 2)
        with pytest.raises(Problem) as refused:
            _install_skill(store, 3, without="design.md")
        assert refused.value.code == "SKILL_PACKAGE_INCOMPLETE" and "design" in str(refused.value)
        in_use = skill_store.resolve_official_skill(store, "assetstudio-vfx", current_app_version="1.0.0")
        assert (in_use["version"], in_use["source"], in_use["damaged"]) == (version, source, [])


def test_an_installed_version_that_lacks_what_the_workflows_need_is_passed_over_and_named(tmp_path, monkeypatch):
    """An older app installed it; a workflow that came with this one needs the chapter, and the bundled version has it."""
    store = Store(tmp_path)
    _install_skill(store, 2)
    with monkeypatch.context() as older_app:
        older_app.setattr(agent_skills, "lacking_parts", lambda *_: [])
        _install_skill(store, 3, without="design.md")
    for left in (2, 1):
        picked = skill_store.resolve_official_skill(store, "assetstudio-vfx", current_app_version="1.0.0")
        assert (picked["version"], picked["source"]) == (left, "updated" if left == 2 else "bundled")
        assert "design.md" in picked["files"]
        assert [(d["version"], d["code"]) for d in picked["damaged"]] == [(3, "SKILL_PACKAGE_INCOMPLETE")]
        assert "design" in picked["damaged"][0]["detail"]
        skill_store.update_settings(store, {"withdrawnVersions": {"assetstudio-vfx": [2]}})
    # Once a newer complete one is in use, the older one is nothing to report.
    _install_skill(store, 4)
    assert skill_store.resolve_official_skill(store, "assetstudio-vfx", current_app_version="1.0.0")["damaged"] == []


def test_the_missing_parts_of_a_skill_are_named_down_to_the_section():
    chapter = (agent_skills.skills_root() / "assetstudio-part-sheets" / "workflow-nodes.md").read_text(encoding="utf-8")
    assert agent_skills.lacking_parts("assetstudio-part-sheets", {"workflow-nodes": chapter}) == []
    renamed = chapter.replace("## split\n", "## divide\n")
    assert agent_skills.lacking_parts("assetstudio-part-sheets", {"workflow-nodes": renamed}) == ["workflow-nodes#split"]
    assert agent_skills.lacking_parts("assetstudio-part-sheets", {}) == ["workflow-nodes#blueprint", "workflow-nodes#split"]


# --- Agent sessions --------------------------------------------------------------------------------------------------

def test_a_session_that_cannot_be_written_goes_on_and_says_so_once(tmp_path, monkeypatch):
    store = Store(tmp_path)
    turn, _cancel = agent_cli.create_live_turn(scope="vfx", prompt="x", store=store)
    real = agent_cli.os.replace

    def full(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(agent_cli.os, "replace", full)
    for text in ("one", "two"):
        agent_cli.append_turn_event(turn["id"], "status", text)
    events = [e["text"] for e in agent_cli.get_live_turn(turn["id"], store=store)["events"]]
    assert "one" in events and "two" in events
    assert len([e for e in events if "No space left" in e]) == 1
    monkeypatch.setattr(agent_cli.os, "replace", real)
    agent_cli.append_turn_event(turn["id"], "status", "three")
    saved = json.loads((store.root / "agent_turns" / turn["id"] / "turn.json").read_text(encoding="utf-8"))
    assert saved["events"][-1]["text"] == "three"


# --- Instructions the agent copies -----------------------------------------------------------------------------------

def _tool(server, name: str, args: dict) -> dict:
    answer = asyncio.run(server.call_tool(name, args))
    return json.loads((answer[0] if isinstance(answer, tuple) else answer)[0].text)


def _guide_call(server, action: str) -> dict:
    """The parameters of the first call of `action` in the guide, as written there."""
    text = next(iter(asyncio.run(server.read_resource("assetstudio://guide")))).content
    start = text.index("{", text.index(f"model_3d(action='{action}'"))
    depth = 0
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return ast.literal_eval(text[start:end + 1])
    raise AssertionError(action)


def test_the_calls_in_the_guide_carry_what_the_tools_require(tmp_path):
    server = create_compact_mcp(Store(tmp_path))
    for action in ("concept_views", "reconstruct"):
        local_reconstruction.checked_material_plan(_guide_call(server, action)["material_plan"])
    assert _guide_call(server, "component_views")["target_length"] > 0


@pytest.mark.parametrize("category, platform", [("vehicle", "mobile"), ("small_prop", "pc")])
def test_concept_views_checks_the_budget_of_the_category_it_is_given(tmp_path, monkeypatch, category, platform):
    seen = {}

    def start(_store, **options):
        seen.update(options)
        raise Problem(409, "stop here")

    monkeypatch.setattr(reference_jobs, "start_concept", start)
    picture = tmp_path / "concept.png"
    Image.new("RGB", (256, 256), (90, 120, 150)).save(picture)
    params = {**_guide_call(create_compact_mcp(Store(tmp_path)), "concept_views"),
              "ref_image_path": str(picture), "category": category, "platform": platform}
    answer = _tool(create_compact_mcp(Store(tmp_path)), "model_3d", {"action": "concept_views", "name": "x", "params": params})
    assert "stop here" in json.dumps(answer)
    assert (seen["category"], seen["platform"]) == (category, platform)
    assert resolve_budget(seen["category"], seen["platform"])["maxTriangles"] > 0


# --- Volumes and licence terms ---------------------------------------------------------------------------------------

def test_the_licence_terms_are_shown_and_a_missing_file_is_an_error(client, monkeypatch):
    shown = client.get("/public/licence-terms")
    assert shown.status_code == 200 and "AssetStudio" in shown.text
    monkeypatch.setattr(Path, "is_file", lambda _self: False)
    missing = client.get("/public/licence-terms")
    assert missing.status_code == 500 and "LICENCE_TERMS.md" in missing.text
