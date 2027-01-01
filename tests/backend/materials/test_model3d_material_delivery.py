"""Materials, structure types and partial rework between the high-poly master and the delivered package."""

from __future__ import annotations

import io
import json
import os
import shutil
import threading
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from _workflow_model3d_helpers import FakeStore, even_light, install_cli, run_context, same_after_export
from stage_quality_helpers import box_part, make_checker_png, write_glb_parts

import other_programs
from core_daemon import ai, finish_layers, game_bundle, rig_linter, solid_bake, solid_model, solid_surfaces, stage_quality, texture_sets
from core_daemon.ai import Repair, agent, commands
from core_daemon.ai.work import Helper
from core_daemon.blender import NotInstalled, TimedOut
from core_daemon.motion_edit import _load_glb
from core_daemon.store import Problem, Store, file_digest
from core_daemon.workflow.graphs import model_3d
from core_daemon.workflow.model3d import (
    assemble,
    engineering,
    game_surface,
    material_source,
    module_build,
    module_lods,
    module_plan,
    plan,
    sample_repair,
    surface_evidence,
)
from core_daemon.workflow.model3d import deliver_steps as ds


def placement(name: str, center, size, **extra) -> dict:
    return {"id": name, "centerYUp": list(center), "sizeYUp": list(size), "rotationYDeg": 0.0, **extra}


def picture(path: Path, colour=(110, 120, 130), size: int = 64) -> Path:
    Image.new("RGB", (size, size), colour).save(path)
    return path


# ---------------------------------------------------------------- correcting a palette without new geometry

PALETTE = solid_surfaces.validate_palette({
    "skin": ["445566", 0.55, 0.2, {}],
    "glass": ["88ccff", 0.15, 0.0, {"transmission": [0.7, 1.33]}, 0, 0.7],
})


def test_a_palette_patch_changes_the_named_finishes_whatever_they_are_called():
    skin = {"color": "#aabbcc", "roughness": 0.3, "metallic": 0.8, "clearcoat": [0.6, 0.1], "edge": [0.5, -0.1, 0.15]}
    glass = {"transmission": 0.85, "ior": 1.48, "volume": ["77bbee", 0.4, 0.15]}
    updated, changed = solid_surfaces.apply_palette_patch(PALETTE, {"skin": skin, "glass": glass})
    assert set(changed) == {"skin", "glass"}
    assert updated["skin"][:3] == ["aabbcc", 0.3, 0.8] and updated["skin"][3]["clearcoat"] == [0.6, 0.1]
    assert updated["glass"][3]["transmission"] == [0.85, 1.48] and updated["glass"][3]["volume"] == ["77bbee", 0.4, 0.15]
    renamed, _ = solid_surfaces.apply_palette_patch({"unrelated": PALETTE["skin"]}, {"unrelated": skin})
    assert renamed["unrelated"] == updated["skin"]
    for wrong in ({"roughness": 1.9}, {"ior": 1.5}):  # out of range, and an ior without transmission
        with pytest.raises(ValueError):
            solid_surfaces.apply_palette_patch(PALETTE, {"skin": wrong})


def test_a_surface_correction_may_patch_the_palette_but_not_the_geometry():
    member = {"component": {}, "contract": {"bounds": {"sizeYUp": [1, 1, 2]}}, "start": "mat", "assemblyRevision": 1,
              "previous": {"checks": {"ok": True}}}
    state = {"members": {"a": member}, "design": {"palette": PALETTE}}
    solids = [["box", "skin", 0, 0, 0, 50, 50, 50]]

    def corrected(reply):
        return module_build._validate_answer(reply, state, ["a"], {"a": solids})["a"]

    recipe = corrected({"palettePatch": {"skin": {"color": "99aacc", "clearcoat": [0.5, 0.08]}}})
    assert recipe["solids"] == solids
    assert recipe["palette"]["skin"][0] == "99aacc" and recipe["palette"]["skin"][3]["clearcoat"] == [0.5, 0.08]
    with pytest.raises(ValueError, match="actual surface"):  # this member has no glass
        corrected({"palettePatch": {"glass": {"roughness": 0.05}}})
    with pytest.raises(ValueError, match="finishOnly"):
        corrected({"patches": {"a": {"edit": {"0": {"w": 80}}}}, "palettePatch": {"skin": {"roughness": 0.2}}})


def test_a_palette_patch_of_the_final_review_reaches_the_plan_and_repaints_the_part(tmp_path):
    state = {
        "order": ["a", "b"], "reviewRound": 0, "modulePlan": {"titles": {"m": "M"}, "palette": PALETTE},
        "components": {cid: {"id": cid, "material": finish, "placements": [placement(f"{cid}_1", [x, 0.5, 0], [1, 1, 1])]}
                       for cid, finish, x in (("a", "skin", 0), ("b", "glass", 2))},
        "verdict": {"accept": False, "score": 7.0, "missing": [], "palettePatch": {"skin": {"roughness": 0.25}},
                    "issues": [{"componentId": "a", "from": "mat", "what": "skin too matte"}]},
    }
    # Paint is assigned by the faces actually built, so provide a checked construction and GLB for each.
    members = {cid: {"component": comp} for cid, comp in state["components"].items()}
    recipes = {cid: {"purpose": "highpoly", "size": [1, 1, 1], "density": 1024, "tileSize": 128,
                     "palette": PALETTE, "solids": [["box", comp["material"], 0, 0, 0, 100, 100, 100]]}
               for cid, comp in state["components"].items()}
    with run_context(FakeStore(tmp_path)):
        state["built"] = module_build._compile_stage({"members": members, "round": 1}, "maps", recipes)["drafts"]
    asked = {"action": "revise", "selectedParts": ["a"]}
    taken = {**asked, "formValues": {"palettePatch": {"skin": {"roughness": 0.25}}}}
    for decision in ({**asked, "sourceChannel": "autopilot"}, taken):
        update = assemble.apply_highpoly(state, decision)
        assert update["modulePlan"]["palette"]["skin"][1] == 0.25
        assert update["rebuild"] == ["a"] and update["buildFromByPart"]["a"] == "mat"
    # A person who only sends the part back has not agreed to other finishes: every part that has them would change.
    update = assemble.apply_highpoly(state, asked)
    assert "modulePlan" not in update and update["rebuild"] == ["a"]


def test_weathering_brightens_edges_and_darkens_crevices_of_the_finishes_that_ask_for_it(tmp_path):
    rows = {  # left half weathered, right half plain; upper rows a convex edge, lower rows a crevice
        "material_id": np.tile([1, 1, 2, 2], (4, 1)),
        "curvature": np.repeat([255, 255, 128, 128], 4).reshape(4, 4),
        "ao": np.repeat([255, 255, 32, 32], 4).reshape(4, 4),
        "normal": np.full((4, 4, 3), [128, 128, 255]),
        "thickness": np.full((4, 4), 128),
        "albedo": np.full((4, 4, 3), 120),
    }
    maps = {name: str(tmp_path / f"{name}.png") for name in rows}
    for name, values in rows.items():
        Image.fromarray(values.astype(np.uint8)).save(maps[name])
    palette = solid_surfaces.validate_palette({
        "weathered": ["787878", 0.5, 0.2, {"edge": [0.8, -0.1, 0.2], "contact": [0.6, 0.1, 0.0]}, 0, 1, 1.0],
        "plain": ["787878", 0.5, 0.2, {}, 0, 1, 1.0],
    })
    out = solid_bake.paint({"maps": maps, "finishes": ["weathered", "plain"], "resolution": 4}, palette)
    assert out["weathered"] is True and out["tint"][0, 0, 0] > 1.2 and out["tint"][3, 0, 0] < 0.6
    np.testing.assert_allclose(out["tint"][:, 2:, :], 1.0, atol=1e-6)
    albedo = np.asarray(Image.open(io.BytesIO(out["albedo"])))[:, :, 0]
    assert albedo[0, 0] > 120 and albedo[3, 0] < 100 and albedo[0, 3] == albedo[3, 3] == 120


# ---------------------------------------------------------------- what the concept shows of a face


def test_a_face_reports_up_to_four_accents_and_a_large_one():
    camera = {"target": [0, 0, 0], "azimuthDeg": 0.0, "elevationDeg": 0.0, "distance": 6.0,
              "image": {"aspect": [256, 256], "scale": 0.3, "offset": [0.5, 0.5]}}
    panel = placement("panel", [0, 0, 0], [2.0, 2.0, 0.25], imageBox=[0.05, 0.05, 0.95, 0.95])

    def seen(*patches) -> list:
        rgb = np.full((256, 256, 3), 115, dtype=np.uint8)
        for (top, bottom, left, right), colour in patches:
            rgb[top:bottom, left:right] = colour
        return surface_evidence.observe(Image.fromarray(rgb), np.ones((256, 256), bool), camera, [panel], lambda: None)["panel"]["+Z"]

    four = seen(((95, 110, 95, 112), [235, 60, 40]), ((95, 110, 140, 157), [40, 220, 60]),
                ((140, 155, 95, 112), [40, 110, 240]), ((140, 155, 140, 157), [240, 200, 30]))
    assert len(four) == 3 + 4  # the main colour and its range come first
    assert len(seen(((95, 123, 92, 164), [235, 120, 20]))) == 3 + 1  # about a third of the face


def test_a_rebuild_keeps_the_colours_seen_in_the_concept_until_the_picture_changes(tmp_path):
    concept = picture(tmp_path / "concept.png")
    body = {"id": "body", "label": "Body", "assembly": "core", "description": "Main body", "details": ["rim"], "material": "coat",
            "placements": [placement("body_1", [0, 0.5, 0], [1, 1, 1])]}
    evidence = {"+Z": ["505a64", 80, 100]}
    state = {
        "assetType": "rigid_assembly", "order": ["body"], "components": {"body": body}, "rebuild": ["body"], "built": {},
        "conceptPath": str(concept), "blockout": {"faceEvidence": {"body_1": evidence}},
        "modulePlan": {"titles": {"core": "Core"}, "capacity": 2, "palette": {"coat": ["445566", 0.5, 0.2, {}, 0, 1, 1]},
                       "conceptSha256": file_digest(concept)},
    }

    def layout():
        job, = module_plan.group_children(state, [{"graph": "build", "key": "body", "title": "Body", "required": True, "input": {"component": body}}])
        return job["input"]["layout"]["body"]

    assert layout()["faceEvidence"] == evidence
    picture(concept, (200, 50, 50))
    assert "faceEvidence" not in layout()


# ---------------------------------------------------------------- material features in the package


def test_every_material_feature_reaches_the_engine_mapping_and_the_godot_project(tmp_path):
    texture = {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}
    leaf = {"name": "Leaf", "alphaMode": "MASK", "alphaCutoff": 0.4, "doubleSided": True,
            "pbrMetallicRoughness": {**texture, "roughnessFactor": 0.6}}
    crystal = {"name": "Crystal", "pbrMetallicRoughness": {**texture, "roughnessFactor": 0.08}, "extensions": {
        "KHR_materials_transmission": {"transmissionFactor": 0.9},
        "KHR_materials_ior": {"ior": 1.52},
        "KHR_materials_volume": {"thicknessFactor": 0.2, "attenuationDistance": 0.5, "attenuationColor": [0.7, 0.9, 1.0]},
        "KHR_materials_clearcoat": {"clearcoatFactor": 0.8, "clearcoatRoughnessFactor": 0.05},
        "KHR_materials_sheen": {"sheenColorFactor": [0.9, 0.85, 0.8], "sheenRoughnessFactor": 0.35},
        "KHR_materials_subsurface": {"subsurfaceFactor": 0.4},
    }}
    size = (0.5, 0.5, 0.5)
    glb = write_glb_parts(tmp_path / "rich.glb", [
        box_part("Leaf", size, (0.0, 0.25, 0.0), material=0),
        box_part("Gem", size, (0.0, 0.25, 0.0), material=1, translation=[1.0, 0.0, 0.0]),
    ], materials=[leaf, crystal], images_png=[make_checker_png(32, 4)])

    raw, features = texture_sets.of_glb(glb, tmp_path / "raw", "model")
    # A cutout must not be taken for a blended material.
    assert {name for name, present in features.items() if present} == {
        "hasAlphaMask", "hasDoubleSided", "hasTransmission", "hasIor", "hasVolume", "hasClearcoat", "hasSheen", "hasSubsurface"}
    sets = {entry["name"]: entry for entry in raw["sets"]}
    assert (sets["Leaf"]["alphaMode"], sets["Leaf"]["doubleSided"]) == ("MASK", True)
    assert sets["Leaf"]["alphaCutoff"] == pytest.approx(0.4)
    found = sets["Crystal"]["features"]
    assert found["ior"] == pytest.approx(1.52) and found["clearcoat"]["factor"] == pytest.approx(0.8)
    assert found["sheen"] is not None and found["subsurface"] is not None

    mapping = {engine: next(m for m in rows if m["name"] == "Leaf") for engine, rows in game_bundle.engine_material_mapping(glb).items()}
    assert (mapping["godot"]["transparency"], mapping["godot"]["cullMode"]) == ("ALPHA_SCISSOR", "cull_disabled")
    assert (mapping["unity"]["alphaClip"], mapping["unity"]["cullMode"]) == (True, "Off")
    assert (mapping["unreal"]["blendMode"], mapping["unreal"]["twoSided"]) == ("BLEND_Masked", True)

    stage = tmp_path / "stage"
    stage.mkdir()
    for level in range(3):
        shutil.copyfile(glb, stage / f"lod{level}.glb")
    (stage / "colliders.json").write_text('{"colliders": []}', encoding="utf-8")
    game_bundle.bundle_project(stage, tmp_path / "godot.zip")
    with ZipFile(tmp_path / "godot.zip") as bundle:
        script = bundle.read("asset.gd").decode("utf-8")
        assert "ALPHA_SCISSOR_THRESHOLD" in script and "render_mode cull_disabled;" in script
        assert json.loads(bundle.read("manifest.json"))["materialMapping"][0]["transparency"] == "ALPHA_SCISSOR"


# ---------------------------------------------------------------- the schema of an answer

CLOSED = {"type": "object", "required": ["buildFrom"], "additionalProperties": False,
          "properties": {"buildFrom": {"type": "string", "enum": ["shape", "mat", "maps"]}}}


@pytest.mark.parametrize("cli, question, schema, enforced", [
    pytest.param("codex", True, CLOSED, True, id="codex"),
    pytest.param("codex", False, CLOSED, False, id="codex-with-tools"),
    pytest.param("claude", True, CLOSED, False, id="another-cli"),
    # Maps with names chosen by the model are open, which the strict mode of codex refuses.
    pytest.param("codex", True, plan.MODULE_SPLIT_SCHEMA, False, id="open-module-split"),
    pytest.param("codex", True, plan.MODULE_SECOND_LOOK_SCHEMA, False, id="open-second-look"),
    pytest.param("codex", True, plan.PLACEMENT_CORRECTION_SCHEMA, False, id="open-placement-correction"),
])
def test_only_codex_without_tools_enforces_a_closed_schema(tmp_path, cli, question, schema, enforced):
    work = tmp_path / "work"
    work.mkdir()
    made = commands.build(FakeStore(tmp_path), cli, f"/bin/{cli}", "plan it", work, tools=(other_programs.MCP_URL, "tok"), question=question, schema=schema)
    command = made.argv
    assert ("--output-schema" in command) is enforced
    assert made.env["ASSETSTUDIO_OUTPUT_SCHEMA"] == str(work / "schema.json")
    assert json.loads((work / "schema.json").read_text(encoding="utf-8")) == schema
    if cli == "codex" and question:
        assert command[command.index("--output-last-message") + 1] == "result.json"
        if enforced:
            assert command[command.index("--output-schema") + 1] == "schema.json"
        else:
            assert json.dumps(schema, ensure_ascii=False, separators=(",", ":")) in made.stdin.decode()


def test_codex_strict_mode_needs_every_object_closed_and_every_field_required():
    def schema(items={"type": "string"}, required=("a", "b"), closed=True):
        inner = {"type": "object", "required": [], "properties": {}, "additionalProperties": not closed}
        return {"type": "object", "required": list(required), "additionalProperties": False, "properties": {
            "a": {"type": "array", **({"items": items} if items else {})}, "b": {"anyOf": [{"type": "null"}, inner]}}}

    assert commands.codex_strict_schema(schema())
    for name, wrong in {"open map": schema(closed=False), "array of anything": schema(items=None), "optional": schema(required=["a"])}.items():
        assert not commands.codex_strict_schema(wrong), name


def test_a_repair_of_an_answer_is_not_bound_to_the_schema_of_the_first(tmp_path, monkeypatch):
    seen = []

    def session(ctx, instruction, work_dir, *, schema=None, **kwargs):
        seen.append(schema)
        return agent.Said('{"bad": 1}' if len(seen) == 1 else '{"buildFrom": "mat"}', Helper("program", "claude", "Claude Code"))

    def check(raw):
        if raw.get("bad"):
            raise Repair("fix", "repair now", plan._check_build_from)
        return plan._check_build_from(raw)

    monkeypatch.setattr(agent, "run_session", session)
    with run_context(FakeStore(tmp_path)) as ctx:
        assert ai.ask(ctx, "pick", check, schema=CLOSED, agent=True).value == {"buildFrom": "mat"}
    assert seen == [CLOSED, None]


# ---------------------------------------------------------------- contacts measured before an expensive rework


@pytest.fixture(scope="module")
def cube(tmp_path_factory):
    path = tmp_path_factory.mktemp("cube") / "box.glb"
    palette = solid_surfaces.validate_palette({"steel": ["606870", 0.4, 0.7]})
    path.write_bytes(solid_surfaces.export_glb(solid_model.construct([["box", "steel", 0, 0, 0, 100, 100, 100]], [1.0, 1.0, 1.0]), palette))
    return {"glbPath": str(path)}


def stacked(top_height: float, embedded: bool = False) -> dict:
    """A cube of one metre, and a smaller one mounted on it whose centre is at `top_height`; 1.3 just touches."""
    return {"base": {"id": "base", "placements": [placement("base_1", [0, 0.5, 0], [1.0, 1.0, 1.0])]},
            "top": {"id": "top", "mountOn": ["base"], "embedIn": ["base"] if embedded else [],
                    "placements": [placement("top_1", [0, top_height, 0], [0.6, 0.6, 0.6])]}}


@pytest.mark.parametrize("height, embedded, conflict", [
    pytest.param(1.3, False, None, id="touching"),
    pytest.param(0.7, False, "penetration", id="sunk"),
    pytest.param(0.7, True, None, id="sunk-as-declared"),
    pytest.param(1.8, False, "mount_gap", id="floating"),
])
def test_a_rework_is_measured_against_its_unchanged_neighbours(cube, height, embedded, conflict):
    parts = stacked(height, embedded)
    module = module_build.dry_run_module_contacts({
        "members": {"top": {"component": parts["top"]}}, "siblingBuilt": {"base": cube},
        "layout": {cid: {"component": part} for cid, part in parts.items()}}, {"top": cube})
    assert module["checkedSiblings"] == ["base"]
    whole = assemble.dry_run_rework({"order": ["base", "top"], "targetLength": 1.6, "components": stacked(1.3), "built": {"base": cube, "top": cube}},
                                    candidate_components={"top": parts["top"]})
    for report in (module, whole):
        assert report["ok"] is (conflict is None)
        assert [(c["kind"], c["member"], c["peer"]) for c in report["conflicts"]] == ([(conflict, "top", "base")] if conflict else [])


def test_a_move_that_makes_parts_collide_is_not_applied(cube):
    state = {"order": ["base", "top"], "targetLength": 1.6, "components": stacked(1.3), "built": {"base": cube, "top": cube},
             "verdict": {"accept": False, "score": 7.0, "missing": [], "placementUpdates": {"top": stacked(0.7)["top"]},
                         "issues": [{"componentId": "top", "from": "placement", "what": "move down"}]}}
    # A refused move must not produce an update or implicitly approve the original.
    with pytest.raises(Problem) as refused:
        assemble.apply_highpoly(state, {"action": "revise", "formValues": {"applyPlacements": True}})
    assert refused.value.status == 422 and refused.value.code == "WORKFLOW_BAD_SELECTION"
    precheck = refused.value.extra["reworkPrecheck"]
    assert precheck["ok"] is False and precheck["conflicts"][0]["kind"] == "penetration"
    assert state["components"] == stacked(1.3) and not state["verdict"]["accept"]


@pytest.mark.parametrize("height, embedded, ok", [(1.3, False, True), (.7, False, False), (.7, True, True),
                                                  (1.8, False, False)])
def test_contacts_are_measured_even_when_every_member_changes(cube, height, embedded, ok):
    state = {"order": ["top", "base"], "targetLength": 1.6, "components": stacked(height, embedded),
             "built": dict.fromkeys(("base", "top"), cube)}
    report = assemble.dry_run_rework(state, changed_ids=state["order"])
    assert report["ok"] is ok and not report["unchangedSiblings"]
    if not ok:
        assert {report["conflicts"][0][k] for k in ("member", "peer")} == {"base", "top"}


def test_contact_regressions_are_compared_by_pair_and_exclude_unchanged_geometry(cube):
    initial = {"kind": "penetration", "member": "a", "peer": "b", "penetrationPct": 12.0}
    original = {**cube, "sha256": file_digest(Path(cube["glbPath"]))}
    before = {"conflicts": [initial]}
    previous = dict.fromkeys("abc", original)
    changed = {key: {"sha256": key} for key in previous}
    assert not assemble.regressed_contacts(before, {"conflicts": [{**initial, "member": "b", "peer": "a"}]},
                                             changed, previous, changed)
    assert assemble.regressed_contacts(before, {"conflicts": [{**initial, "peer": "c"}]},
                                       changed, previous, changed) == {"a", "c"}
    changed["b"] = original
    assert assemble.regressed_contacts(before, {"conflicts": [{**initial, "penetrationPct": 13.0}]},
                                       changed, previous, changed) == {"a"}


def test_a_change_within_the_measuring_tolerance_is_no_worse_contact():
    previous, changed = ({key: {"sha256": key + version} for key in "ab"} for version in ("1", "2"))
    gap = {"kind": "mount_gap", "member": "a", "peer": "b", "gapM": .39, "toleranceM": .11}
    overlap = {"kind": "penetration", "member": "a", "peer": "b", "penetrationPct": 10.14}

    def worse(before, **after):
        return assemble.regressed_contacts({"conflicts": [before]}, {"conflicts": [{**before, **after}]},
                                           ["a"], previous, changed)
    assert not worse(gap, gapM=.3905) and not worse(gap, gapM=.2)
    assert not worse(overlap, penetrationPct=10.15)
    assert worse(gap, gapM=.51) == {"a"} and worse(overlap, penetrationPct=10.7) == {"a"}


# ---------------------------------------------------------------- repeating the delivery for one prototype


@pytest.fixture
def two_prototypes(tmp_path, monkeypatch):
    """The state after the paint step for a master of two parts."""
    def native(store, folder, scene):
        (folder / "source.blend").write_bytes(b"blend-stub")
        return folder / "source.blend"

    monkeypatch.setattr(engineering, "_run", native)
    store = Store(tmp_path / "store")
    palette = solid_surfaces.validate_palette({
        "coat": ["356b99", 0.42, 0.25, {"edge": [0.5, -0.1, 0.2], "contact": [0.4, 0.1, 0.0]}], "trim": ["8d949e", 0.28, 0.78, {}]})
    size = [0.5, 0.5, 0.5]
    state = {
        "name": "DualPart", "order": ["part_a", "part_b"], "targetLength": 1.8, "inputKind": "concept", "assetType": "rigid_assembly",
        "platform": "pc", "engines": ["generic"], "budget": {"source": "user", "maxTriangles": 2400, "category": "medium_prop"},
        "modulePlan": {"titles": {"mod": "Module"}, "palette": palette, "surfaceProfile": finish_layers.PROFILE},
        "components": {}, "built": {},
    }
    for cid, x, kind in (("part_a", -0.6, "cylinder"), ("part_b", 0.6, "box")):
        recipe = {"size": size, "density": 1024, "tileSize": 512, "purpose": "highpoly", "palette": palette,
                  "constructionVersion": module_lods.CONSTRUCTION_VERSION,
                  "solids": [[kind, "coat", 0, 0, 0, 100, 100, 100, {"bevel": 4, "rim": "trim"}]]}
        glb, construction = tmp_path / f"{cid}.glb", tmp_path / f"{cid}.json"
        glb.write_bytes(solid_surfaces.export_glb(module_lods.detail_shells(recipe), palette, tile_size=512))
        construction.write_text(json.dumps(recipe), encoding="utf-8")
        state["built"][cid] = {
            "glbPath": str(glb), "sha256": file_digest(glb), "constructionPath": str(construction),
            "constructionSha256": file_digest(construction), "backend": "procedural", "checks": {"ok": True, "issues": []}}
        state["components"][cid] = {"id": cid, "label": cid, "assembly": "mod", "material": "coat trim",
                                    "placements": [placement(f"{cid}_1", [x, 0.25, 0.0], size)]}
    with run_context(store) as ctx:
        for step in (assemble.join, ds.arc, ds.retopo, game_surface.low_uv, ds.bake, game_surface.paint):
            ctx.node_id = step.__name__
            state.update(step(state))
    assert state["low"]["method"] == "analytic"
    return store, state


def test_a_fault_in_one_prototype_leaves_the_files_of_the_others_alone(two_prototypes, monkeypatch):
    store, state = two_prototypes
    before = {"uv": state["lowUV"]["prototypes"]["part_a"], "bake": state["baked"]["prototypes"]["part_a"],
              "paint": state["baked"]["paintedPrototypes"]["part_a"]}
    calls = []
    for module, name in ((game_surface, "_atlas"), (game_surface, "_projection"), (solid_bake, "paint")):
        original = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *args, name=name, original=original: calls.append(name) or original(*args))

    def refine(recipes, meshes, copies, limit, check):
        assert set(recipes) == {"part_b"}
        recipes["part_b"] = {**recipes["part_b"], "resolutions": {"0": 1}}
        meshes["part_b"] = module_lods.detail_shells(recipes["part_b"])
        return {"part_b": {"repaired": True, "reason": "refined"}}

    monkeypatch.setattr(sample_repair, "refine", refine)
    state.update(qaRound=1, qa={"passed": False, "faults": [{"part": "part_b_1", "fix": "retopo", "reason": "thin_edge"}]})
    with run_context(store) as ctx:
        ctx.node_id = "again"
        state.update(ds.retopo(state))
        assert state["low"]["method"] == "analytic" and state["low"]["changedPrototypes"] == ["part_b"]
        for step, key in ((game_surface.low_uv, "lowUV"), (ds.bake, "baked"), (game_surface.paint, "baked")):
            state.update(step(state))
            assert (state[key]["reusedPrototypes"], state[key]["recomputedPrototypes"]) == (["part_a"], ["part_b"]), step.__name__
    assert calls == ["_atlas", "_projection", "paint"]
    uv, bake, paint = (state["lowUV"]["prototypes"]["part_a"], state["baked"]["prototypes"]["part_a"],
                       state["baked"]["paintedPrototypes"]["part_a"])
    assert all(uv[key] == before["uv"][key] for key in ("path", "sha256", "prototypeGlbPath", "prototypeGlbSha256"))
    assert (bake["maps"], bake["hashes"]) == (before["bake"]["maps"], before["bake"]["hashes"])
    assert paint["glbPath"] == before["paint"]["glbPath"]
    for path, digest in ((uv["path"], uv["sha256"]), (uv["prototypeGlbPath"], uv["prototypeGlbSha256"]), (paint["glbPath"], before["paint"]["sha256"])):
        assert file_digest(Path(path)) == digest
    assert Path(state["baked"]["path"]).is_file()


def test_parts_that_were_baked_stay_when_a_later_one_fails(two_prototypes, monkeypatch):
    store, state = two_prototypes
    before = state["baked"]["prototypes"]
    low = {k: v for k, v in state["low"].items() if k != "changedPrototypes"}
    state = {**{k: v for k, v in state.items() if k != "baked"}, "low": low}
    baked, first_done, broken = [], threading.Event(), [True]
    original = game_surface._projection
    names = {row["sha256"]: cid for cid, row in state["lowUV"]["prototypes"].items()}

    def projection(ctx, source, target, rec, row, *args):
        cid = names[row["sha256"]]
        baked.append(cid)
        if cid == "part_b" and broken:
            broken.pop()
            assert first_done.wait(60)
            raise MemoryError
        return original(ctx, source, target, rec, row, *args)

    def digest(path):
        first_done.set()
        return file_digest(path)

    monkeypatch.setattr(game_surface, "_projection", projection)
    monkeypatch.setattr(game_surface, "file_digest", digest)
    monkeypatch.setattr(game_surface.os, "process_cpu_count", lambda: 8, raising=False)

    def bake():
        with run_context(store, receipts=True) as ctx:
            ctx.node_id = "bake_again"
            return game_surface.project(state, ctx, state["baked_from"])["baked"]["prototypes"]

    state["baked_from"] = Path(state["repaired"]["path"]) if state.get("repaired") else Path(state["master"]["path"])
    with pytest.raises(MemoryError):
        bake()
    assert sorted(baked) == ["part_a", "part_b"]
    done = bake()
    assert sorted(baked) == ["part_a", "part_b", "part_b"]
    assert {cid: row["hashes"] for cid, row in done.items()} == {cid: row["hashes"] for cid, row in before.items()}
    Path(done["part_a"]["maps"]["normal"]).unlink()
    assert bake()["part_a"]["hashes"] == before["part_a"]["hashes"] and baked[-1] == "part_a"


def test_intermediate_files_are_linked_when_possible_and_pruned_only_when_unused(tmp_path, monkeypatch):
    source = tmp_path / "source.glb"
    source.write_bytes(b"immutable")
    assert game_surface.link_or_copy(source, tmp_path / "linked.glb") == "hardlink"
    assert os.path.samefile(source, tmp_path / "linked.glb")

    def other_volume(a, b):
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "link", other_volume)
    assert game_surface.link_or_copy(source, tmp_path / "copied.glb") == "copy"
    assert (tmp_path / "copied.glb").read_bytes() == b"immutable"

    names = ("old.npy", "old.glb", "master.glb", "manifest.json")
    for name in names:
        (tmp_path / name).write_bytes(b"0" * 128)
    report = ds.prune_superseded_intermediates([tmp_path / name for name in names], keep=[tmp_path / "master.glb"])
    assert report["bytesFreed"] == 256 and [(tmp_path / name).exists() for name in names] == [False, False, True, True]


# ---------------------------------------------------------------- the structure type of a model


@pytest.mark.parametrize("prompt, name", [
    ("A heroic knight character with flowing hair and armor", "hero_character"),
    ("NOT a rigid machine, a lush green tree with leafy branches and ferns", "oak_foliage_tree"),
])
def test_the_structure_type_is_never_read_from_the_prompt_or_the_name(tmp_path, prompt, name):
    store = Store(tmp_path / "store")
    given = {"conceptPath": str(picture(tmp_path / f"{name}.png")), "prompt": prompt, "name": name}
    for asset_type in (None, "rigid_assembly"):  # without one it stays open for the planner
        prepared = model_3d.prepare(store, {**given, **({"assetType": asset_type} if asset_type else {})})
        with run_context(store):
            state = plan.intake(prepared)
        assert prepared["assetType"] == state["assetType"] == asset_type
    assert ds._store_category(state) == "scene_prop"
    with pytest.raises(Problem) as error:
        model_3d.prepare(store, {**given, "assetType": "guessed_type"})
    assert error.value.code == "WORKFLOW_BAD_INPUT"


def test_a_character_is_planned_as_one_mesh_and_not_as_modules(tmp_path, monkeypatch):
    store = Store(tmp_path / "store")
    state = model_3d.prepare(store, {"conceptPath": str(picture(tmp_path / "concept.png")), "prompt": "a metal box crate", "name": "box_crate",
                                     "assetType": "organic_character"})
    assert "module" in model_3d._inactive_graphs(state)
    body = {"id": "body", "label": "Body", "assembly": "main", "description": "Continuous body", "details": ["head"], "material": "cloth", "formType": "organic", "drawingMethod": "picture",
            "embedIn": [], "thin": False, "inferred": [], "placements": [placement("body_1", [0, 0.9, 0], [0.6, 1.8, 0.4])]}
    install_cli(monkeypatch, [json.dumps({"title": "Body", "visibleKinds": 1, "targetLength": 1.8,
                                          "category": "character", "includeColliders": False,
                                          "notes": "", "parts": [body]}), json.dumps({"missing": []})])
    with run_context(store) as ctx:
        for step in (plan.intake, plan.split):
            ctx.node_id = step.__name__
            state = {**state, **step(state)}
        job, = plan.part_children(state)
    assert state["modulePlan"] is None and state["assetType"] == "organic_character"
    assert job["graph"] == "build" and job["input"]["assetType"] == "organic_character"


@pytest.fixture
def inspected(tmp_path, monkeypatch):
    """The state before `qa` of a model that is its own LODs; every check that needs Blender or a render passes."""
    monkeypatch.setattr(ds, "_run_export_roundtrip_probe", same_after_export)
    monkeypatch.setattr(ds.material_process, "run_light_check", even_light)
    for check in ("levels", "collision"):
        monkeypatch.setattr(ds.delivery_checks, check, lambda *a, **kw: {"passed": True, "defects": []})

    def state(model: Path, part: dict, **given) -> dict:
        folder = tmp_path / "lods"
        folder.mkdir()
        levels, count = [], len(part["faces"])
        for number in range(3):
            path = shutil.copyfile(model, folder / f"lod{number}.glb")
            levels.append({"level": number, "path": str(path), "sha256": file_digest(path), "triangles": count, "target": count})
        paths = [level["path"] for level in levels]
        hull = {"name": part["name"], "nodeIndex": 0, "points": part["positions"].tolist(), "matrix": np.eye(4).flatten().tolist()}
        return {"engines": ["generic"], "lods": {"dir": str(folder), "lod0Path": paths[0], "paths": paths, "levels": levels},
                "colliders": {"colliders": [hull]}, **given}

    return state


def failing(error: Exception):
    def run(*args, **kwargs):
        raise error

    return run


NO_BONES = {"pass": False, "skeletonKind": "none", "boneCount": 0, "issues": [{"severity": "error", "code": "NO_ARMATURE"}]}
SKINNED = {"pass": True, "skeletonKind": "Humanoid", "boneCount": 52, "issues": []}


@pytest.mark.parametrize("report, status", [(NO_BONES, "needs_rigging"), (SKINNED, "ready")], ids=["no-bones", "skinned"])
def test_a_character_is_delivered_with_a_report_about_its_skeleton(tmp_path, monkeypatch, inspected, report, status):
    monkeypatch.setattr(engineering, "imported", lambda *a, **kw: {})
    store = Store(tmp_path / "store")
    body = box_part("Body", (0.3, 0.3, 0.3), (0.0, 0.15, 0.0), subdiv=2, material=0)
    model = write_glb_parts(tmp_path / "body.glb", [body], images_png=[make_checker_png(1024, 8)])
    asked = []
    monkeypatch.setattr(rig_linter, "diagnose_asset", lambda store, asset, fps=30: asked.append(asset) or report)
    state = {"name": "HeroCharacter", "assetType": "organic_character", "bestAssembly": {"glbPath": str(model)},
             "budget": {"category": "character", "platform": "pc", "maxTriangles": 12000}}
    with run_context(store) as ctx:
        state |= ds.arc(state)
        state |= inspected(model, body)
        ctx.node_id = "qa"
        state |= ds.qa(state)
        package = ds.pack({**state, "passed": True})["package"]
        # The type decides, and not the name.
        assert "rigReport" not in ds.qa({**state, "assetType": "rigid_assembly"}) and len(asked) == 1
        # What the program could not find out is not told about the skeleton.
        monkeypatch.setattr(rig_linter, "diagnose_asset", failing(TimedOut("too slow")))
        with pytest.raises(TimedOut):
            ds.qa(state)
        monkeypatch.setattr(rig_linter, "diagnose_asset", failing(NotInstalled("no Blender")))
        unknown = ds.qa(state)["qa"]
        assert not unknown["passed"] and unknown["notRun"] == [{"check": "rig_handoff", "reason": "no Blender"}]
    # A character without bones is a finished model: the skeleton is made later.
    assert state["qa"]["passed"] is True, state["qa"]
    assert bool(state["qa"]["checks"]["rig_handoff"].get("nonFatal")) is (status != "ready")
    rig = state["rigReport"]
    assert (rig["status"], rig["needsRigging"], rig["motionStudioReady"]) == (status, status != "ready", status == "ready")
    assert rig["boneCount"] == report["boneCount"]
    manifest = json.loads(Path(package["manifestPath"]).read_text(encoding="utf-8"))
    assert manifest["assetType"] == "organic_character" and manifest["deliverySpec"]["category"] == "character"
    assert manifest["rigReport"]["motionStudioReady"] is (status == "ready")
    for asset in (state["master"]["assetId"], package["assetId"]):
        assert store.asset(asset)["category"] == "rigged_char" and "character" in store.asset(asset)["tags"]


def test_an_alpha_cutout_finish_becomes_a_two_sided_masked_material(tmp_path):
    cutout = {"alphaMode": "MASK", "alphaCutoff": 0.45, "doubleSided": True}
    palette = solid_surfaces.validate_palette({
        "leaf": ["3b8a3e", 0.65, 0.0, {}, 0, 1.0, 1.0, cutout], "named": {"color": "2f7333", "roughness": 0.7, "metallic": 0.0, **cutout}})
    assert [solid_surfaces.palette_render_flags(palette[key]) for key in ("leaf", "named")] == [cutout, cutout]
    path = tmp_path / "leaf.glb"
    path.write_bytes(solid_surfaces.export_glb(solid_model.construct([["box", "leaf", 0, 0, 0, 100, 100, 100]], [0.5, 0.5, 0.5]), palette))
    material = _load_glb(path).gltf["materials"][0]
    assert {key: material[key] for key in cutout} == {**cutout, "alphaCutoff": pytest.approx(0.45)}
    # The material carries the whole palette entry, so its key matches the texture pages and the master scene.
    entry = material["extras"]["studioTile"]["parameters"]
    assert entry == palette["leaf"] and material_source.material_key(entry) == material_source.material_key(palette["leaf"])
    assert not stage_quality.check_uvs(path)["defects"]


@pytest.mark.parametrize("asset_type, status", [("cutout_foliage", "passed"), ("rigid_assembly", "failed")])
def test_only_foliage_may_consist_of_open_cards(tmp_path, inspected, asset_type, status):
    # An upright card and one that leans over; both carry the upward normals of the canopy.
    points = np.array([[-0.3, 0, 0], [0.3, 0, 0], [0.3, 0.6, 0], [-0.3, 0.6, 0],
                       [-0.25, 0.25, -0.25], [0.25, 0.25, -0.25], [0.25, 0.35, 0.25], [-0.25, 0.35, 0.25]], dtype=np.float32)
    uvs = np.array([[x + dx, y] for x in (0.05, 0.55) for dx, y in ((0, 0.05), (0.4, 0.05), (0.4, 0.95), (0, 0.95))], dtype=np.float32)
    cards = {"name": "Leaves", "positions": points, "normals": np.tile(np.array([0, 1, 0], np.float32), (8, 1)), "uvs": uvs, "material": 0,
             "faces": np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.uint32)}
    leaf = {"name": "Leaf", "alphaMode": "MASK", "alphaCutoff": 0.45, "doubleSided": True, "pbrMetallicRoughness": {
        "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.65}}
    model = write_glb_parts(tmp_path / "cards.glb", [cards], materials=[leaf], images_png=[make_checker_png(128, 4)])
    with run_context(Store(tmp_path / "store")):
        qa = ds.qa(inspected(model, cards, name="FernBush", assetType=asset_type,
                             budget={"category": "small_prop", "platform": "pc", "maxTriangles": 2000}))["qa"]
    topology = qa["checks"]["topology"]
    assert topology["status"] == status and topology["report"]["metrics"]["boundaryEdges"] > 0
    assert any("closed_watertight" in defect for defect in topology["report"]["defects"]) is (status == "failed")
