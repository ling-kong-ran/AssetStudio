"""What ships with the app (core_daemon/presets/bundled) works signed out and offline, and stands in for a cloud preset of
the same id."""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from core_daemon import agent_skills, model_library, motion_edit, motion_library, skill_store, vfx_library
from core_daemon.api import create_app
from core_daemon.presets import asset_checks, library, paid_export, store as preset_store
from core_daemon.store import Problem, Store
from core_daemon.vfx import gas
from core_daemon.vfx.compile import compile_design

TOKEN = "bundled-presets-token-0123456789abcdef"
LOCALES = {"zh-CN", "en", "ja", "ko", "de", "fr", "es", "pt-BR", "ru", "it", "tr", "pl"}
EFFECTS = [e["slug"] for e in preset_store.bundled(vfx_library.FAMILY).values()]
MOTIONS = [e["slug"] for e in preset_store.bundled("motion").values()]


@pytest.fixture()
def signed_out(tmp_path: Path, monkeypatch) -> Store:
    store = Store(tmp_path / "data")
    preset_store.configure(store=store, root=None, client=None, cache_limit=None, pinned=True)
    monkeypatch.setattr(preset_store, "_client", lambda: None)  # no cloud at all
    return store


def check_adapted_sources(folder, source):
    """A modified clip can be distributed under a different licence from its source performance."""
    assert source["author"] and source["source"] and source["license"] == "Apache-2.0"
    performance, rig = source["adaptedMotion"], source["skeleton"]
    assert performance["license"] == "CC0-1.0" and performance["author"] == "Quaternius"
    assert performance["clips"] and all(performance["clips"]) and performance["url"]
    assert rig["author"] and rig["source"] and rig["license"] == "Apache-2.0"
    assert (folder / rig["licenseFile"]).read_bytes() == (Path("bridges/mannequins") / "LICENSE-MHR.txt").read_bytes()


def test_every_bundled_motion_is_free_has_its_source_licence_and_is_complete() -> None:
    entries = preset_store.bundled("motion")
    assert len(entries) >= 12
    for asset_id, entry in entries.items():
        folder = preset_store.BUNDLED / "motion" / entry["slug"]
        doc = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        assert folder.name == entry["slug"] and asset_id == f"motion.{entry['slug']}"
        source, meta = doc["provenance"], doc["meta"]
        assert doc["tier"] == "free" and source["license"] == meta["license"]
        assert source["sourcePack"] == meta["sourcePack"] and source["sourceClip"] == meta["sourceClip"]
        if "motionDesign" in meta:
            assert source["license"] == "Apache-2.0" and source["source"]
            assert source["skeleton"]["license"] == "CC0-1.0" and source["skeleton"]["author"] == "Quaternius"
        elif "adaptedMotion" in source:
            check_adapted_sources(folder, source)
        else:
            assert source["license"] == "CC0-1.0" and source["author"] == "Quaternius"
        assert set(doc["i18n"]) >= LOCALES and all(doc["i18n"][k]["name"] for k in LOCALES)
        assert doc["meta"]["motionCategory"] in ("locomotion", "combat", "interact") and doc["meta"]["skeletonStandard"]
        assert (folder / "payload.glb").read_bytes()[:4] == b"glTF" and (folder / "thumb.png").read_bytes()[:4] == b"\x89PNG"


@pytest.mark.parametrize("slug", MOTIONS)
def test_a_bundled_motion_turns_every_joint_in_its_declared_standard_thirty_times_a_second(slug: str) -> None:
    entry = preset_store.bundled("motion")[f"motion.{slug}"]
    doc = motion_edit._load_glb(motion_library.load_preset_glb_bytes(slug))
    standard = entry["meta"]["skeletonStandard"]
    bones = motion_edit.resolve_rig_map(doc.gltf, candidate_nodes=motion_edit._collect_skin_joints(doc.gltf),
                                        skeleton_standard=standard).slot_map
    assert bones.keys() == motion_edit.SKELETON_STANDARD_MAPS[standard].keys()
    assert len(set(bones.values())) == len(bones)
    animation, = doc.gltf["animations"]
    assert animation["name"] == entry["meta"]["sourceClip"]
    turned, widest = set(), 0.0
    for channel in animation["channels"]:
        keys = animation["samplers"][channel["sampler"]]
        times, values = (motion_edit._read_accessor(doc, keys[end]) for end in ("input", "output"))
        assert np.isfinite(values).all() and np.allclose(np.diff(times.ravel()), 1 / 30, atol=1e-4)
        if channel["target"]["path"] == "rotation":
            assert np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-3)
            turned.add(channel["target"]["node"])
            widest = max(widest, 1 - np.abs(values @ values[0]).min())
    assert turned >= set(bones.values()) and widest > 1e-4


def test_adapted_clips_keep_their_own_licence_and_original_hand_animation(signed_out):
    for entry in preset_store.bundled("motion").values():
        meta = entry["meta"]
        if "motionDesign" in meta or meta["license"] == "CC0-1.0":
            continue
        asset = motion_library.generate_preset_motion(signed_out, entry["slug"])["asset"]
        how = signed_out.history(asset["id"])[0]["operation"]
        assert (how["kind"], how["license"]) == ("motion_preset", meta["license"])
        assert asset["skeletonStandard"] == meta["skeletonStandard"]
        if not meta["defaultHandPoses"]:
            assert how["leftHandPose"] is None and how["rightHandPose"] is None
            assert signed_out.read_asset_bytes(asset["id"], purpose="internal") == preset_store.open(entry["id"])


def test_signed_out_and_offline_they_list_preview_and_join_the_library(signed_out: Store) -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(create_app(signed_out, TOKEN)) as api:
        listed = {p["id"]: p for p in api.get("/production/presets?family=motion", headers=headers).json()["presets"]}
        assert listed and all(p["bundled"] and p["state"] == "ready" and p["access"] == "granted" for p in listed.values())
        for figure in ("female", "male"):
            shown = api.get(f"/production/motion/presets/run_cycle/preview?mannequin={figure}", headers=headers)
            assert shown.status_code == 200 and shown.content[:4] == b"glTF"
        assert api.get(f"/production/presets/{listed['run_cycle']['assetId']}/thumbnail", headers=headers).status_code == 200
        assert preset_store.start_download("motion.run_cycle") == {"state": "ready"}
    made = motion_library.generate_preset_motion(signed_out, "sword_idle")["asset"]
    assert made["motionCategory"] == "combat" and signed_out.asset(made["id"])
    # Without a word about the hands each gets the pose the clip was recorded with.
    how = signed_out.history(made["id"])[0]["operation"]
    assert (how["kind"], how["leftHandPose"], how["rightHandPose"]) == ("cc0_preset", "relaxed", "weapon_grip")
    assert not preset_store.is_paid_preset("motion.run_cycle")


def test_everything_else_still_needs_an_account(signed_out: Store) -> None:
    for family in ("motion", "model"):
        for use in (preset_store.get, preset_store.open, preset_store.check):
            with pytest.raises(Problem) as err:
                use(f"{family}.not_in_the_app")
            assert err.value.code == "AUTH_REQUIRED"
        assert preset_store.catalog(family) == list(preset_store.bundled(family).values())


def test_the_cloud_adds_its_motions_but_not_a_second_copy_of_a_bundled_one(signed_out: Store, monkeypatch) -> None:
    drop = {"presetSlug": "only_in_the_cloud"}
    whole = {**preset_store.bundled("motion")["motion.walk_cycle"]["meta"], "drop": drop}
    cloud = [{"id": f"motion.{slug}", "slug": slug, "tier": "paid", "price": 30, "access": "login", "i18n": {}, "meta": meta}
             for slug, meta in (("walk_cycle", whole), ("only_in_the_cloud", whole), ("half_an_entry", {"duration": 1.0}))]
    monkeypatch.setattr(preset_store, "_fetch_public_catalog", lambda *a, **k: {"items": cloud})
    monkeypatch.setattr(preset_store, "_fetch_catalog", lambda *a, **k: {"items": cloud})
    for signed_in in (False, True):
        monkeypatch.setattr(preset_store, "_token", lambda: "t" if signed_in else None)
        found = library.listing("motion")
        listed = found["presets"]
        assert found["skipped"] == 1
        rows = {p["id"]: p for p in listed}
        assert len(rows) == len(listed) == len(preset_store.bundled("motion")) + 1
        assert rows["walk_cycle"]["bundled"] and rows["walk_cycle"]["tier"] == "free"
        extra = rows["only_in_the_cloud"]
        assert (extra["bundled"], extra["tier"], extra["price"], extra["drop"]) == (False, "paid", 30, drop)


class _Cloud:
    """Counts what is asked of it and always answers `status`."""

    def __init__(self, status: int) -> None:
        self.status, self.asked = status, []

    def get(self, path: str, **_: object) -> httpx.Response:
        self.asked.append(path)
        return httpx.Response(self.status, json={"items": []})


def test_a_list_during_which_the_session_ends_is_the_one_without_an_account(signed_out: Store, monkeypatch) -> None:
    token, whole = ["ended"], preset_store.bundled("motion")["motion.walk_cycle"]["meta"]

    class Cloud:
        def get(self, path: str, **_: object) -> httpx.Response:
            if path.startswith("/public"):
                return httpx.Response(200, json={"items": [{"id": "motion.for_all", "slug": "for_all", "tier": "free", "i18n": {}, "meta": whole}]})
            token[0] = None  # what a refused session does
            return httpx.Response(401, json={})

    monkeypatch.setattr(preset_store, "_client", Cloud)
    monkeypatch.setattr(preset_store, "_token", lambda: token[0])
    assert "for_all" in {row["id"] for row in library.listing("motion")["presets"]}


def test_previewing_one_never_asks_the_cloud(signed_out: Store, monkeypatch) -> None:
    cloud = _Cloud(503)
    monkeypatch.setattr(preset_store, "_client", lambda: cloud)
    with TestClient(create_app(signed_out, TOKEN)) as api:
        for preset in ("run_cycle", "sword_slash", "run_cycle"):
            shown = api.get(f"/production/motion/presets/{preset}/preview?mannequin=female",
                            headers={"Authorization": f"Bearer {TOKEN}"})
            assert shown.status_code == 200
        listed = api.get("/production/presets?family=motion&bundledOnly=true", headers={"Authorization": f"Bearer {TOKEN}"}).json()
        assert {p["assetId"] for p in listed["presets"]} == set(preset_store.bundled("motion"))
        assert api.post("/production/motion/preset", json={"presetId": "run_cycle"},
                        headers={"Authorization": f"Bearer {TOKEN}"}).status_code < 300
    motion_library.generate_preset_motion(signed_out, "run_cycle")
    assert cloud.asked == []


@pytest.mark.parametrize("family", ["motion", "model"])
def test_a_cloud_without_an_answer_is_not_asked_again_at_once(signed_out: Store, monkeypatch, family: str) -> None:
    cloud, clock = _Cloud(503), [1000.0]
    monkeypatch.setattr(preset_store, "_client", lambda: cloud)
    monkeypatch.setattr(preset_store, "_now", lambda: clock[0])
    preset_store.public_catalog(family)
    preset_store.public_catalog(family)
    assert len(cloud.asked) == 1
    preset_store.public_catalog(family, refresh=True)  # asked for by the user
    assert len(cloud.asked) == 2
    clock[0] += preset_store.RETRY_OFFLINE + 1
    cloud.status = 200
    preset_store.public_catalog(family)
    assert len(cloud.asked) == 3


@pytest.mark.parametrize("slug", EFFECTS)
def test_an_effect_passes_what_a_cloud_preset_has_to_pass(slug):
    folder = preset_store.BUNDLED / vfx_library.FAMILY / slug
    doc = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    payload, = folder.glob("payload.*")
    asset_checks.check_vfx_asset(payload.read_bytes(), doc["meta"], doc["i18n"], thumbnail=(folder / "thumb.png").is_file())


@pytest.mark.parametrize("slug", EFFECTS)
def test_without_account_and_network_an_effect_is_listed_opened_placed_and_exported(signed_out, slug):
    web = TestClient(create_app(signed_out, TOKEN), headers={"Authorization": "Bearer " + TOKEN})
    row = next(r for r in web.get("/production/presets?family=vfx").json()["presets"] if r["id"] == slug)
    assert (row["tier"], row["price"], row["access"], row["state"]) == ("free", 0, "granted", "ready")
    assert web.get(f"/production/presets/{row['assetId']}/thumbnail").content[:4] == b"\x89PNG"
    opened = web.get(f"/production/vfx/presets/{slug}/preview").json()
    graph = web.get(f"/production/vfx/presets/{slug}/design").json()["graph"]
    # Not a preview that has to be unlocked: the user may keep and export it.
    assert opened["previewOnly"] is False and opened["graph"] == graph
    command = vfx_library.place_command(row["assetId"])
    assert command["vfx"] == graph and "originPreset" not in command
    grant = paid_export.authorize_export(signed_out, target="vfx_godot", vfx_items=[{"assetId": row["assetId"], "graph": graph}])
    assert not grant.contains_paid and grant.manifest_fields() == {"licence": "commercial", "licenceUntil": "perpetual"}


def test_every_skill_has_a_name_and_a_sentence_for_people_in_every_language() -> None:
    entries = preset_store.bundled(agent_skills.FAMILY)
    assert entries
    for language in LOCALES | {"zh-TW"}:
        texts = [entry["i18n"][language] for entry in entries.values()]
        assert all(set(text) == {"name", "description"} and all(text.values()) for text in texts)
        assert len({text["name"] for text in texts}) == len(texts)  # told apart by the name alone
    for asset_id, entry in entries.items():
        assert entry["meta"] == {"version": 1} and not entry["thumbUrl"]
        files = preset_store.bundled_files(asset_id)
        assert "SKILL.md" in files and all(name.endswith(".md") and data for name, data in files.items())


def test_the_list_of_skills_is_a_list_of_finished_assets(signed_out: Store, monkeypatch) -> None:
    """/production/presets has them under their translated names, /production/skills, which the settings pane reads, under
    the names and descriptions agents know, both in the same state. The cloud has no family of skills and is not asked."""
    cloud = _Cloud(422)
    monkeypatch.setattr(preset_store, "_client", lambda: cloud)
    official = (agent_skills.skills_root() / "assetstudio-sfx" / "SKILL.md").read_text(encoding="utf-8")
    skill_store.save_override(signed_out, "assetstudio-sfx", "SKILL", official + "\nMy own way.\n")
    web = TestClient(create_app(signed_out, TOKEN), headers={"Authorization": "Bearer " + TOKEN})
    for signed_in in (False, True):
        monkeypatch.setattr(preset_store, "_token", lambda: "t" if signed_in else None)
        listed = web.get("/production/presets?family=skill").json()
        pane = {skill["name"]: skill for skill in web.get("/production/skills").json()["skills"]}
        assert listed["skipped"] == 0 and list(pane) == [row["id"] for row in listed["presets"]]
        for row in listed["presets"]:
            skill = pane[row["id"]]
            text = (agent_skills.skills_root() / row["id"] / "SKILL.md").read_text(encoding="utf-8")
            assert skill.pop("description") == agent_skills.parse_frontmatter(text)[0]["description"]
            assert skill.pop("name") == row["id"]
            assert set(skill) == {"version", "source", "modified", "updateAvailable", "chapters"}
            assert skill == {key: row[key] for key in skill}
    assert cloud.asked == []
    rows = {row["id"]: row for row in listed["presets"]}
    assert set(rows) == {path.name for path in agent_skills.skills_root().iterdir()}
    row = rows["assetstudio-sfx"]
    assert (row["assetId"], row["name"], row["state"], row["thumb"]) == ("skill.assetstudio-sfx", "音效", "ready", False)
    assert (row["version"], row["source"], row["modified"], row["updateAvailable"]) == (1, "bundled", True, False)
    assert {c["id"]: c["modified"] for c in row["chapters"]} == {"SKILL": True, "design": False}
    assert not rows["assetstudio-vfx"]["modified"]
    no_picture = web.get("/production/presets/skill.assetstudio-sfx/thumbnail")
    assert no_picture.status_code == 404 and no_picture.json()["code"] == "NO_THUMBNAIL"


@pytest.mark.parametrize("slug", EFFECTS)
def test_an_effect_brings_the_gas_it_shows_and_no_other(slug, tmp_path, monkeypatch):
    def simulate(run):
        raise AssertionError("simulated on the computer of the user")

    monkeypatch.setattr(gas, "_library", [SimpleNamespace(root=tmp_path)])
    monkeypatch.setattr(gas, "simulate", simulate)
    folder = preset_store.BUNDLED / vfx_library.FAMILY / slug
    payload, = folder.glob("payload.*")
    design = vfx_library.parse_payload(payload.read_bytes())
    names = compile_design(design).header["gases"]
    fluids = {layer["id"]: gas.name_of(gas.job(layer["size"], layer["field"])) for layer in design["layers"]
              if layer["kind"] == "volume" and layer["field"]["type"] == "simulated"}
    moving = {fluids[layer["carriedBy"]] for layer in design["layers"] if layer.get("carriedBy")}  # their speed is needed as well
    assert {path.name for path in folder.glob("gas/*")} == {f"{name}{gas.PNG}" for name in names} | {f"{name}{gas.FLOW}" for name in moving}
    assert gas.missing(names) == []
    for name in names:
        entry = gas.known(name)
        x, y, z = entry["size"]
        with Image.open(io.BytesIO(gas.png(name))) as picture:
            assert picture.size == (x * z, y * entry["frames"])
    assert not list(tmp_path.iterdir())


@pytest.fixture
def shipped(tmp_path, monkeypatch):
    """Puts assets in the place of what ships with the app."""
    root = tmp_path / "shipped"
    root.mkdir()
    monkeypatch.setattr(preset_store, "BUNDLED", root)

    def put(asset_id, payload=b"{}", **change):
        family, slug = asset_id.split(".")
        (root / family / slug).mkdir(parents=True)
        doc = {"slug": slug, "family": family, "tier": "free", "meta": {}, "i18n": {"zh-CN": {"name": "名", "description": "述"}}, **change}
        (root / family / slug / "meta.json").write_text(json.dumps(doc), encoding="utf-8")
        (root / family / slug / "payload.bin").write_bytes(payload)
        (root / family / slug / "thumb.png").write_bytes(b"picture of " + slug.encode())

    return put


@pytest.mark.parametrize("family", ["model", "motion", "vfx", "workflow"])
def test_every_family_is_answered_for_in_the_same_way(shipped, signed_out, family):
    asset_id = f"{family}.mine"
    shipped(asset_id, b"the content")
    assert [e["id"] for e in preset_store.catalog(family)] == [e["id"] for e in preset_store.public_catalog(family)] == [asset_id]
    assert preset_store.catalog("other") == []
    assert preset_store.get(asset_id)["state"] == "ready" and preset_store.check(asset_id)["access"] == "granted"
    assert preset_store.open(asset_id) == preset_store.open_preview(asset_id) == b"the content"
    assert preset_store.thumbnail(asset_id) == b"picture of mine"
    assert preset_store.start_download(asset_id) == {"state": "ready"} and not preset_store.is_paid_preset(asset_id)
    with pytest.raises(Problem) as refused:
        preset_store.unlock(asset_id)
    assert refused.value.code == "NOTHING_TO_UNLOCK"


@pytest.mark.parametrize("family", ["motion", "vfx"])
def test_bundled_changes_while_running(shipped, family, tmp_path):
    first, second = f"{family}.one", f"{family}.two"
    assert not preset_store.bundled(family)
    shipped(first)
    assert list(preset_store.bundled(family)) == [first]
    shipped(second)
    assert set(preset_store.bundled(family)) == {first, second}
    place = preset_store.BUNDLED / family / "one"
    (place / "thumb.png").unlink()
    meta = place / "meta.json"
    doc = json.loads(meta.read_text(encoding="utf-8"))
    doc["meta"]["version"] = 2
    meta.write_text(json.dumps(doc), encoding="utf-8")
    preset_store.invalidate_catalog()
    updated = preset_store.bundled(family)[first]
    assert updated["thumbUrl"] is None and updated["meta"]["version"] == 2
    place.rename(tmp_path / "removed")
    assert list(preset_store.bundled(family)) == [second]


@pytest.mark.parametrize("change", [{"tier": "paid"}, {"slug": "another"}, {"family": "motion"}])
def test_what_is_not_free_or_lies_under_another_name_is_refused(shipped, change):
    shipped("vfx.mine", **change)
    with pytest.raises(ValueError, match="mine"):
        preset_store.bundled("vfx")


def test_bundled_model_measurements(signed_out):
    """Shipped models can be imported and measured offline."""
    rows = library.rows("model")
    assert rows and rows == library.listing("model", bundled_only=True)["presets"]
    local = signed_out
    for row in rows:
        assert row["bundled"] and row["access"] == "granted" and row["tier"] == "free"
        assert row["state"] == "ready" and row["thumb"]
        made = model_library.generate_builtin_model(local, row["id"])
        stats = made["stats"]
        # Catalogue bytes include any accompanying licence, while the imported model is exactly the GLB.
        files = preset_store.bundled_files(row["assetId"])
        assert stats["sizeBytes"] == len(files["payload.glb"]) > 0
        assert row["sizeBytes"] == sum(map(len, files.values()))
        assert stats["dimensions"] == pytest.approx(row["dimensions"], abs=.001)
        assert stats["triangleCount"] > 0
        folder = preset_store.BUNDLED / "model" / row["id"]
        document = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if "adaptedMotion" in document["provenance"]:
            check_adapted_sources(folder, document["provenance"])
            assert document["provenance"]["license"] == local.history(made["asset"]["id"])[0]["operation"]["license"]
        if "skeletonStandard" in document["meta"]:
            standard = document["meta"]["skeletonStandard"]
            assert made["asset"]["skeletonStandard"] == standard
            gltf = motion_edit._load_glb(files["payload.glb"]).gltf
            joints = motion_edit.resolve_rig_map(gltf, candidate_nodes=motion_edit._collect_skin_joints(gltf),
                                                  skeleton_standard=standard).slot_map
            assert joints.keys() == motion_edit.SKELETON_STANDARD_MAPS[standard].keys()
