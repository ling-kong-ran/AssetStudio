"""Model presets: the synthetic content pack served by
the in-process cloud (tests/backend/helpers/cloud_fixture.py), and the PBR variant engine."""
from __future__ import annotations

from pathlib import Path

import pytest

from cloud_fixture import SYNTHETIC_MODEL_CREDIT, SYNTHETIC_MODEL_DROPS, SYNTHETIC_MODEL_GROUPS
from core_daemon import model_library, scenes
from core_daemon.motion_edit import _load_glb
from core_daemon.presets import library
from core_daemon.store import Problem, Store
from glb_fixture import sample_glb
from scene_fixtures import scene


PBR_PARAM_KEYS = {
    "scale",
    "heightScale",
    "widthScale",
    "hueShift",
    "saturation",
    "brightness",
    "roughnessDelta",
    "metallicDelta",
    "normalStrength",
    "displaceStrength",
    "targetTris",
}

DROPS = SYNTHETIC_MODEL_DROPS


def _bounds_y(gltf: dict) -> tuple[float, float]:
    boxes = [acc for acc in gltf["accessors"] if acc["type"] == "VEC3" and "min" in acc]
    return min(acc["min"][1] for acc in boxes), max(acc["max"][1] for acc in boxes)


def test_logged_out_offline_has_no_model_presets(preset_logged_out, tmp_path: Path):
    """No model ships with the app: without a login and a cloud there is nothing, and using one asks for a login."""
    assert library.rows("model") == []
    store = Store(tmp_path / "store")
    for use in (lambda: library.get("model.test_prop"),
                lambda: model_library.generate_builtin_model(store, "test_prop")):
        with pytest.raises(Problem) as err:
            use()
        assert err.value.code == "AUTH_REQUIRED"
    assert store.list_assets() == []


def test_catalogue_metadata_and_schemas(preset_login):
    presets = library.rows("model")
    by_id = {p["id"]: p for p in presets}
    assert set(by_id) == {pid for ids in SYNTHETIC_MODEL_GROUPS.values() for pid in ids} | set(DROPS)
    for slug, price in DROPS.items():
        # A free account needs the subscription first, and sees what the unlock costs then.
        assert (by_id[slug]["tier"], by_id[slug]["price"], by_id[slug]["access"]) == ("paid", price, "plan")
        assert by_id[slug]["subscriptionRequired"] is True
        assert by_id[slug]["state"] == "locked" and by_id[slug]["drop"]["presetSlug"]

    for group, expected_ids in SYNTHETIC_MODEL_GROUPS.items():
        assert {p["id"] for p in presets if p["group"] == group and not p["drop"]} == expected_ids

    for p in presets:
        assert p["name"]
        assert p["category"] == p["group"]
        assert p["credit"] == SYNTHETIC_MODEL_CREDIT
        assert p["storeCategory"] in ("scene_prop", "weapon_prop")
        assert p["state"] != "ready" and p["sizeBytes"] > 0  # nothing is downloaded yet
        assert p["i18n"]["zh-CN"]["name"] == p["name"]
        assert p["i18n"]["en"]["name"]
        schema = p["paramSchema"]
        keys = {s["key"] for s in schema}
        assert keys == PBR_PARAM_KEYS
        for spec in schema:
            assert spec["type"] in ("number", "integer")
            assert spec["label"]
            assert spec["min"] <= spec["default"] <= spec.get("max", spec["default"])
            assert spec["step"] > 0

    with pytest.raises(Problem):
        library.get("model.nonexistent_preset")


def test_variant_parameters_are_taken_as_given_or_refused():
    resolve = model_library.resolve_pbr_variant_params
    for key, wrong, least, most in (("scale", 99.0, "0.4", "2.5"), ("heightScale", 0.1, "0.5", "2"), ("hueShift", -1.5, "-0.5", "0.5"),
                                    ("normalStrength", 10.0, "0", "2.5"), ("displaceStrength", 0.5, "0", "0.08"), ("targetTris", -1, "0", "")):
        with pytest.raises(Problem) as refused:
            resolve({key: wrong})
        assert refused.value.code == "INVALID_VARIANT_PARAM" and all(part in str(refused.value) for part in (key, least, most, f"{wrong:g}"))
    assert resolve({"scale": 2.5, "displaceStrength": 0.08}) == {**resolve(), "scale": 2.5, "displaceStrength": 0.08}
    # Zero keeps the original triangle count, and any other number is meant as it is.
    assert [resolve({"targetTris": n})["targetTris"] for n in (0, 500, 999_999)] == [0, 500, 999_999]
    assert model_library.is_default_variant_params(resolve())


@pytest.mark.blender
def test_pristine_import_and_pbr_variants(preset_login, tmp_path: Path):
    """The preset as shipped, a variant of the preset and a variant of the imported asset."""
    store = Store(tmp_path / "store")
    base = model_library.generate_builtin_model(store, "test_tool")
    assert base["ok"] is True and base["variantApplied"] is False
    assert base["credit"] == SYNTHETIC_MODEL_CREDIT
    asset = base["asset"]
    assert (asset["source"], asset["category"]) == ("builtin", "weapon_prop") and "测试模型" in asset["tags"]
    source = _load_glb(store.asset_path(asset["id"]))
    assert source.gltf["images"]
    low, high = _bounds_y(source.gltf)
    assert abs(low) < 0.01

    def check_variant(result, name, source_label, taller, strength):
        made = result["asset"]
        assert result["ok"] is True and result["variantApplied"] is True and made["id"] != asset["id"]
        assert (made["name"], made["source"], made["category"]) == (name, source_label, "weapon_prop")
        assert "PBR变体" in made["tags"]
        doc = _load_glb(store.asset_path(made["id"]))
        assert doc.gltf["images"] and doc.bin_data != source.bin_data
        # Scaled, and still seated on Y=0.
        bottom, top = _bounds_y(doc.gltf)
        assert abs(bottom) < 0.01 and top > high * taller
        scales = [m["normalTexture"].get("scale", 1.0) for m in doc.gltf["materials"] if "normalTexture" in m]
        assert any(abs(scale - strength) < 0.05 for scale in scales)
        return made

    made = check_variant(model_library.generate_builtin_model(
        store, "test_tool", name="做旧变体.glb",
        params={"scale": 1.25, "heightScale": 1.35, "widthScale": 1.1, "hueShift": 0.25, "saturation": 1.4,
                "brightness": 0.85, "roughnessDelta": -0.25, "metallicDelta": 0.35, "normalStrength": 1.8,
                "displaceStrength": 0.012, "targetTris": 3000},
    ), "做旧变体.glb", "builtin", 1.5, 1.8)
    operation = store.history(made["id"])[0]["operation"]
    assert (operation["kind"], operation["presetId"]) == ("pbr_variant", "test_tool")
    assert operation["params"]["normalStrength"] == 1.8
    # Blender read a private temporary copy of the decrypted preset and it is gone.
    assert not list(store.stage.rglob("as_preset_*"))

    # Any GLB already in the library can be adjusted the same way.
    result = model_library.generate_asset_variant(
        store, asset["id"], name="加长变体.glb",
        params={"scale": 1.4, "hueShift": -0.15, "metallicDelta": 0.2, "roughnessDelta": -0.15, "normalStrength": 1.5})
    assert result["sourceAssetId"] == asset["id"]
    check_variant(result, "加长变体.glb", "pbr_variant", 1.25, 1.5)


def test_reset_and_seed_workspace_entitled_models(preset_login, tmp_path: Path):
    """Workspace reset keeps keep_demo_char_id and seeds every entitled non-drop model."""
    store = Store(tmp_path / "store")
    demo = store.import_bytes(sample_glb(), "demo_char_placeholder.glb")
    junk = store.import_bytes(sample_glb().replace(b"Jade", b"Junk"), "old_junk.glb")
    saved_scene = scenes.save_scene(store, name="旧测试场景", scene=scene())
    assert len(scenes.list_scenes(store)) == 1

    entitled_models = [p for p in library.rows("model") if not p["drop"] and p["access"] == "granted"]
    report = model_library.reset_and_seed_workspace(
        store,
        keep_demo_char_id=demo["id"],
        seed_model_ids=None,
        seed_motion_ids=["casual_idle_breath"],
        clear_scenes=True,
    )
    assert report["ok"] is True
    assert saved_scene["id"] in report["clearedScenes"]
    assert len(scenes.list_scenes(store)) == 0
    assert report["keptDemoCharId"] == demo["id"]
    assert report["deletedAssetsCount"] == 1
    assert report["seededModelsCount"] == len(entitled_models)
    assert report["seededMotionsCount"] == 1
    assert report["skipped"] == []

    remaining_ids = {a["id"] for a in store.list_assets()}
    assert demo["id"] in remaining_ids
    assert junk["id"] not in remaining_ids
    assert len(remaining_ids) == 1 + len(entitled_models) + 1
