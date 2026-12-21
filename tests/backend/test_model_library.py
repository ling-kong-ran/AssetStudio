"""Model presets: three bundled samples plus the synthetic content pack served by
the in-process cloud (tests/backend/cloud_fixture.py), and the PBR variant engine."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cloud_fixture import SYNTHETIC_MODEL_DROPS, SYNTHETIC_MODEL_GROUPS
from core_daemon import model_library, preset_store, scenes
from core_daemon.store import Problem, Store, inspect_glb_meta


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

EXPECTED_PRESET_GROUPS = SYNTHETIC_MODEL_GROUPS


def _read_glb(path: Path) -> tuple[dict, bytes]:
    with path.open("rb") as f:
        magic, version, _total, json_len, chunk = struct.unpack("<4sIII4s", f.read(20))
        assert (magic, version, chunk) == (b"glTF", 2, b"JSON")
        gltf = json.loads(f.read(json_len).decode("utf-8"))
        bin_header = f.read(8)
        bin_bytes = b""
        if len(bin_header) == 8:
            bin_len, bin_type = struct.unpack("<I4s", bin_header)
            assert bin_type == b"BIN\x00"
            bin_bytes = f.read(bin_len)
        return gltf, bin_bytes


def _glb_bounds_y(gltf: dict) -> tuple[float, float]:
    mins = [acc["min"][1] for acc in gltf.get("accessors", []) if acc.get("type") == "VEC3" and "min" in acc]
    maxs = [acc["max"][1] for acc in gltf.get("accessors", []) if acc.get("type") == "VEC3" and "max" in acc]
    assert mins and maxs
    return min(mins), max(maxs)


def _glb_triangle_count(gltf: dict) -> int:
    accessors = gltf.get("accessors", [])
    tris = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            if "indices" in prim:
                tris += accessors[prim["indices"]]["count"] // 3
            else:
                pos_idx = prim.get("attributes", {}).get("POSITION")
                if pos_idx is not None:
                    tris += accessors[pos_idx]["count"] // 3
    return tris


SAMPLES = {"treasure_chest", "cannon_01", "large_castle_door"}
DROPS = {slug: price for slug, (price, _pf) in SYNTHETIC_MODEL_DROPS.items()}


def test_logged_out_lists_only_the_bundled_samples(preset_logged_out, tmp_path: Path):
    presets = model_library.list_model_presets()
    assert {p["id"] for p in presets} == SAMPLES
    for p in presets:
        assert p["bundled"] and p["packedReady"] and p["state"] == "ready" and p["access"] == "granted"
        assert p["sizeBytes"] >= 200 * 1024
    with pytest.raises(Problem) as err:
        model_library.get_model_preset("wine_barrel_01")
    assert err.value.code == "AUTH_REQUIRED"
    store = Store(tmp_path / "store")
    res = model_library.generate_builtin_model(store, "treasure_chest")
    assert res["asset"]["source"] == "builtin" and res["joints"]


def test_polyhaven_catalog_metadata_and_schemas(preset_login):
    presets = model_library.list_model_presets()
    by_id = {p["id"]: p for p in presets}
    assert set(by_id) == {pid for ids in EXPECTED_PRESET_GROUPS.values() for pid in ids} | set(DROPS)
    for slug, price in DROPS.items():
        # Free account sees credits drops as requiring Commercial subscription first, with price as secondary info.
        assert (by_id[slug]["tier"], by_id[slug]["price"], by_id[slug]["access"]) == ("credits", price, "plan")
        assert by_id[slug]["subscriptionRequired"] is True
        assert by_id[slug]["state"] == "locked" and by_id[slug]["drop"]["presetSlug"]

    for group, expected_ids in EXPECTED_PRESET_GROUPS.items():
        group_items = model_library.list_model_presets(group=group)
        assert {item["id"] for item in group_items if not item["drop"]} == expected_ids

    for p in presets:
        assert p["name"]
        assert p["filename"].endswith(".glb")
        assert p["category"] == p["group"]
        assert p["credit"] == "CC0 · Poly Haven"
        assert p["storeCategory"] in ("scene_prop", "weapon_prop")
        assert p["packedReady"] is (p["id"] in SAMPLES)
        assert p["bundled"] is (p["id"] in SAMPLES)
        if p["bundled"]:
            assert p["sizeBytes"] >= 200 * 1024
        else:
            assert p["sizeBytes"] > 0
        assert p["i18n"]["zh-CN"]["name"] == p["name"]
        assert p["bundled"] or p["i18n"]["en"]["name"]  # samples are translated by the bundled content catalogue
        schema = p["paramSchema"]
        keys = {s["key"] for s in schema}
        assert keys == PBR_PARAM_KEYS
        for spec in schema:
            assert spec["type"] in ("number", "integer")
            assert spec["label"]
            assert spec["min"] <= spec["default"] <= spec["max"]
            assert spec["step"] > 0

    # Verify parameter clamping (including targetTris 0 vs [3000..40000])
    resolved = model_library.resolve_preset_params(
        "wine_barrel_01",
        {
            "scale": 99.0,
            "heightScale": 0.1,
            "widthScale": 5.0,
            "hueShift": -1.5,
            "saturation": 4.0,
            "brightness": 0.05,
            "roughnessDelta": 2.0,
            "metallicDelta": -2.0,
            "normalStrength": 10.0,
            "displaceStrength": 0.5,
            "targetTris": 500,
        },
    )
    assert resolved["scale"] == 2.5
    assert resolved["heightScale"] == 0.5
    assert resolved["widthScale"] == 2.0
    assert resolved["hueShift"] == -0.5
    assert resolved["saturation"] == 2.0
    assert resolved["brightness"] == 0.3
    assert resolved["roughnessDelta"] == 0.5
    assert resolved["metallicDelta"] == -0.5
    assert resolved["normalStrength"] == 2.5
    assert resolved["displaceStrength"] == 0.08
    assert resolved["targetTris"] == 3000

    assert model_library.resolve_preset_params("wine_barrel_01", {"targetTris": 0})["targetTris"] == 0
    assert model_library.resolve_preset_params("wine_barrel_01", {"targetTris": 999999})["targetTris"] == 40000
    assert model_library.is_default_variant_params(model_library.resolve_preset_params("wine_barrel_01"))

    with pytest.raises(Problem):
        model_library.get_model_preset("nonexistent_preset")


def _inspect_glb_textures(gltf: dict, bin_bytes: bytes) -> dict:
    """Extract embedded image max dimension and RGBA PNG presence from a parsed GLB."""
    bvs = gltf.get("bufferViews") or []
    max_tex_dim = 0
    has_rgba_png = False
    for img in gltf.get("images") or []:
        bv_idx = img.get("bufferView")
        if bv_idx is None or bv_idx >= len(bvs):
            continue
        bv = bvs[bv_idx]
        off = bv.get("byteOffset", 0)
        raw = bin_bytes[off : off + bv["byteLength"]]
        if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 26:
            w, h, _bd, ct = struct.unpack(">IIBB", raw[16:26])
            max_tex_dim = max(max_tex_dim, w, h)
            if ct == 6:
                has_rgba_png = True
        elif raw[:2] == b"\xff\xd8":
            i = 2
            while i + 9 < len(raw):
                if raw[i] != 0xFF:
                    i += 1
                    continue
                marker = raw[i + 1]
                if marker in (0xC0, 0xC1, 0xC2):
                    h, w = struct.unpack(">HH", raw[i + 5 : i + 9])
                    max_tex_dim = max(max_tex_dim, w, h)
                    break
                if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                    i += 2
                    continue
                seg_len = struct.unpack(">H", raw[i + 2 : i + 4])[0]
                i += 2 + max(2, seg_len)
    return {"maxTexDim": max_tex_dim, "hasRgbaPng": has_rgba_png}


def test_bundled_samples_and_synthetic_catalogue_glbs_verified(preset_login, tmp_path: Path):
    """Bundled samples pass full 2K PBR QA; synthetic catalogue models are valid grounded PBR GLBs."""
    presets = [p for p in model_library.list_model_presets() if not p["drop"] and p["access"] == "granted"]
    expected_count = sum(len(ids) for ids in EXPECTED_PRESET_GROUPS.values()) - 1  # plan_model_prop is locked for free user
    assert len(presets) == expected_count

    for p in presets:
        pid = p["id"]
        glb_path = tmp_path / f"{pid}.glb"  # the test inspects a plain copy; the store itself never writes one
        glb_path.write_bytes(preset_store.open(p["assetId"]))
        size_bytes = glb_path.stat().st_size
        if p["bundled"]:
            assert 200 * 1024 <= size_bytes <= 16 * 1024 * 1024, (
                f"{pid} size out of bounds: {size_bytes / 1024 / 1024:.2f} MB"
            )
        else:
            assert size_bytes > 0

        gltf, bin_bytes = _read_glb(glb_path)
        assert len(gltf.get("images", [])) >= 1, f"{pid} missing embedded PBR textures!"
        assert len(gltf.get("materials", [])) >= 1, f"{pid} missing PBR materials!"
        min_y, max_y = _glb_bounds_y(gltf)
        assert abs(min_y) < 0.02, f"{pid} not grounded at Y=0 (minY={min_y})"
        assert max_y > 0.1, f"{pid} degenerate height (maxY={max_y})"
        tris = _glb_triangle_count(gltf)
        assert 100 <= tris <= 50_000, f"{pid} unexpected triangle count: {tris}"

        if p["bundled"]:
            tex_info = _inspect_glb_textures(gltf, bin_bytes)
            assert tex_info["maxTexDim"] >= 2048, f"{pid} not 2K resolution (maxTexDim={tex_info['maxTexDim']})"
            if any(m.get("alphaMode") == "MASK" for m in gltf.get("materials") or []):
                assert tex_info["hasRgbaPng"] is True, f"{pid} missing 32-bit RGBA PNG (color_type=6)!"

        # Verify zero strictly degenerate triangles (area < 1e-8) in exported GLB geometry
        import numpy as np

        gltf_full = gltf
        accs = gltf_full.get("accessors") or []
        bvs = gltf_full.get("bufferViews") or []
        degen_tris = 0
        for mesh in gltf_full.get("meshes") or []:
            for prim in mesh.get("primitives") or []:
                if prim.get("mode", 4) != 4 or "indices" not in prim:
                    continue
                pa = accs[prim["attributes"]["POSITION"]]
                pbv = bvs[pa["bufferView"]]
                poff = pbv.get("byteOffset", 0) + pa.get("byteOffset", 0)
                verts = np.frombuffer(bin_bytes, dtype=np.float32, count=pa["count"] * 3, offset=poff).reshape(-1, 3)
                ia = accs[prim["indices"]]
                ibv = bvs[ia["bufferView"]]
                ioff = ibv.get("byteOffset", 0) + ia.get("byteOffset", 0)
                dt = np.uint16 if ia["componentType"] == 5123 else np.uint32
                idxs = np.frombuffer(bin_bytes, dtype=dt, count=ia["count"], offset=ioff).reshape(-1, 3)
                v0, v1, v2 = verts[idxs[:, 0]], verts[idxs[:, 1]], verts[idxs[:, 2]]
                areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
                degen_tris += int((areas < 1e-8).sum())
        assert degen_tris == 0, f"{pid} still has {degen_tris} degenerate zero-area triangles!"


@pytest.mark.blender
def test_instant_pristine_import_and_pbr_variant_generation(preset_login, tmp_path: Path):
    """Pristine import must be instant with PBR textures; custom variant must modify geometry & PBR textures via Blender 5.2.2."""
    store = Store(tmp_path / "store")

    # 1. Instant pristine import (all default params)
    base_res = model_library.generate_builtin_model(store, "wine_barrel_01")
    assert base_res["ok"] is True
    assert base_res["variantApplied"] is False
    assert base_res["credit"] == "CC0 · Poly Haven"
    base_asset = base_res["asset"]
    assert base_asset["source"] == "builtin"
    assert base_asset["category"] == "scene_prop"
    assert "Poly Haven" in base_asset["tags"]

    base_glb = store.asset_path(base_asset["id"])
    base_meta = inspect_glb_meta(base_glb)
    assert base_meta["mesh_count"] >= 1
    base_gltf, base_bin = _read_glb(base_glb)
    assert len(base_gltf.get("images", [])) >= 1
    base_min_y, base_max_y = _glb_bounds_y(base_gltf)
    assert abs(base_min_y) < 0.01

    # 2. PBR-preserving parametric variant compiled via headless Blender 5.2.2
    custom_res = model_library.generate_builtin_model(
        store,
        "wine_barrel_01",
        params={
            "scale": 1.25,
            "heightScale": 1.35,
            "widthScale": 1.1,
            "hueShift": 0.25,
            "saturation": 1.4,
            "brightness": 0.85,
            "roughnessDelta": -0.25,
            "metallicDelta": 0.35,
            "normalStrength": 1.8,
            "displaceStrength": 0.012,
            "targetTris": 3000,
        },
        name="做旧镀铜橡木酒桶.glb",
    )
    assert custom_res["ok"] is True
    assert custom_res["variantApplied"] is True
    assert custom_res["asset"]["id"] != base_asset["id"]
    assert custom_res["asset"]["name"] == "做旧镀铜橡木酒桶.glb"
    assert "PBR变体" in custom_res["asset"]["tags"]

    cust_glb = store.asset_path(custom_res["asset"]["id"])
    cust_gltf, cust_bin = _read_glb(cust_glb)
    # Original PBR texture slots preserved!
    assert len(cust_gltf.get("images", [])) >= 1
    assert cust_bin != base_bin

    # Geometry scaled & still seated on Y=0
    cust_min_y, cust_max_y = _glb_bounds_y(cust_gltf)
    assert abs(cust_min_y) < 0.01
    assert cust_max_y > base_max_y * 1.5

    # Normal strength propagated into glTF normalTexture.scale
    normal_scales = [
        m["normalTexture"].get("scale", 1.0)
        for m in cust_gltf.get("materials", [])
        if "normalTexture" in m
    ]
    assert normal_scales and any(abs(s - 1.8) < 0.05 for s in normal_scales)

    # Revision history records PBR variant params
    hist = store.history(custom_res["asset"]["id"])
    assert hist
    op = hist[0]["operation"]
    assert op["kind"] == "pbr_variant"
    assert op["presetId"] == "wine_barrel_01"
    assert op["params"]["normalStrength"] == 1.8
    # Blender read a private temporary copy of the decrypted preset and it is gone.
    assert not list((store.stage).rglob("as_preset_*"))


@pytest.mark.blender
def test_generate_asset_variant_on_existing_store_asset(preset_login, tmp_path: Path):
    """Any GLB already in Store can be procedurally customized via generate_asset_variant."""
    store = Store(tmp_path / "store")
    src = model_library.generate_builtin_model(store, "service_pistol")["asset"]

    var_res = model_library.generate_asset_variant(
        store,
        src["id"],
        params={
            "scale": 1.4,
            "hueShift": -0.15,
            "metallicDelta": 0.2,
            "roughnessDelta": -0.15,
            "normalStrength": 1.5,
        },
        name="战术加长手枪变体.glb",
    )
    assert var_res["ok"] is True
    assert var_res["variantApplied"] is True
    assert var_res["sourceAssetId"] == src["id"]
    assert var_res["asset"]["source"] == "pbr_variant"
    assert var_res["asset"]["category"] == "weapon_prop"
    assert var_res["asset"]["name"] == "战术加长手枪变体.glb"

    src_gltf, _ = _read_glb(store.asset_path(src["id"]))
    var_gltf, _ = _read_glb(store.asset_path(var_res["asset"]["id"]))
    assert len(var_gltf.get("images", [])) >= 1
    _, src_max_y = _glb_bounds_y(src_gltf)
    var_min_y, var_max_y = _glb_bounds_y(var_gltf)
    assert abs(var_min_y) < 0.01
    assert var_max_y > src_max_y * 1.25


@pytest.mark.blender
def test_reset_and_seed_workspace_entitled_models(preset_login, tmp_path: Path):
    """Workspace reset must preserve keep_demo_char_id and instantaneously seed every entitled non-drop model."""
    store = Store(tmp_path / "store")
    demo = model_library.generate_builtin_model(
        store,
        "service_pistol",
        params={"scale": 1.11},
        name="demo_char_placeholder.glb",
    )["asset"]
    junk = model_library.generate_builtin_model(
        store,
        "shrub_02",
        params={"scale": 0.77},
        name="old_junk.glb",
    )["asset"]
    saved_scene = scenes.save_scene(store, name="旧测试场景", scene={"actors": [], "items": [], "audioClips": []})
    assert len(scenes.list_scenes(store)) == 1

    entitled_models = [p for p in model_library.list_model_presets() if not p["drop"] and p["access"] == "granted"]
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
