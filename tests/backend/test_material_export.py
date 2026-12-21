"""Stage 5 Pack & Export measurable tests.

Verifies:
  - Engine capability declarations (`generic`, `unreal`, `unity`, `godot`, `blender`)
  - Engine texture packing (DirectX -Y normal for Unreal, OpenGL +Y for Unity/Godot/Generic,
    ORM / MetallicSmoothness + AO, plus optional emission, transmission, and thickness maps)
  - Real Blender Stage 4 -> Stage 5 GLB export with glTF 2.0 extensions:
    `KHR_materials_emissive_strength`, `KHR_materials_transmission`, `KHR_materials_ior`,
    `KHR_materials_volume` on ice/emissive materials, while opaque materials stay lean
  - `delivery_audit.audit_delivery` passes and Blender re-imports the exported GLB cleanly
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "core_daemon" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from core_daemon import deliver, delivery_audit, material_process  # noqa: E402
from core_daemon.motion_edit import _load_glb  # noqa: E402
from core_daemon.production import find_blender_executable  # noqa: E402
from tests.backend.material_fixtures import build_fixture_part  # noqa: E402


def _blender_bin() -> Path | None:
    try:
        p = find_blender_executable()
        return p if p and p.is_file() else None
    except Exception:
        return None


def test_engine_material_capabilities_cover_all_presets_and_state_gaps():
    caps = deliver.ENGINE_MATERIAL_CAPABILITIES
    for eng in ("generic", "unreal", "unity", "godot", "blender"):
        assert eng in caps
        entry = caps[eng]
        assert "maps" in entry and "lacks" in entry and "normalConvention" in entry
        assert "albedo" in entry["maps"]
        assert "emission" in entry["maps"]
    assert caps["unreal"]["normalConvention"] == "DirectX (-Y)"
    assert caps["unity"]["normalConvention"] == "OpenGL (+Y)"
    assert caps["godot"]["normalConvention"] == "OpenGL (+Y)"
    # Unity Built-in/URP explicitly states transmission/volume gaps
    assert any("transmission" in x.lower() or "thickness" in x.lower() for x in caps["unity"]["lacks"])


def test_pack_engine_textures_writes_extended_maps_and_flips_unreal_normal(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sz = 64

    # Create synthetic raw maps
    albedo = Image.fromarray(np.full((sz, sz, 3), [120, 150, 190], dtype=np.uint8), "RGB")
    # OpenGL normal with distinct Y = 200 (so DirectX flip produces 255 - 200 = 55!)
    normal = Image.fromarray(np.full((sz, sz, 3), [128, 200, 255], dtype=np.uint8), "RGB")
    orm = Image.fromarray(np.full((sz, sz, 3), [210, 100, 180], dtype=np.uint8), "RGB")
    emis = Image.fromarray(np.full((sz, sz, 3), [40, 210, 255], dtype=np.uint8), "RGB")
    trans = Image.fromarray(np.full((sz, sz), 190, dtype=np.uint8), "L")
    thick = Image.fromarray(np.full((sz, sz), 140, dtype=np.uint8), "L")

    paths = {}
    for name, im in (
        ("albedo", albedo), ("normal", normal), ("ao", orm), ("roughness", orm),
        ("metallic", orm), ("emission", emis), ("transmission", trans), ("thickness", thick),
    ):
        p = raw_dir / f"{name}.png"
        im.save(p)
        paths[name] = str(p)

    raw_info = {
        "textureSets": 1,
        "files": paths,
        "channels": {"ao": 0, "roughness": 1, "metallic": 2},
        "scalars": {"albedo": [0.5, 0.6, 0.75], "roughness": 0.4, "metallic": 0.7},
    }
    packed = deliver.pack_engine_textures(
        raw_info,
        tex_size=64,
        out_dir=tmp_path / "packed",
        engines=["generic", "unreal", "unity", "godot"],
    )

    for eng in ("generic", "unreal", "unity", "godot"):
        assert "emission" in packed[eng] and Path(packed[eng]["emission"]).is_file()
        assert "transmission" in packed[eng] and Path(packed[eng]["transmission"]).is_file()
        assert "thickness" in packed[eng] and Path(packed[eng]["thickness"]).is_file()

    # Unreal DirectX normal flips green channel (200 -> 55); Godot/Unity keep OpenGL +Y (200)
    ue_n = np.asarray(Image.open(packed["unreal"]["normal_dx"]))
    gd_n = np.asarray(Image.open(packed["godot"]["normal"]))
    assert int(ue_n[0, 0, 1]) == 55
    assert int(gd_n[0, 0, 1]) == 200

    # ORM packing check (R=AO 210, G=Roughness 100, B=Metallic 180)
    ue_orm = np.asarray(Image.open(packed["unreal"]["orm"]))
    assert (int(ue_orm[0, 0, 0]), int(ue_orm[0, 0, 1]), int(ue_orm[0, 0, 2])) == (210, 100, 180)

    # Unity MetallicSmoothness RGBA check (R=Metallic 180, A=255-Roughness = 155)
    un_ms = np.asarray(Image.open(packed["unity"]["metallic_smoothness"]))
    assert int(un_ms[0, 0, 0]) == 180
    assert int(un_ms[0, 0, 3]) == 155


def test_blender_glb_export_gltf_extensions_audit_and_reimport(tmp_path: Path):
    """Export a 3-part fortress-style asset (opaque panelled armour + emissive strip + transmissive ice)
    through the Standard Material Process and verify glTF extensions, delivery audit, texel density,
    and Blender re-import.
    """
    blender = _blender_bin()
    if blender is None:
        pytest.skip("Blender executable not available")

    out_glb = tmp_path / "fortress_sample.glb"
    script = tmp_path / "export_check.py"
    reimport_json = tmp_path / "reimport.json"
    mats_json = tmp_path / "authored_mats.json"
    mats_json.write_text(
        json.dumps({
            "ArmourWall": build_fixture_part("metal_armour_panel", color_overrides=["#5e7694", "#3b4c63", "#b8c6d8"]),
            "IceShard": build_fixture_part("ice_glacier", color_overrides=["#6ec4eb", "#246da8", "#e8f6ff"]),
            "LightStrip": build_fixture_part("emissive_strip", color_overrides=["#38c8ff", "#9ef0ff", "#1e2a38"]),
        }),
        encoding="utf-8",
    )
    script.write_text(
        f"""
import json, sys
from pathlib import Path
import bpy

sys.path.insert(0, {str(SCRIPTS_DIR)!r})
import studio_materials

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.6, 0.0, 0.5))
armour = bpy.context.active_object
armour.name = "ArmourWall"
m_a = bpy.data.materials.new("ArmourMat")
armour.data.materials.append(m_a)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.55, 0.0, 0.5))
ice = bpy.context.active_object
ice.name = "IceShard"
ice.scale = (0.7, 0.7, 1.1)
bpy.ops.object.transform_apply(scale=True)
m_i = bpy.data.materials.new("IceMat")
ice.data.materials.append(m_i)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.6, -0.52, 0.5))
strip = bpy.context.active_object
strip.name = "LightStrip"
strip.scale = (0.08, 0.04, 0.72)
bpy.ops.object.transform_apply(scale=True)
m_e = bpy.data.materials.new("StripMat")
strip.data.materials.append(m_e)

objs = [armour, ice, strip]
authored = json.loads(Path({str(mats_json)!r}).read_text(encoding="utf-8"))
studio_materials.apply_material_process(
    objs,
    budget={{"atlasSize": 256}},
    materials=authored,
    ao_samples=4,
    thickness_samples=4,
    bevel_samples=2,
)

bpy.ops.object.select_all(action="DESELECT")
for o in objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
bpy.ops.export_scene.gltf(
    filepath={str(out_glb)!r},
    export_format="GLB",
    use_selection=True,
    export_apply=True,
    export_texcoords=True,
    export_normals=True,
    export_tangents=True,
    export_materials="EXPORT",
)

# Re-import cleanly into a fresh Blender scene to verify zero broken links
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(out_glb)!r})
re_objs = [o.name for o in bpy.context.scene.objects if o.type == "MESH"]
re_imgs = [(im.name, list(im.size)) for im in bpy.data.images if im.size[0] > 0]
Path({str(reimport_json)!r}).write_text(json.dumps({{"objects": re_objs, "images": re_imgs}}), encoding="utf-8")
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"Blender export test failed:\n{proc.stderr[-1500:]}"
    assert out_glb.is_file() and out_glb.stat().st_size > 10_000

    doc = _load_glb(out_glb)
    mats = {m.get("name"): m for m in (doc.gltf.get("materials") or [])}
    assert set(mats.keys()) >= {"ArmourMat", "IceMat", "StripMat"}

    # Armour is opaque: no transmission or volume extension
    armour_ext = mats["ArmourMat"].get("extensions") or {}
    assert "KHR_materials_transmission" not in armour_ext
    assert "KHR_materials_volume" not in armour_ext

    # Ice carries transmission, IOR, and volume thickness
    ice_ext = mats["IceMat"].get("extensions") or {}
    assert "KHR_materials_transmission" in ice_ext
    assert "KHR_materials_volume" in ice_ext
    assert "thicknessTexture" in ice_ext["KHR_materials_volume"]
    assert "KHR_materials_ior" in ice_ext

    # LightStrip carries emissive texture + KHR_materials_emissive_strength
    strip_ext = mats["StripMat"].get("extensions") or {}
    assert "emissiveTexture" in mats["StripMat"]
    assert "KHR_materials_emissive_strength" in strip_ext
    assert float(strip_ext["KHR_materials_emissive_strength"]["emissiveStrength"]) > 1.0

    # Delivery audit & texel density measurement
    audit = delivery_audit.audit_delivery(out_glb)
    assert (audit.get("surfaceMaterials") or {}).get("invalidMapCount", 0) == 0
    dens = material_process.measure_glb_texel_density(out_glb)
    assert dens["texelsPerMetre"] is not None and dens["texelsPerMetre"] > 20.0

    # Re-import verified
    re_info = json.loads(reimport_json.read_text(encoding="utf-8"))
    assert len(re_info["objects"]) == 3
    assert len(re_info["images"]) >= 5
