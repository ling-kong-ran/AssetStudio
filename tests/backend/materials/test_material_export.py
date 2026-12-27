"""Engine texture packs, and a real GLB export of opaque, glowing and transmissive materials."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from core_daemon import blender, deliver, delivery_audit, material_process
from core_daemon.motion_edit import _load_glb
from component_fixtures import small_uv_pictures
from material_fixtures import SCRIPTS_DIR, build_fixture_part


def test_engine_packs_write_the_extended_maps_in_each_engines_convention(tmp_path: Path) -> None:
    engines = ["generic", "unreal", "unity", "godot"]
    colours = {
        "albedo": (120, 150, 190), "normal": (128, 200, 255), "orm": (210, 100, 180), "emission": (40, 210, 255),
        "transmission": 190, "thickness": 140,
    }
    paths = {}
    for name, colour in colours.items():
        paths[name] = str(tmp_path / f"{name}.png")
        Image.new("L" if isinstance(colour, int) else "RGB", (64, 64), colour).save(paths[name])
    orm = paths.pop("orm")
    raw = {
        "textureSets": 1,
        "files": {**paths, "ao": orm, "roughness": orm, "metallic": orm},
        "channels": {"ao": 0, "roughness": 1, "metallic": 2},
        "scalars": {"emission": [1.0, 1.0, 1.0], "transmission": 1.0},
    }
    packed = deliver.pack_engine_textures(raw, tex_size=64, out_dir=tmp_path / "packed", engines=engines)
    for engine in engines:
        for name in ("emission", "transmission", "thickness"):
            assert Path(packed[engine][name]).is_file(), (engine, name)

    def texel(engine: str, name: str) -> list[int]:
        return np.asarray(Image.open(packed[engine][name]))[0, 0].tolist()

    # Unreal takes DirectX normals, so green is turned around; the others take OpenGL normals.
    assert texel("unreal", "normal_dx") == [128, 255 - 200, 255]
    assert texel("godot", "normal") == [128, 200, 255]
    assert texel("unreal", "orm") == [210, 100, 180]
    metallic, *_, smoothness = texel("unity", "metallic_smoothness")
    assert (metallic, smoothness) == (180, 255 - 100)

    # What glTF multiplies a picture with is in the picture: a file for an engine has no other place for it. Colours are light, and
    # half of the light of 120 is 86. Shade that lies otherwise on the surface than roughness and metal has a picture of its own.
    raw["scalars"] = {"albedo": [0.5, 1.0, 1.0], "roughness": 0.4, "metallic": 0.5, "ao": 0.5, "normal": 0.5, "emission": [1.0, 0.0, 0.5], "transmission": 0.1}
    packed = deliver.pack_engine_textures(raw, tex_size=64, out_dir=tmp_path / "multiplied", engines=engines)
    assert texel("godot", "albedo") == [86, 150, 190] and texel("unreal", "orm") == [232, 40, 90]
    assert texel("unity", "metallic_smoothness") == [90, 90, 90, 255 - 40] and texel("unity", "ao") == 232
    assert texel("generic", "emission") == [40, 0, 188] and texel("generic", "transmission") == 19
    x, y, z = np.array(texel("godot", "normal")) / 127.5 - 1  # half as steep: half the slope against what looks straight up
    assert y / z == pytest.approx((200 / 127.5 - 1) / 1 / 2, abs=0.01) and abs(x) < 0.01
    apart = {"sets": [{**raw, "lies": {"ao": [1], "roughness": [0], "metallic": [0]}}]}
    packed = deliver.pack_engine_textures(apart, tex_size=64, out_dir=tmp_path / "apart", engines=engines)
    assert texel("unreal", "orm") == [255, 40, 90] and texel("unreal", "ao") == texel("godot", "ao") == 232


EXPORT_SCRIPT = """
import json, sys
from pathlib import Path
import bpy

scripts, plan, glb, report = sys.argv[-4:]
sys.path.insert(0, scripts)
import studio_materials

bpy.ops.wm.read_factory_settings(use_empty=True)
objects = []
for name, location, scale in (
    ("ArmourWall", (-0.6, 0.0, 0.5), (1.0, 1.0, 1.0)),
    ("IceShard", (0.55, 0.0, 0.5), (0.7, 0.7, 1.1)),
    ("LightStrip", (-0.6, -0.52, 0.5), (0.08, 0.04, 0.72)),
):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    obj = bpy.context.active_object
    obj.name, obj.scale = name, scale
    bpy.ops.object.transform_apply(scale=True)
    obj.data.materials.append(bpy.data.materials.new(name))
    objects.append(obj)
studio_materials.apply_material_process(
    objects, budget={"atlasSize": 256}, materials=json.loads(Path(plan).read_text(encoding="utf-8")),
    ao_samples=4, thickness_samples=4, bevel_samples=2,
)
bpy.ops.object.select_all(action="SELECT")
bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_apply=True, export_tangents=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
Path(report).write_text(json.dumps({
    "objects": sum(obj.type == "MESH" for obj in bpy.context.scene.objects),
    "images": sum(image.size[0] > 0 for image in bpy.data.images),
}), encoding="utf-8")
"""


@pytest.mark.blender
def test_exported_glb_carries_only_the_extensions_each_material_needs(tmp_path: Path, monkeypatch) -> None:
    small_uv_pictures(monkeypatch)
    script, plan, glb, report = (tmp_path / name for name in ("export.py", "plan.json", "sample.glb", "report.json"))
    script.write_text(EXPORT_SCRIPT, encoding="utf-8")
    plan.write_text(json.dumps({
        "ArmourWall": build_fixture_part("metal_armour_panel"),
        "IceShard": build_fixture_part("ice_glacier"),
        "LightStrip": build_fixture_part("emissive_strip"),
    }), encoding="utf-8")
    blender.run(script, [SCRIPTS_DIR, plan, glb, report], cwd=tmp_path, what="export", writes=[glb, report], timeout=180)

    materials = {material["name"]: material for material in _load_glb(glb).gltf["materials"]}
    armour, ice, strip = (materials[name].get("extensions", {}) for name in ("ArmourWall", "IceShard", "LightStrip"))
    assert not {"KHR_materials_transmission", "KHR_materials_volume"} & armour.keys()
    assert {"KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior"} <= ice.keys()
    assert "thicknessTexture" in ice["KHR_materials_volume"]
    assert "emissiveTexture" in materials["LightStrip"]
    assert strip["KHR_materials_emissive_strength"]["emissiveStrength"] > 1.0

    assert delivery_audit.audit_delivery(glb)["surfaceMaterials"].get("invalidMapCount", 0) == 0
    assert material_process.measure_glb_texel_density(glb)["texelsPerMetre"] > 20.0
    reimported = json.loads(report.read_text(encoding="utf-8"))
    assert reimported["objects"] == 3 and reimported["images"] >= 5
