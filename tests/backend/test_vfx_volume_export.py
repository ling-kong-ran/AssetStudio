"""Fire and smoke volumes reach every engine package as volumes, not as baked cards."""

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from vfx_designs import form, synthetic, band, roof_rain
from core_daemon import vfx_native, vfx_volume

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def designs():
    return {"rise": synthetic("campfire"), "blast": form("explosion", "shockwave"), "ring": band("radial")}


def files(item, engine):
    with zipfile.ZipFile(io.BytesIO(vfx_native.package(item, engine))) as pack:
        assert pack.testzip() is None
        return {n.partition("/")[2] or n: pack.read(n) for n in pack.namelist()}


def marched(item):
    return {v["id"] for v in vfx_native.scene(item).get("volumes", ())}


def test_tracks_follow_the_workshop_placement(designs):
    data = vfx_native.scene(designs["rise"])
    assert {v["gas"] for v in data["volumes"]} == {"rise"}
    assert not marched(designs["rise"]) & {l["id"] for l in data["layers"]}
    for v in data["volumes"]:
        span = 6 + 7 * v["boxes"]
        stride = v["groups"] * span
        s = v["samples"]
        assert len(s) == (data["frames"] + 1) * stride
        # The loop closes on whole gas cycles and whole turns, so players can interpolate.
        first, last = s[:stride], s[-stride:]
        assert (last[0] - first[0]) % 32 == pytest.approx(0, abs=1e-3)
        for k in range(1, span):
            if k >= 6 and (k - 6) % 7 == 3:
                turn = (last[k] - first[k]) / (2 * 3.141592653589793)
                assert turn == pytest.approx(round(turn), abs=1e-3)
            else:
                assert last[k] == pytest.approx(first[k], abs=1e-4)
    smoke = next(v for v in data["volumes"] if not v["fire"])
    assert smoke["samples"][3] == 78 and smoke["samples"][4] > 0  # steps, lit by the fire
    burn = [v for v in data["volumes"] if v["fire"]]
    assert burn and all(v["samples"][3] == 108 for v in burn)

    blast = vfx_native.scene(designs["blast"])
    for v in blast["volumes"]:
        stride = v["groups"] * (6 + 7 * v["boxes"])
        assert v["gas"] == "blast" and v["burst"]
        assert v["samples"][1] == 0 and v["samples"][-stride + 1] == 0  # strength envelope
        assert max(v["samples"][1::stride]) > 0.5
        assert v["samples"][-stride] == 31  # last gas frame
    fireball = next(v for v in blast["volumes"] if v["fire"])
    assert max(fireball["samples"][5::6 + 7 * fireball["boxes"]]) > 0  # smoke cover

    ring = [v for v in vfx_native.scene(designs["ring"])["volumes"] if v["fire"]]
    assert ring and all(v["band"] and v["groups"] == 6 for v in ring)
    assert len({v["order"] for v in ring}) == len(ring)  # independent passes


def test_noise_is_the_workshop_lattice():
    # sha256 of src/vfxVolume.ts fineScale() output, computed with Node.
    digest = "e83fdf292f96351ee52d9fe3c5909d902b89be9986dec92d63674ba0c790b0f4"
    assert hashlib.sha256(vfx_volume.noise()).hexdigest() == digest
    with Image.open(io.BytesIO(vfx_volume.noise_tiles())) as tiles:
        voxels = tiles.tobytes()
    data = vfx_volume.noise()
    for s, t, r in ((0, 0, 0), (5, 7, 9), (31, 30, 29)):
        assert voxels[(t * 1024 + r * 32 + s) * 4 :][:4] == data[((r * 32 + t) * 32 + s) * 4 :][:4]


def test_godot_package_carries_the_volume(designs):
    item = designs["rise"]
    pack = files(item, "godot")
    gas = (ROOT / "public/vfx/volume/rise.png").read_bytes()
    assert pack["volume_rise.png"] == gas
    assert 'importer="image"' in pack["volume_rise.png.import"].decode()
    scene = pack["Effect.tscn"].decode()
    assert '[node name="Volume" type="Node3D" parent="."]' in scene
    assert 'gas = {"rise": ExtResource("volume_rise")}' in scene
    assert pack["volume.gdshader"] == (ROOT / "bridges/vfx/volume.gdshader").read_bytes()
    tracks = json.loads(pack["volume.gd"].decode().split("const TRACKS = ")[1].splitlines()[0])
    assert {v["id"] for v in tracks["layers"]} == marched(item)
    # Authored order per card layer; the embers layer the engine computes sorts with its star layer.
    assert tracks["cards"] == [0, 1, 1]
    clip = json.loads(pack["effect.gd"].decode().split("const CLIP = ")[1].splitlines()[0])
    assert not marched(item) & {l["id"] for l in clip["layers"]}
    # No card art or flow atlas is generated for the marched layers.
    assert not any(name.startswith(tuple(marched(item))) for name in pack)
    assert "导出为三维体积" in pack["README.txt"].decode()


def test_unity_package_carries_the_volume(designs):
    item = designs["blast"]
    pack = files(item, "unity")
    ident = next(n[:-3] for n in pack if re.fullmatch(r"FX_[0-9a-f]{12}\.cs", n))
    assert pack["volume_blast.bytes"] == (ROOT / "public/vfx/volume/blast.png").read_bytes()
    shader = pack["Volume.shader"].decode()
    assert f'Shader "AssetStudio/{ident}/Volume"' in shader and '#include "VolumeMarch.hlsl"' in shader
    assert pack["VolumeMarch.hlsl"] == (ROOT / "bridges/vfx/VolumeMarch.hlsl").read_bytes()
    code = pack[f"{ident}Volume.cs"].decode()
    assert f"public sealed class {ident}Volume : MonoBehaviour" in code
    assert f"[RequireComponent(typeof({ident}))]" in code and "StudioEffect" not in code
    tracks = json.loads(pack["volume.json"])
    assert {v["id"] for v in tracks["layers"]} == marched(item)
    motion = json.loads(pack["motion.json"])
    assert not marched(item) & {l["id"] for l in motion["layers"]}
    assert f"Build {ident} with volume" in pack["README.txt"].decode()


def test_unreal_package_carries_the_volume(designs):
    item = designs["rise"]
    pack = files(item, "unreal")
    with Image.open(ROOT / "public/vfx/volume/rise.png") as source:
        for f in (0, 17, 31):
            with Image.open(io.BytesIO(pack[f"Volume/rise_{f:02d}.png"])) as strip:
                assert strip.size == (4096, 96)
                assert strip.tobytes() == source.crop((0, f * 96, 4096, (f + 1) * 96)).tobytes()
    assert len([n for n in pack if n.startswith("Volume/rise_")]) == 32
    assert "Volume/noise.png" in pack
    plugin = "Plugins/AssetStudioVolume/"
    descriptor = json.loads(pack[plugin + "AssetStudioVolume.uplugin"])
    assert descriptor["Plugins"] == [{"Name": "AssetStudioVFX", "Enabled": True}]
    assert plugin + "Source/AssetStudioVolume/Private/AssetStudioVolume.cpp" in pack
    script = pack["import_effect.py"].decode()
    compile(script, "import_effect.py", "exec")
    assert '"parent_class", u.AssetStudioVolumeEffect)' in script and "build_volumes(effect)" in script
    tracks = json.loads(pack["volume.json"])
    assert {v["id"] for v in tracks["layers"]} == marched(item)
    for name in ("motion.json", "layers.json"):
        assert not marched(item) & {l["id"] for l in json.loads(pack[name])["layers"]}
    assert "导出为三维体积" in pack["README.txt"].decode()



@pytest.mark.parametrize("engine", ["godot", "unity", "unreal"])
@pytest.mark.parametrize("item", [form("portal", "portal"), roof_rain(), synthetic("strike")])
def test_non_volume_exports_are_deterministic(item, engine):
    assert not marched(item)
    first = files(item, engine)
    assert first == files(item, engine)
    assert not any(name.endswith("volume.json") for name in first)


def literals(code):
    return {float(x) for x in re.findall(r"(?<![\w.])(\d+\.\d*|\.\d+|\d+e-\d+)", code)}


def test_engine_shaders_keep_the_workshop_constants():
    ts = (ROOT / "src/vfxVolume.ts").read_text(encoding="utf8")
    march = ts[ts.index("float jitter") : ts.index("gl_FragColor")]
    expected = literals(march)
    assert {0.06711056, 0.00583715, 0.081, 0.021, 3.4, 98.0, 0.978} <= expected
    for path in ("bridges/vfx/volume.gdshader", "bridges/vfx/VolumeMarch.hlsl"):
        port = literals((ROOT / path).read_text(encoding="utf8"))
        assert expected <= port, (path, sorted(expected - port))
    # The smoke base colour is one shared formula: the neutral base mixed with the layer tint,
    # times the volume's own smoke multipliers. No smoke colour constant and no condition on
    # burst or ignition decides the colour any more (ignition still adds the fire's bounce light).
    ts_shader = ts[ts.index("vec3 gasAt") : ts.index("gl_FragColor")]
    assert "vec3 base = mix(vec3(.23,.285,.41), tint, .54) * smokeShade;" in ts_shader
    assert "base *=" not in ts_shader
    ports = {
        "bridges/vfx/volume.gdshader": "vec3 base = mix(vec3(0.23, 0.285, 0.41), tint, 0.54) * smoke_shade;",
        "bridges/vfx/VolumeMarch.hlsl": "float3 base = lerp(float3(0.23, 0.285, 0.41), Tint, 0.54) * SmokeShade;",
    }
    for path, line in ports.items():
        text = (ROOT / path).read_text(encoding="utf8")
        assert line in text and "base *=" not in text, path
    for path in [*ports, "src/vfxVolume.ts", "bridges/vfx/StudioVolume.cs",
                 "bridges/vfx/AssetStudioVolume/Source/AssetStudioVolume/Public/AssetStudioVolume.h"]:
        assert not re.search(r"0?\.31f?,\s*0?\.41f?,\s*0?\.55", (ROOT / path).read_text(encoding="utf8")), path
