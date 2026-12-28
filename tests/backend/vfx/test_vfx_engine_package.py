"""Engine packages of the general effects. The run in a real engine needs ASSET_STUDIO_GODOT, the path of a Godot 4 editor.
Unity and Unreal cannot run here: their packages are only checked as files."""

import io
import json
import os
import re
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path

import pytest
from places import TESTS

from core_daemon.engine_place import RECORD, bridge_scripts
from core_daemon.store import Problem
from core_daemon.vfx import native, unreal_build
from core_daemon.vfx.compile import compile_design

GODOT = os.environ.get("ASSET_STUDIO_GODOT")
SURFACE_IMAGES = ("metalRough", "detailNormal", "occlusion")
SURFACE_FIELDS = {key + row for key in SURFACE_IMAGES for row in ("", "U", "V")}
ONE_FILE = [target for target in native.TARGETS if native.ENTRY[target] == ".studioeffect"]


def item(name):
    return json.loads((TESTS / f"fixtures/vfx/{name}.json").read_text(encoding="utf-8"))


def unpack(name, target="godot", **options):
    return zipfile.ZipFile(io.BytesIO(native.package(item(name), target, **options)))


def one_file(pack):
    """The header and the rest of a .studioeffect file, read the way the importers do."""
    raw = pack.read(next(n for n in pack.namelist() if n.endswith(".studioeffect")))
    assert raw[:4] == b"AVX2"
    (length,) = struct.unpack("<I", raw[4:8])
    return json.loads(raw[8:8 + length]), raw[8 + length:]


@pytest.mark.parametrize("target", native.TARGETS)
def test_effects_share_one_player(target):
    first, second = unpack("travelling_shot", target), unpack("shield", target)
    player = {n for n in first.namelist() if n.startswith(native.PLAYER[target] + "/")}
    assert player == {name for name, _ in native.player(target)} | {f"{native.PLAYER[target]}/{RECORD}"} and player == {n for n in second.namelist() if n.startswith(native.PLAYER[target] + "/")}
    assert all(first.read(n) == second.read(n) for n in player)
    assert not (set(first.namelist()) & set(second.namelist())) - player


@pytest.mark.parametrize("target", ONE_FILE)
def test_surfaces_of_an_engine_package_clear_the_floor_by_the_same_height(target):
    """The players of the engines test the depth of a surface where the tables say it is: at the height of a floor it goes missing."""
    given = item("projectile_impact")
    crack, grit = (next(row for row in given["graph"]["layers"] if row["id"] == name) for name in ("cracks", "grit"))
    given["graph"]["layers"] = [crack, grit, {**crack, "id": "second"}]
    header, data = one_file(zipfile.ZipFile(io.BytesIO(native.package(given, target))))
    plain = compile_design(given["graph"], color=given["color"])

    def heights(told, tables, layer):
        draw = next(d for phase in told["phases"] for d in phase["draws"] if d["layer"] == layer and d["type"] == "instances")
        rows = struct.unpack_from(f"<{draw['frames'] * draw['count'] * 12}f", tables, draw["rows"] * 16)
        return [row for row in rows[1::12]]

    for layer, clear in (("cracks", native.CLEAR), ("second", native.CLEAR), ("grit", 0)):
        assert heights(header, data, layer) == pytest.approx([y + clear for y in heights(plain.header, plain.data, layer)], abs=1e-6), layer


def test_scene_refers_only_to_packed_files():
    pack = unpack("projectile_impact")
    names = set(pack.namelist())
    refs = [Path(n).parent.joinpath(ref).as_posix() if not root else ref for n in names if n.endswith((".tscn", ".tres"))
            for root, ref in re.findall(r' path="(res://)?([^"]+)"', pack.read(n).decode())]
    assert refs and set(refs) <= names


def test_unity_brings_every_file_its_player_names():
    names = {Path(name).name for name, _ in native.player("unity")}
    texts = {Path(name).name: source.read_text(encoding="utf-8") for name, source in native.player("unity")}
    named = {n for text in texts.values() for n in re.findall(r'"(Effect\w+\.hlsl)"', text)}
    loaded = {f"{n}.shader" for n in re.findall(r'"(Effect\w+)"', re.search(r"Shaders = \{(.+?)\}", texts["StudioEffectImporter.cs"]).group(1))}
    assert named and named <= names
    assert loaded == {n for n in names if n.endswith(".shader")}


def test_unity_shaders_declare_what_their_materials_are_given():
    """What a shader does not declare is lost when a scene is saved and opened again, and the effect vanishes."""
    files = {Path(name).name: source.read_text(encoding="utf-8") for name, source in native.player("unity")}
    make = files["StudioEffectData.cs"].split("Material Make(")[1]
    every, rest = make.split("if (gas)", 1)
    gas, look = rest.split("return m;", 1)
    lit = ""
    for field in SURFACE_IMAGES:
        base, with_maps = look.split(f"if (!string.IsNullOrEmpty(look.{field}))", 1)
        block, rest = with_maps.split("}", 1)
        lit += block
        look = base + rest
    given = {part: set(re.findall(r'm\.Set(?:Texture|Float|Vector)\("(\w+)"', text)) for part, text in (("every", every), ("gas", gas), ("look", look), ("lit", lit))}
    assert all(given.values())
    for shader, needs in (("Volume", "gas"), ("Glow", "look"), ("Lit", "look"), ("Clear", "look"), ("Bend", "look")):
        declared = set(re.findall(r'^\s*\[HideInInspector\] (\w+) \("', files[f"Effect{shader}.shader"], re.M))
        extra = given["lit"] if shader in ("Lit", "Clear") else set()
        assert declared == given["every"] | given[needs] | extra, shader


def test_unity_reads_everything_a_look_is_compiled_to():
    """Its JSON reader drops what it does not know without a word."""
    source = next(path for name, path in native.player("unity") if name.endswith("StudioEffectData.cs")).read_text(encoding="utf-8")
    known = {part: {n.strip() for names in re.findall(r"public (?:string|int|bool|float|Look)(?:\[\])? ([\w, ]+);", source.split(f"class {part}\n")[1].split("}")[0]) for n in names.split(",")}
             for part in ("Look", "Draw")}
    draws = [d for name in ("projectile_impact", "melee_slash", "weather") for p in compile_design(item(name)["graph"]).header["phases"] for d in p["draws"]]
    looks = [d["look"] for d in draws if "look" in d]
    separate = SURFACE_FIELDS
    assert looks and all(set(look).isdisjoint(separate) and set(look) | separate == known["Look"] for look in looks)
    volumes = [d for d in draws if d["type"] == "volume"]
    # The size of a recording and its frames stand beside the recording as well, and only the checks of the app ask for the rest.
    assert volumes and all(set(d) - known["Draw"] <= {"gasFrames", "grid", "size", "intervals"} for d in volumes)


def test_unreal_materials_and_player_use_the_same_parameters():
    """A parameter only one side knows keeps its default without a word."""
    files = {Path(name).name: source.read_text(encoding="utf-8") for name, source in unreal_build.sources(bridge_scripts())}
    names = {n for n, text in re.findall(r'\b(\w+) = TEXT\("(\w+)"\)', files["StudioEffectParameters.h"]) if n == text}
    assert names
    used = {part: set(re.findall(r"\bP::(\w+)", files[part])) & names for part in ("StudioEffect.cpp", "StudioEffectMaterials.cpp")}
    assert used["StudioEffect.cpp"] == used["StudioEffectMaterials.cpp"] == names


def test_unreal_knows_the_same_parent_materials_everywhere():
    """A material that is built and not handed on leaves its layers without one."""
    files = {Path(name).name: source.read_text(encoding="utf-8") for name, source in unreal_build.sources(bridge_scripts())}
    named = set(re.findall(r"UMaterial\* (\w+) = nullptr;", files["StudioEffectMaterials.h"]))
    data, factory = files["StudioEffectData.cpp"], files["StudioEffectFactory.cpp"]
    assert named
    assert named == {n for n, asset in re.findall(r'Out\.(\w+) = Make\(TEXT\("M_StudioEffect(\w+)"\)', files["StudioEffectMaterials.cpp"]) if n == asset}
    assert named == set(re.findall(r'Category = "Materials"\) TObjectPtr<UMaterialInterface> (\w+);', files["StudioEffectData.h"]))
    assert named == {a for a, b in re.findall(r"Made->(\w+) = Materials\.(\w+);", factory) if a == b}
    assert named == {a for a, b in re.findall(r"Data->(\w+) = Made->(\w+);", factory) if a == b and a in named}
    assert named == set(re.findall(r"!(\w+)", re.search(r"if \((.+)\) return TEXT\(\"a material is missing", data).group(1)))
    assert named == set(re.findall(r"\b[A-Z][a-z]+\b(?=[ ;])", data.split("::MaterialOf(")[1].split("{", 1)[1].split("}")[0]))


def test_unreal_reads_everything_a_look_is_compiled_to():
    """Its JSON reader drops what it does not know without a word."""
    source = next(path for name, path in unreal_build.sources(bridge_scripts()) if name.endswith("StudioEffectData.h")).read_text(encoding="utf-8")
    known = {part: {n.lower() for n in re.findall(r"UPROPERTY\(\) [\w<>]+ (\w+)", source.split(f"struct FStudioEffect{part}\n")[1].split("};")[0])} for part in ("Look", "Draw")}
    draws = [d for name in ("projectile_impact", "melee_slash", "weather") for p in compile_design(item(name)["graph"]).header["phases"] for d in p["draws"]]
    looks = [d["look"] for d in draws if "look" in d]
    separate = {field.lower() for field in SURFACE_FIELDS}
    assert looks and all({n.lower() for n in look} == known["Look"] - separate for look in looks)
    assert separate <= known["Look"]
    volumes = [d for d in draws if d["type"] == "volume"]
    assert volumes and all(set(d) - {n for n in d if n.lower() in known["Draw"]} <= {"gasFrames", "grid", "size", "intervals"} for d in volumes)


def test_unreal_brings_every_shader_file_it_includes():
    files = {Path(name).name: source.read_text(encoding="utf-8") for name, source in unreal_build.sources(bridge_scripts())}
    named = {n for text in files.values() for n in re.findall(r'/Plugin/AssetStudioVfx/(\w+\.ush)', text)}
    assert named and named <= set(files)


@pytest.mark.parametrize("target", ONE_FILE)
def test_engines_with_one_file_get_the_compiled_tables_as_they_are(target):
    for name in ("projectile_impact", "travelling_shot"):
        compiled = compile_design(item(name)["graph"], color=item(name).get("color"), clear=native.CLEAR)
        header, rest = one_file(unpack(name, target))
        assert len(rest) == header["bytes"]
        assert rest.startswith(compiled.data) and header["phases"] == json.loads(json.dumps(compiled.header["phases"]))
        # Their JSON readers know no dictionaries: what is named there is a list here.
        assert {m["name"]: {k: v for k, v in m.items() if k != "name"} for m in header["markers"]} == compiled.header["markers"]
        assert {p["name"]: rest[p["at"]:p["at"] + p["length"]] for p in header["pictures"]} == compiled.images
        assert [r["name"] for r in header["recordings"]] == compiled.header["gases"]
        for block in header["pictures"] + header["recordings"]:
            assert rest[block["at"]:block["at"] + 8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("target", native.TARGETS)
def test_manifest_and_licence(target):
    pack = unpack("travelling_shot", target, account_code="A-1")
    manifest = json.loads(pack.read(next(n for n in pack.namelist() if n.endswith("manifest.json"))))
    assert manifest["phases"] == ["cast", "flight", "impact"]
    assert (manifest["licence"], manifest["licenceUntil"], manifest["accountCode"]) == ("commercial", "perpetual", "A-1")
    readme = pack.read(next(n for n in pack.namelist() if n.endswith("README.txt"))).decode()
    entry = next(n for n in pack.namelist() if n.endswith(native.ENTRY[target]))
    assert native.CALLS[target]["fly"] in readme and entry in readme
    if target in ONE_FILE:
        assert one_file(pack)[0]["licence"] == "commercial"
    else:
        assert 'licence = "commercial"' in pack.read(next(n for n in pack.namelist() if n.endswith("effect.tres"))).decode()
    with pytest.raises(ValueError, match="empty"):
        unpack("travelling_shot", target, account_code="")


@pytest.mark.parametrize("target", ONE_FILE)
def test_a_name_windows_forbids_still_gives_a_file(target):
    pack = zipfile.ZipFile(io.BytesIO(native.package(dict(item("shield"), name='a/b:"c"?. '), target)))
    (entry,) = [n for n in pack.namelist() if n.endswith(".studioeffect")]
    assert Path(entry).name == "a_b__c__.studioeffect" and one_file(pack)[0]["name"] == 'a/b:"c"?. '


def test_a_chosen_colour_reaches_the_package():
    other = dict(item("shield"), color="#ff4a4a")
    for target in native.TARGETS:
        assert native.package(item("shield"), target) != native.package(other, target)


def test_unknown_engine_is_refused_with_the_known_ones():
    with pytest.raises(Problem) as caught:
        native.package(item("shield"), "cryengine")
    assert caught.value.status == 422 and all(target in str(caught.value) for target in native.TARGETS)


@pytest.mark.skipif(not GODOT, reason="ASSET_STUDIO_GODOT is not set")
def test_godot_plays_the_package(tmp_path):
    effects = []
    for name in ("travelling_shot", "shield", "swept_surface"):
        pack = unpack(name)
        pack.extractall(tmp_path)
        effects.append("res://" + next(n for n in pack.namelist() if n.endswith("effect.tres")))
    (tmp_path / "project.godot").write_text('config_version=5\n[application]\nconfig/name="check"\n', encoding="utf-8")
    shutil.copy(TESTS / "godot/check_effect.gd", tmp_path)
    run = [GODOT, "--headless", "--audio-driver", "Dummy", "--path", str(tmp_path)]
    subprocess.run([*run, "--import"], capture_output=True, timeout=120, check=True)
    out = subprocess.run([*run, "-s", "check_effect.gd", "--", *effects], capture_output=True, text=True, encoding="utf-8", timeout=120)
    text = out.stdout + out.stderr
    assert "CHECKED 0" in text and "SCRIPT ERROR" not in text, text


@pytest.mark.skipif(not GODOT, reason="ASSET_STUDIO_GODOT is not set")
def test_godot_compiles_every_shader_of_the_player(tmp_path):
    unpack("shield").extractall(tmp_path)
    (tmp_path / "project.godot").write_text('config_version=5\n[application]\nconfig/name="check"\n', encoding="utf-8")
    shutil.copy(TESTS / "godot/check_shaders.gd", tmp_path)
    out = subprocess.run([GODOT, "--headless", "--audio-driver", "Dummy", "--path", str(tmp_path), "-s", "check_shaders.gd", "--",
                          "res://" + native.PLAYER["godot"]], capture_output=True, text=True, encoding="utf-8", timeout=120)
    text = out.stdout + out.stderr
    # A shader that does not compile has no uniforms.
    found = dict(re.findall(r"^SHADER (\S+) (\d+)$", text, re.M))
    assert set(found) == {Path(name).name for name, _ in native.player("godot") if name.endswith(".gdshader")}, text
    assert "0" not in found.values() and "SHADER ERROR" not in text, text
