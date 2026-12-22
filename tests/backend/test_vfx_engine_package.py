"""Engine packages of the general effects. The run in a real engine needs ASSET_STUDIO_GODOT, the path of a Godot 4 editor.
Unity cannot run here: its package is only checked as a file."""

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

from core_daemon.store import Problem
from core_daemon.vfx import native
from core_daemon.vfx.compile import compile_design

ROOT = Path(__file__).parents[1]
GODOT = os.environ.get("ASSET_STUDIO_GODOT")


def item(name):
    return json.loads((ROOT / f"fixtures/vfx/{name}.json").read_text(encoding="utf-8"))


def unpack(name, target="godot", **options):
    return zipfile.ZipFile(io.BytesIO(native.package(item(name), target, **options)))


def unity_effect(pack):
    """The header and the rest of a .studioeffect file, read the way StudioEffectImporter.cs does."""
    raw = pack.read(next(n for n in pack.namelist() if n.endswith(".studioeffect")))
    assert raw[:4] == b"AVX2"
    (length,) = struct.unpack("<I", raw[4:8])
    return json.loads(raw[8:8 + length]), raw[8 + length:]


@pytest.mark.parametrize("target", native.TARGETS)
def test_effects_share_one_player(target):
    first, second = unpack("travelling_shot", target), unpack("shield", target)
    player = {n for n in first.namelist() if n.startswith(native.PLAYER[target] + "/")}
    assert player == {name for name, _ in native.player(target)} and player == {n for n in second.namelist() if n.startswith(native.PLAYER[target] + "/")}
    assert all(first.read(n) == second.read(n) for n in player)
    assert not (set(first.namelist()) & set(second.namelist())) - player


def test_scene_refers_only_to_packed_files():
    pack = unpack("projectile_impact")
    names = set(pack.namelist())
    refs = [ref for n in names if n.endswith((".tscn", ".tres")) for ref in re.findall(r'path="res://([^"]+)"', pack.read(n).decode())]
    assert refs and set(refs) <= names


def test_unity_brings_every_file_its_player_names():
    names = {Path(name).name for name, _ in native.player("unity")}
    named = {n for _, source in native.player("unity") for n in re.findall(r'"(Effect\w+\.(?:hlsl|shader))"', source.read_text(encoding="utf-8"))}
    assert named and named <= names


def test_unity_shaders_declare_what_their_materials_are_given():
    """What a shader does not declare is lost when a scene is saved and opened again, and the effect vanishes."""
    files = {Path(name).name: source.read_text(encoding="utf-8") for name, source in native.player("unity")}
    make = files["StudioEffectData.cs"].split("Material Make(")[1]
    every, rest = make.split("if (gas)", 1)
    gas, look = rest.split("return m;", 1)
    given = {part: set(re.findall(r'm\.Set(?:Texture|Float|Vector)\("(\w+)"', text)) for part, text in (("every", every), ("gas", gas), ("look", look))}
    assert all(given.values())
    for shader, needs in (("Volume", "gas"), ("Glow", "look"), ("Lit", "look"), ("Bend", "look")):
        declared = set(re.findall(r'^\s*\[HideInInspector\] (\w+) \("', files[f"Effect{shader}.shader"], re.M))
        assert declared == given["every"] | given[needs], shader


def test_unity_gets_the_compiled_tables_unchanged():
    for name in ("projectile_impact", "travelling_shot"):
        compiled = compile_design(item(name)["graph"], color=item(name).get("color"))
        header, rest = unity_effect(unpack(name, "unity"))
        assert rest.startswith(compiled.data) and header["phases"] == json.loads(json.dumps(compiled.header["phases"]))
        # Unity reads no dictionaries: what is named there is a list here.
        assert {m["name"]: {k: v for k, v in m.items() if k != "name"} for m in header["markers"]} == compiled.header["markers"]
        assert {p["name"]: rest[p["at"]:p["at"] + p["length"]] for p in header["pictures"]} == compiled.images
        assert [r["name"] for r in header["recordings"]] == compiled.header["gases"]
        for block in header["pictures"] + header["recordings"]:
            assert rest[block["at"]:block["at"] + 8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("target", native.TARGETS)
def test_manifest_and_licence(target):
    pack = unpack("travelling_shot", target, licence="commercial", licence_until="perpetual", account_code="A-1")
    manifest = json.loads(pack.read(next(n for n in pack.namelist() if n.endswith("manifest.json"))))
    assert manifest["phases"] == ["cast", "flight", "impact"]
    assert (manifest["licence"], manifest["licenceUntil"], manifest["accountCode"]) == ("commercial", "perpetual", "A-1")
    readme = pack.read(next(n for n in pack.namelist() if n.endswith("README.txt"))).decode()
    entry = next(n for n in pack.namelist() if n.endswith(native.ENTRY[target]))
    assert native.CALLS[target]["fly"] in readme and entry in readme
    # The player tells a project once that it holds a non-commercial export, so it has to know the licence.
    for given, written in ((pack, "commercial"), (unpack("travelling_shot", target), "non-commercial")):
        if target == "unity":
            assert unity_effect(given)[0]["licence"] == written
        else:
            assert f'licence = "{written}"' in given.read(next(n for n in given.namelist() if n.endswith("effect.tres"))).decode()


def test_a_name_windows_forbids_still_gives_a_file():
    pack = zipfile.ZipFile(io.BytesIO(native.package(dict(item("shield"), name='a/b:"c"?. '), "unity")))
    (entry,) = [n for n in pack.namelist() if n.endswith(".studioeffect")]
    assert Path(entry).name == "a_b__c__.studioeffect" and unity_effect(pack)[0]["name"] == 'a/b:"c"?. '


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
    for name in ("travelling_shot", "shield"):
        pack = unpack(name)
        pack.extractall(tmp_path)
        effects.append("res://" + next(n for n in pack.namelist() if n.endswith("effect.tres")))
    (tmp_path / "project.godot").write_text('config_version=5\n[application]\nconfig/name="check"\n', encoding="utf-8")
    shutil.copy(ROOT / "godot/check_effect.gd", tmp_path)
    run = [GODOT, "--headless", "--audio-driver", "Dummy", "--path", str(tmp_path)]
    subprocess.run([*run, "--import"], capture_output=True, timeout=120, check=True)
    out = subprocess.run([*run, "-s", "check_effect.gd", "--", *effects], capture_output=True, text=True, encoding="utf-8", timeout=120)
    text = out.stdout + out.stderr
    assert "CHECKED 0" in text and "SCRIPT ERROR" not in text, text
