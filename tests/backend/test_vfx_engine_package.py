"""Engine packages of the general effects. The run in a real engine needs ASSET_STUDIO_GODOT, the path of a Godot 4 editor."""

import io
import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from core_daemon.store import Problem
from core_daemon.vfx import native

ROOT = Path(__file__).parents[1]
GODOT = os.environ.get("ASSET_STUDIO_GODOT")


def item(name):
    return json.loads((ROOT / f"fixtures/vfx/{name}.json").read_text(encoding="utf-8"))


def unpack(name, **options):
    return zipfile.ZipFile(io.BytesIO(native.package(item(name), "godot", **options)))


def test_effects_share_one_player():
    first, second = unpack("travelling_shot"), unpack("shield")
    player = {n for n in first.namelist() if n.startswith(native.PLAYER + "/")}
    assert player and player == {n for n in second.namelist() if n.startswith(native.PLAYER + "/")}
    assert all(first.read(n) == second.read(n) for n in player)
    assert not (set(first.namelist()) & set(second.namelist())) - player


def test_scene_refers_only_to_packed_files():
    pack = unpack("projectile_impact")
    names = set(pack.namelist())
    refs = [ref for n in names if n.endswith((".tscn", ".tres")) for ref in re.findall(r'path="res://([^"]+)"', pack.read(n).decode())]
    assert refs and set(refs) <= names


def test_manifest_and_licence():
    pack = unpack("travelling_shot", licence="commercial", licence_until="perpetual", account_code="A-1")
    manifest = json.loads(pack.read(next(n for n in pack.namelist() if n.endswith("manifest.json"))))
    assert manifest["phases"] == ["cast", "flight", "impact"]
    assert (manifest["licence"], manifest["licenceUntil"], manifest["accountCode"]) == ("commercial", "perpetual", "A-1")
    assert "fly_to" in pack.read(next(n for n in pack.namelist() if n.endswith("README.txt"))).decode()
    # The player tells a project once that it holds a non-commercial export, so it has to know the licence.
    for given, written in ((pack, "commercial"), (unpack("travelling_shot"), "non-commercial")):
        assert f'licence = "{written}"' in given.read(next(n for n in given.namelist() if n.endswith("effect.tres"))).decode()


def test_a_chosen_colour_reaches_the_package():
    other = dict(item("shield"), color="#ff4a4a")
    assert native.package(item("shield"), "godot") != native.package(other, "godot")


def test_unknown_engine_is_refused_with_the_known_ones():
    with pytest.raises(Problem) as caught:
        native.package(item("shield"), "cryengine")
    assert caught.value.status == 422 and "godot" in str(caught.value)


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
