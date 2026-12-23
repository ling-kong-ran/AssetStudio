"""The compiled Unreal player: which one is handed out, and what the script that makes it refuses. No engine runs here; a
small script takes its place."""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from core_daemon.vfx import native, unreal_build

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/build_unreal_plugin.py"
PLUGIN = native.PLAYER["unreal"]


def put(bridges, source=None):
    """A compiled player next to the source."""
    folder = bridges / unreal_build.BUILT
    folder.mkdir(parents=True)
    for name in unreal_build.FILES:
        (folder / name).write_bytes(b"library " + name.encode())
    (folder / unreal_build.RECORD).write_text(json.dumps(dict(
        engine="9.7", source=source or unreal_build.fingerprint(bridges),
        files={n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in unreal_build.FILES})), encoding="utf-8")
    return folder


@pytest.fixture
def bridges(tmp_path, monkeypatch):
    folder = tmp_path / "bridges"
    shutil.copytree(ROOT / "bridges" / unreal_build.SOURCE, folder / unreal_build.SOURCE)
    monkeypatch.setenv("ASSET_STUDIO_BRIDGES", str(folder))
    return folder


def pack():
    item = json.loads((ROOT / "tests/fixtures/vfx/shield.json").read_text(encoding="utf-8"))
    files = zipfile.ZipFile(io.BytesIO(native.package(item, "unreal")))
    return set(files.namelist()), files.read(next(n for n in files.namelist() if n.endswith("README.txt"))).decode()


BINARIES = {f"{PLUGIN}/{unreal_build.BINARIES}/{name}" for name in unreal_build.FILES}


def test_without_a_compiled_player_the_source_goes_out_and_the_readme_says_so(bridges):
    names, text = pack()
    assert not BINARIES & names and f"{PLUGIN}/AssetStudioVfx.uplugin" in names
    assert native.compiled() == {"unreal": None}
    assert "首次打开工程时按提示编译" in text and "编译好" not in text
    needs_tools(text)


def needs_tools(text):
    """Whoever has to compile finds what to install, on every system the engine runs on."""
    assert all(name in text for name in ("Windows", "Visual Studio", "Mac", "Xcode", "Linux", "clang"))


def test_the_player_of_the_repository_is_whole_and_names_no_folder():
    folder = ROOT / "bridges" / unreal_build.BUILT
    assert unreal_build.problem(ROOT / "bridges") is None
    for name in unreal_build.FILES:
        data = (folder / name).read_bytes()
        for text in (data, data[::2], data[1::2]):  # plain and wide letters
            assert not re.search(rb"[A-Za-z]:[\\/](Users|UE_|assetstudio)", text, re.IGNORECASE), name


def test_a_compiled_player_goes_out_together_with_its_source(bridges):
    put(bridges)
    names, text = pack()
    assert BINARIES <= names and any(n.endswith("StudioEffect.cpp") for n in names)
    assert "已为 Windows 上的 Unreal Engine 9.7 编译好" in text
    assert native.compiled() == {"unreal": "9.7"}
    needs_tools(text)


@pytest.mark.parametrize("name", ["Shaders/EffectSurface.ush", "Source/AssetStudioVfx/Private/StudioEffect.cpp"])
def test_a_player_compiled_from_another_source_stays_here(bridges, name):
    put(bridges)
    with open(bridges / unreal_build.SOURCE / name, "a", encoding="utf-8") as file:
        file.write("// changed\n")
    names, text = pack()
    assert not BINARIES & names and "首次打开工程时按提示编译" in text
    assert "another source" in unreal_build.problem(bridges)


def test_a_damaged_library_stays_here(bridges):
    folder = put(bridges)
    (folder / unreal_build.FILES[1]).write_bytes(b"cut off")
    assert unreal_build.FILES[1] in unreal_build.problem(bridges) and not BINARIES & pack()[0]


def test_line_ends_do_not_count_as_a_change(bridges):
    before = unreal_build.fingerprint(bridges)
    for _, path in unreal_build.sources(bridges):
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert unreal_build.fingerprint(bridges) == before


@pytest.mark.skipif(os.name == "nt", reason="the engine's place is taken by a shell script")
class TestScript:
    def engine(self, tmp_path, library="library", code=0):
        folder = tmp_path / "engine/Engine/Build"
        (folder / "BatchFiles").mkdir(parents=True)
        (folder / "Build.version").write_text('{"MajorVersion": 9, "MinorVersion": 7, "PatchVersion": 3}')
        run = folder / "BatchFiles/RunUAT.bat"
        lines = ["#!/bin/sh", 'for a in "$@"; do case "$a" in -Package=*) out="${a#-Package=}";; -Plugin=*) test -f "${a#-Plugin=}" || exit 3;; esac; done',
                 f'mkdir -p "$out/{unreal_build.BINARIES}"']
        lines += [f"printf '%s' '{library}' > \"$out/{unreal_build.BINARIES}/{name}\"" for name in unreal_build.FILES]
        run.write_text("\n".join([*lines, f"exit {code}", ""]))
        run.chmod(0o755)
        return tmp_path / "engine"

    def run(self, tmp_path, **engine):
        work, out = tmp_path / "work", tmp_path / "out"
        done = subprocess.run([sys.executable, str(SCRIPT), str(self.engine(tmp_path, **engine)), "--out", str(out), "--work", str(work)],
                              capture_output=True, text=True)
        return done, out, work

    def test_writes_what_exports_accept(self, tmp_path):
        done, out, work = self.run(tmp_path)
        assert done.returncode == 0, done.stderr
        made = json.loads((out / unreal_build.RECORD).read_text())
        assert made["engine"] == "9.7" and made["source"] == unreal_build.fingerprint(ROOT / "bridges")
        assert set(made["files"]) == set(unreal_build.FILES) and not work.exists()

    def test_the_places_of_the_build_are_taken_out(self, tmp_path):
        engine, work = tmp_path / "engine", tmp_path / "work"
        done, out, _ = self.run(tmp_path, library=f"a|{engine}/Engine/Source/Array.h|b|{str(work).upper()}/package/x.pdb|c")
        assert done.returncode == 0, done.stderr
        for name in unreal_build.FILES:
            text = (out / name).read_text()
            assert text == f"a|{'.' * len(str(engine))}/Engine/Source/Array.h|b|{'.' * len(str(work))}/package/x.pdb|c"

    @pytest.mark.parametrize("place", [r"D:\Users\someone\x.pdb", str(Path.home() / "x.pdb")])
    def test_refuses_a_library_that_names_a_folder_of_the_user(self, tmp_path, place):
        done, out, _ = self.run(tmp_path, library=place)
        assert done.returncode and "Nothing was written" in done.stderr and not out.exists()

    def test_a_failed_build_writes_nothing_and_leaves_its_folder(self, tmp_path):
        done, out, work = self.run(tmp_path, code=6)
        assert done.returncode and "exit code 6" in done.stderr and not out.exists() and work.exists()

    def test_does_not_touch_a_folder_that_exists(self, tmp_path):
        (tmp_path / "work").mkdir()
        (tmp_path / "work/mine.txt").write_text("mine")
        done, out, work = self.run(tmp_path)
        assert done.returncode and "exists already" in done.stderr and (work / "mine.txt").read_text() == "mine"
