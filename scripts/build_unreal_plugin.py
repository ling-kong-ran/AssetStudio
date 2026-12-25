"""Compile the Unreal player for effects and interfaces for people who have no compiler. Runs on Windows with Unreal Engine and
the C++ tools of Visual Studio, and needs nothing but Python.

    python scripts/build_unreal_plugin.py "<engine folder, the one that contains Engine>" [--out <folder>] [--work <folder>]
    python scripts/build_unreal_plugin.py --check      # is the compiled player the one of the source as it is?

Writes the libraries, their module list and built.json to bridges/vfx/unreal_built (or --out). Run it again after every
change below bridges/vfx/unreal: exports leave out a compiled player that was made from another source.

A library keeps the paths it was compiled from. The work therefore happens in a new folder next to the root of the engine's
drive, the places of the engine and of that folder are taken out of the libraries, and a library that still names a folder
of the user is refused."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core_daemon.vfx import unreal_build  # noqa: E402

BRIDGES = ROOT / "bridges"


def personal(data):
    """The places of this account that a library names, and any other place below a folder of users."""
    text = data.lower()
    places = {place for path in (Path.home(), ROOT) for place in (str(path), path.as_posix())} | {":\\Users\\", ":/Users/"}
    return sorted(p for p in places if any(p.lower().encode(code) in text for code in ("utf-8", "utf-16-le")))


def forget(data, folders):
    """A library without the places where it was compiled. They are only read in messages about errors, where dots of the same
    length stand for them, so nothing in the file moves."""
    for folder in sorted(map(str, folders), key=len, reverse=True):
        for text in {folder.replace("/", "\\"), folder.replace("\\", "/")}:
            for code in ("utf-8", "utf-16-le"):
                data = re.sub(re.escape(text.encode(code)), ("." * len(text)).encode(code), data, flags=re.IGNORECASE)
    return data


def compile_player(engine, work):
    plugin = work / "source" / unreal_build.MODULES[0]
    for name, path in unreal_build.sources(BRIDGES):
        (plugin / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, plugin / name)
    package = work / "package"
    # The target platform is named because the engine would otherwise build for every platform it knows.
    done = subprocess.run([str(engine / "Engine/Build/BatchFiles/RunUAT.bat"), "BuildPlugin", f"-Plugin={plugin / 'AssetStudioVfx.uplugin'}",
                           f"-Package={package}", "-TargetPlatforms=Win64"])
    if done.returncode:
        raise SystemExit(f"The engine could not build the plugin (exit code {done.returncode}); its messages are above. {work} is left for you to look at.")
    return package / unreal_build.BINARIES


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=BRIDGES / unreal_build.BUILT)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        wrong = unreal_build.problem(BRIDGES)
        raise SystemExit(f"{wrong}. Run scripts/build_unreal_plugin.py on a computer with Unreal Engine." if wrong else 0)
    if args.engine is None:
        parser.error("name the folder of the engine")
    version = args.engine / "Engine/Build/Build.version"
    if not version.is_file():
        parser.error(f"{args.engine} is no engine: {version} is missing")
    number = json.loads(version.read_text(encoding="utf-8-sig"))
    engine = f"{number['MajorVersion']}.{number['MinorVersion']}"
    work = (args.work or Path(args.engine.resolve().anchor) / "assetstudio_vfx_build").resolve()  # the engine starts elsewhere
    if work.exists():
        parser.error(f"{work} exists already. Remove it, or name another folder with --work")
    # Before the long part: a change while it runs has to show.
    source = unreal_build.fingerprint(BRIDGES)
    made = compile_player(args.engine.resolve(), work)
    libraries = {name: forget((made / name).read_bytes(), (args.engine.resolve(), work)) for name in unreal_build.FILES}
    for name, data in libraries.items():
        places = personal(data)
        if places:
            raise SystemExit(f"{name} names {', '.join(places)}. Nothing was written. Name a neutral folder with --work.")
    if source != unreal_build.fingerprint(BRIDGES):
        raise SystemExit("The source changed while it was compiled. Nothing was written.")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in libraries.items():
        (args.out / name).write_bytes(data)
    record = dict(engine=engine, source=source, files={name: hashlib.sha256(data).hexdigest() for name, data in libraries.items()})
    (args.out / unreal_build.RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(work)
    print(f"Unreal Engine {engine}: {args.out}")


if __name__ == "__main__":
    main()
