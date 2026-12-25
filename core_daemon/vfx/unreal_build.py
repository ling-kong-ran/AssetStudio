"""The compiled Unreal player for effects and interfaces, for people without a compiler. It lies next to its source and is made by
scripts/build_unreal_plugin.py on a computer that has the engine. An editor loads it when it is the engine the player was
built with, and offers to compile the source otherwise.

A build that was made from another source than the one here is never handed out: the shaders of one version with the code of
another draw nothing, and nobody would be told. Only the standard library is used, so that the script needs nothing else."""

import hashlib
import json
from pathlib import Path

SOURCE = "vfx/unreal"  # below the folder of the bridges
BUILT = "vfx/unreal_built"
KINDS = (".uplugin", ".cs", ".h", ".cpp", ".ush")
MODULES = ("AssetStudioVfx", "AssetStudioUi", "AssetStudioVfxEditor")
BINARIES = "Binaries/Win64"
FILES = ("UnrealEditor.modules", *(f"UnrealEditor-{name}.dll" for name in MODULES))
RECORD = "built.json"  # {engine: "5.8", source: fingerprint, files: {name: sha256}}


def sources(bridges):
    root = Path(bridges) / SOURCE
    return [(path.relative_to(root).as_posix(), path) for path in sorted(root.rglob("*")) if path.suffix in KINDS]


def fingerprint(bridges):
    """The same on every system: git may have changed the line ends."""
    made = hashlib.sha256()
    for name, path in sources(bridges):
        made.update(name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return made.hexdigest()


def record(bridges):
    """What the compiled player was made from, or None when there is none."""
    path = Path(bridges) / BUILT / RECORD
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def problem(bridges):
    """Why there is no compiled player to hand out, or None when there is one."""
    made = record(bridges)
    if made is None:
        return "there is no compiled Unreal player"
    if made["source"] != fingerprint(bridges):
        return "the compiled Unreal player was made from another source"
    for name in FILES:
        path = Path(bridges) / BUILT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != made["files"].get(name):
            return f"{name} of the compiled Unreal player is missing or not the one that was built"
    return None


def built(bridges):
    """The compiled player: its engine version, and its files with their place in the plugin. None when there is none for
    the source as it is."""
    if problem(bridges):
        return None
    return dict(engine=record(bridges)["engine"], files=[(f"{BINARIES}/{name}", Path(bridges) / BUILT / name) for name in FILES])
