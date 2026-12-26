"""The materials of a model for Godot. Its importer reads them from the GLB, but has one way for the pictures of a surface: that of its
color. All of them lie along the UV set of that one, as large as it is, and go on beyond their edges as it does; only shade and glow may
have a UV set of their own. Where a material says otherwise, bridges/materials/godot puts that right after every import: a script that the
import settings of the GLB name, and that finds in the extras of those materials how each picture lies. The game package of a model reads its
GLBs while it runs, and does the same there (game_bundle.py).

    laid_out(doc, but)          the model for Godot, or None where the importer shows it as it is
    script_of(settings)         the script that the import settings of a GLB name
    attach(settings, script)    names one there"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Collection
from dataclasses import replace
from pathlib import Path
from typing import Any

from .engine_place import bridge_scripts
from .i18n import tr
from .materials_apart import each_once, extensions, lies, noted
from .store import Problem

SCRIPT = "surfaces.gd"
MAKES = ("surface.gd", "surface.gdshaderinc")  # what makes the materials, also while a game runs
FILES = (SCRIPT, *MAKES)
SAID = "assetstudio_places"  # as in surface.gd
REPEAT, CLAMP = 10497, 33071
# What the importer of Godot has a place for: other files of pictures, and more in a material.
READ = {"EXT_texture_webp", "KHR_texture_basisu"}
KNOWN = {"KHR_texture_transform", "KHR_materials_unlit", "KHR_materials_emissive_strength", "KHR_materials_pbrSpecularGlossiness"}


def files() -> list[Path]:
    return [bridge_scripts() / "materials" / "godot" / name for name in FILES]


def pictures(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What a material says of the pictures that Godot shows, by what surface.gd calls them."""
    pbr = row.get("pbrMetallicRoughness", {})
    all_of_them = {"color": pbr.get("baseColorTexture"), "metal": pbr.get("metallicRoughnessTexture"), "bumps": row.get("normalTexture"), "shade": row.get("occlusionTexture"), "shine": row.get("emissiveTexture")}
    return {role: use for role, use in all_of_them.items() if use}


def _edges(gltf: dict[str, Any], use: dict[str, Any]) -> list[int]:
    """How a picture goes on beyond its edges to the sides, and up and down."""
    texture = gltf["textures"][use["index"]]
    about = gltf["samplers"][texture["sampler"]] if "sampler" in texture else {}
    return [about.get(side, REPEAT) for side in ("wrapS", "wrapT")]


def apart(gltf: dict[str, Any]) -> dict[int, dict[str, list[float]]]:
    """The materials that the importer would show otherwise: {index: {picture: the two rows of the way to it, its UV set, and whether it goes
    on beyond its edges}}."""
    out = {}
    for index, row in enumerate(gltf.get("materials", [])):
        ways = {role: (*lies(use), _edges(gltf, use) == [REPEAT, REPEAT]) for role, use in pictures(row).items()}
        first = ways.get("color", (0, (1, 1), (0, 0), 0, True))
        # Older versions of Godot know the first UV set only, and none knows how strong the shade is.
        if any(way != first for way in ways.values()) or first[0] or first[3] or "shade" in ways and row["occlusionTexture"].get("strength", 1) != 1:
            out[index] = {role: _numbers(way) for role, way in ways.items()}
    return out


def _numbers(way: tuple) -> list[float]:
    uv_set, (x, y), (along, down), turn, goes_on = way
    cos, sin = (math.cos(turn), math.sin(turn)) if turn else (1, 0)
    return [cos * x, sin * y, along, -sin * x, cos * y, down, uv_set, int(goes_on)]


def not_shown(gltf: dict[str, Any]) -> dict[int, set[str]]:
    """What pictures ask for that Godot does not have, by the index of the material and as the file calls it. There a picture goes on beyond its
    edges to all sides or to none, and some kinds of files it cannot read."""
    out = {}
    for index, row in enumerate(gltf.get("materials", [])):
        lost = set()
        for use in pictures(row).values():
            if _edges(gltf, use) not in ([REPEAT, REPEAT], [CLAMP, CLAMP]):
                lost |= {"wrapS", "wrapT"}
            if "source" not in (texture := gltf["textures"][use["index"]]):
                lost |= extensions(texture) - READ
        if lost:
            out[index] = lost
    return out


def laid_out(doc, but: Collection[int] = ()):
    """The model with how the pictures of its materials lie in their extras. surfaces.gd finds those by their names, so each of them has one of
    its own; the names of all others stay, for a project may have settings for them. `but`: materials to leave as they are."""
    if not (ways := {index: places for index, places in apart(doc.gltf).items() if index not in but}):
        return None
    rows = copy.deepcopy(doc.gltf["materials"])
    names = [row.get("name") or f"material_{index}" for index, row in enumerate(rows)]  # what Godot calls one without a name
    for index, places in ways.items():
        if names.count(names[index]) > 1:
            names[index] = each_once([names[index]], names)[0]
        rows[index] = noted({**rows[index], "name": names[index]}, {SAID: places})
        # Newer versions of Godot change the UV sets of a mesh round where this says that the color lies on the second. Now all keep them.
        for use in pictures(rows[index]).values():
            use.pop("texCoord", None)
    return replace(doc, gltf={**doc.gltf, "materials": rows})


_NAMED = re.compile(r'^import_script/path="(.*)"$', re.M)


def script_of(settings: Path) -> str | None:
    """The script that the import settings of a GLB name, "" where they name none, and None where there are no settings yet."""
    found = _NAMED.search(settings.read_text(encoding="utf-8")) if settings.is_file() else None
    return found and found[1]


def attach(settings: Path, script: str) -> None:
    if script_of(settings) is None:  # Godot has not imported the GLB
        raise Problem(502, tr("Godot 未确认场景可以加载"))
    settings.write_text(_NAMED.sub(lambda _: f'import_script/path="{script}"', settings.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
