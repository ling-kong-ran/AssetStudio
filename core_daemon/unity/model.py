"""What one model wears in a project of Unity. An FBX has no place for metallic and roughness, and Unity does not take pictures out of
one, so the materials of the GLB become files of the project (materials.py) and the settings of the FBX say which of its materials each
of them stands for. The names in the FBX stay what they were: people have settings and prefabs that refer to them.

    worn = dress(doc, names, project, ...)  the files, and what the receiver in Unity has to know of them
    package(doc, names, fbx, ...)           the same for an FBX that people put into a project themselves

`doc` is `materials_apart.opened(glb)`, and `names` what the making of the FBX of `materials_apart.plain` said, whose materials are called
as `slots` says.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..engine_place import RECORD, RESERVED, SHARED, Beside, Names, beside, unity_guid, unpacked, write_file
from ..i18n import tr
from ..materials_apart import colored
from ..store import Problem
from .files import settings, shown_as
from .materials import Materials
from .pipeline import BINARY, gamma, pipeline, version

KIND = "model"  # in the record of the folder
PACKAGE = "model package"  # so that the files of one never have the identities of those of a delivery
FOLDER = "Materials"
OLDEST = (6000, 0)  # older versions of Unity read these files otherwise


def written_for(project: Path) -> tuple[str | None, list[str]]:
    """The render pipeline that materials are written for in this project, None where they cannot be, and what to tell people of that."""
    said = version(project)
    if said and said[1] < OLDEST:
        return None, [tr("这个工程是 Unity {version} 的，材质文件要 Unity 6 或更新的版本才读得对，所以没有写：模型上只有 FBX 自带的颜色，没有贴图。升级工程以后再交付一次就会补上。", version=said[0])]
    try:
        used, light = pipeline(project), gamma(project)
    except Problem as unreadable:
        if unreadable.code != BINARY:
            raise
        return None, [tr("{why}在那之前应用不会写材质文件：模型上只有 FBX 自带的颜色，没有贴图。", why=str(unreadable))]
    if used.kind == "other":
        return None, [tr("这个工程用的渲染管线不是 URP 也不是内置渲染管线，应用不会写它的材质：模型上只有 FBX 自带的颜色，没有贴图。请在 Unity 里给模型指定材质。")]
    return used.kind, light


def _called(name: str) -> str:
    name = re.sub(r'[\x00-\x1f"*/:<>?\\|]', "_", name).lstrip(" ")
    if not name or name.partition(".")[0].casefold() in RESERVED:
        return "No Name"
    return re.sub(r"^\.|[. ]$", "_", name)


def slots(doc) -> list[str]:
    """What the materials of the model are called in the FBX. Unity itself calls them so, and finds a material only by what it calls it.
    Several of one name are told apart when the FBX is made."""
    return [_called(row["name"]) for row in doc.gltf["materials"]]


def of_delivered(doc, recorded: dict[str, str] | None) -> tuple[dict[str, int], list[str]]:
    """The materials of an FBX that the delivery step has made, as `dress` takes them, and what to tell people of it. `recorded`: {its
    material: the one of the GLB that it is}. An older record does not say; then a GLB with one look leaves no question."""
    rows = doc.gltf["materials"]
    named = {row["name"]: index for index, row in enumerate(rows)}
    if names := {name: named[own] for name, own in (recorded or {}).items() if own in named}:
        return names, []
    looks = [index for index, row in enumerate(rows) if row.keys() - {"name"}] or [*range(len(rows))]
    if len(looks) == 1:
        return {"": looks[0]}, []
    return {}, [tr("这个模型是用旧版本的应用做的交付，没有记下 FBX 里每个材质对应哪一个，所以没有写材质文件：模型上只有 FBX 自带的颜色，没有贴图。请重新做一次交付，再发送到 Unity。")]


@dataclass
class Worn:
    files: Beside
    rows: list[dict[str, str]]  # for the receiver: the name in the FBX, the material to show it with, and the one the version before had
    notes: list[str]

    @property
    def job(self) -> dict[str, Any]:
        return {"materials": self.rows, "folders": [part.folder.relative_to(self.files.root).as_posix() for part in self.files.parts]}


def names_known(model: Path, fbx: str, kind: str) -> dict[str, int] | None:
    """The materials of the FBX with this SHA-256, when a delivery that was not finished has said them. None: it has to be made again."""
    try:
        said = json.loads((model.parent / FOLDER / RECORD).read_text(encoding="utf-8"))
        return said["surfaces"] if said["fbx"] == fbx and said["pipeline"] == kind else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def dress(doc, names: dict[str, int], project: Path, model: Path, *, title: str, kind: str, fbx: str) -> Worn:
    """`model`: the FBX in the project, `names`: {what a material is called in it, "" for each that is not named here: its index in the
    GLB}, `fbx`: its SHA-256."""
    ident, folder, files, paths = model.parent.name, model.parent / FOLDER, {}, {}
    painted = colored(doc.gltf)
    there = {file.name.casefold(): file.name for file in folder.iterdir()} if folder.is_dir() else {}

    def put(path: str, content: bytes, how) -> str:
        name = PurePosixPath(path).name
        name = there.get(name.casefold(), name)  # Windows has one file for both
        guid = unity_guid(KIND, ident, name)
        files[name], files[f"{name}.meta"], paths[guid] = content, settings(*how, guid), name
        return guid

    worn = Materials(doc, FOLDER, title, urp=kind == "urp", put=put, named=Names({}).of, shines=lambda index: 1)
    shown = {name: paths[ref.guid] for name, ref in worn.all({name: (index, index in painted) for name, index in sorted(names.items(), key=lambda row: (row[1], row[0]))}).items()}
    laid = beside(project, "unity", folder, kind=KIND, ident=ident, title=title, files=files, shared=tuple(worn.shared),
                  about={"pipeline": kind, "fbx": fbx, "surfaces": names, "shown": shown})
    at, before = folder.relative_to(project).as_posix(), laid.before.get("shown", {})
    rows = [{"name": name, "material": f"{at}/{file}", "before": f"{at}/{before[name]}" if name in before else ""} for name, file in shown.items()]
    return Worn(laid, rows, [*worn.differences(), *laid.notes])


def package(doc, names: dict[str, int], fbx: Path, ident: str, *, title: str) -> tuple[list[Path], list[str]]:
    """The materials of an FBX that nobody has put into a project yet, for URP, which new projects of Unity 6 have, and its settings,
    which leave everything else as Unity has it: all beside it, so that the folder can be put into a project as it is. `ident`: the same
    for every version of the model, so that a project still knows the files when it gets another one. Returns the files, and what to tell
    people."""
    made: list[Path] = []

    def write(path: Path, content) -> None:
        write_file(content, path)
        made.append(path)

    def put(path: str, content: bytes, how) -> str:
        guid = unity_guid(PACKAGE, ident, path)
        write(fbx.parent / path, content)
        write(fbx.parent / f"{path}.meta", settings(*how, guid))
        return guid

    painted = colored(doc.gltf)
    worn = Materials(doc, FOLDER, title, urp=True, put=put, named=Names({}).of, shines=lambda index: 1)
    shown = worn.all({name: (index, index in painted) for name, index in sorted(names.items(), key=lambda row: (row[1], row[0]))})
    for one in worn.shared:
        for path, content in unpacked("unity", SHARED, one.folder, one.files).items():
            write(fbx.parent / PurePosixPath(one.folder).name / path, content)
    write(fbx.with_name(f"{fbx.name}.meta"), settings("ModelImporter", shown_as(shown), unity_guid(PACKAGE, ident, fbx.name)))
    return made, [*worn.differences(), tr("{folder} 里的材质是给 Unity 6 的 URP 写的，把整个文件夹拖进工程就会用上。工程用的是内置渲染管线时，请从应用里直接交付到工程，会按它的管线写。", folder=f"{fbx.parent.name}/")]
