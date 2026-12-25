"""Interfaces for game engines: the controls and containers of the engine itself, with the tree, names and states of the
document, as an archive or straight into a project.

An engine is a module in ENGINES with

    ABILITIES       every feature of abilities.FEATURES: native, painted, or in words what happens instead
    FOLDER          where its files lie in a project they are unpacked into, with {name}
    build(design, painter, ident)   {"files": {path below the folder: bytes or Path},
                                     "screens": [{id, name, path, nodes: {id of the document: place in the engine}}]}
    shared()        engine_place.Shared, the scripts all interfaces need, or None
    usage(design)   lines of the README: what to open, and how the game's code finds and hears the controls
    check_project(store, folder)    refuses a project or an editor it cannot be used with, when there are such
    import_with(package)            only for Unreal: see engine_place.place
    lacking(font, letters)          the note for letters a font does not have, unless the game takes them from the player's system

`describe.describe` says what `design` is and `pictures.Painter` what `painter` does: a picture that is asked for with it is
painted at the end and put into the files as pictures/<name>.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...engine_place import RECORD, SHARED, Shared, check_ready, place, shared_record, unpacked
from ...i18n import tr
from ...presets.licence_mark import manifest_fields, report_line
from ...store import Problem, Store
from .. import files as own_files
from ..schema import problems
from ..tree import walk
from . import abilities, godot, unity, unreal
from .describe import Design, describe, file_name
from .pictures import Painter

ENGINES = {"godot": godot, "unity": unity, "unreal": unreal}


@dataclass(frozen=True)
class Package:
    target: str
    ident: str  # of the delivery: the project, or one artboard of it
    design: Design
    files: dict[str, bytes | Path]
    shared: Shared | None
    screens: list[dict[str, Any]]
    notes: list[str]


def engine(target: str):
    if target not in ENGINES:
        raise Problem(501, tr("{engine} 的界面导出还不能用。可以先导出 SVG、PNG 或 JSON", engine=target), code="UI_EXPORT_ENGINE")
    return ENGINES[target]


def package(store: Store, document: dict[str, Any], target: str, *, board_id: str | None = None, only: list[str] | None = None,
            check_cancelled: Callable[[], None] = lambda: None) -> Package:
    """`board_id`: only this artboard, as a delivery of its own. `only`: these artboards, as a part of another delivery."""
    maker = engine(target)
    if wrong := problems(document):
        raise Problem(422, tr("界面文档不符合格式：{problem}", problem=str(wrong[0])), code="UI_FORMAT")
    design = describe(store, document, [board_id] if board_id else only)
    ident = "/".join(filter(None, (design.ident, board_id)))
    painter = Painter()
    built = maker.build(design, painter, ident)
    files = {**built["files"], **{f"pictures/{name}": png for name, png in painter.files(store, check_cancelled).items()}}
    lacking = getattr(maker, "lacking", _from_system)
    notes = [*design.notes, *(lacking(font, letters) for font, letters in design.lacking.items()), *abilities.notes(design, maker.ABILITIES)]
    return Package(target, ident, design, files, maker.shared(), built["screens"], notes)


def _from_system(font: str, letters: str) -> str:
    return tr("字体 {font} 里没有这些字：{letters}。游戏会用玩家系统里的字体显示，每台机器可能不一样；需要统一时，给文字样式换一个包含它们的字体。", font=font, letters=letters)


def archive(made: Package, *, account_code: str | None = None) -> bytes:
    """Zip to unpack into the root of a game project."""
    folder = engine(made.target).FOLDER.format(name=folder_name(made))
    files = {f"{folder}/{path}": content for path, content in unpacked(made.target, "ui", made.ident, _whole(made, account_code)).items()}
    if made.shared:
        files |= {f"{made.shared.folder}/{path}": content for path, content in unpacked(made.target, SHARED, made.shared.folder, made.shared.files).items()}
        files[f"{made.shared.folder}/{RECORD}"] = shared_record(made.shared, unpacked=True)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path, content in files.items():
            zipped.writestr(path, content.read_bytes() if isinstance(content, Path) else content)
    return out.getvalue()


def check_can_send(store: Store, target: str, project_path) -> None:
    """What `send` needs is there. Asked before the export is authorized and the package is built."""
    maker = engine(target)
    check_ready(store, target, project_path)
    if hasattr(maker, "check_project"):
        maker.check_project(store, Path(project_path))


def send(store: Store, made: Package, project_path, grant, *, replaces: str | None = None) -> dict[str, Any]:
    """Puts it into a game project, or its new version where the last one is."""
    receipt = place(store, kind="ui", ident=made.ident, title=made.design.name, target=made.target, project_path=project_path,
                    files=delivery(made, grant), grant=grant, replaces=replaces, shared=(made.shared,) if made.shared else (),
                    import_with=unreal.import_with(made) if made.target == "unreal" else None)
    return {**receipt, "notes": [*receipt["notes"], *made.notes]}


def delivery(made: Package, grant) -> dict[str, bytes | Path]:
    """The files of a package in a game project by their paths below its folder."""
    return _whole(made, grant.account_code)


def folder_name(made: Package) -> str:
    return f"{file_name(made.design.name)}_{hashlib.sha256(made.ident.encode()).hexdigest()[:8]}"


def _whole(made: Package, account_code) -> dict[str, bytes | Path]:
    faces = {style.face.source: style.face for style in made.design.styles.values()}.values()
    files = {**made.files, "README.md": _readme(made, faces),
             "interface.json": json.dumps({"schemaVersion": 1, "id": made.ident, "name": made.design.name, "target": made.target, "screens": made.screens, "notes": made.notes,
                                           **manifest_fields(account_code=account_code)}, ensure_ascii=False, indent=1).encode()}
    if any(face.source.parent == own_files.FONTS for face in faces):
        files["fonts/OFL.txt"] = own_files.FONTS / "OFL.txt"
    return files


def _readme(made, faces) -> bytes:
    design = made.design
    blocks = [f"# {design.name}", *engine(made.target).usage(design)]
    names = [(node["code"], screen["nodes"].get(node["id"]), screen["path"]) for screen, one in zip(made.screens, design.screens) for node in _named(one.root)]
    if names:
        blocks += ["## " + tr("代码里用的名称"), "\n".join(f"- `{code}`: {path} · `{at}`" for code, at, path in names)]
    if made.notes:
        blocks += ["## " + tr("和工坊里不一样的地方"), "\n".join(f"- {note}" for note in made.notes)]
    if faces:
        blocks += ["## " + tr("字体"), "\n".join(f"- {face.family} ({face.weight}): " + (face.licence.replace("\n", " ") or tr("字体文件里没有写授权")
                                                if face.embeddable else tr("授权不允许随游戏分发，没有放进来；需要自己取得授权并安装")) for face in faces)]
    return ("\n\n".join([*blocks, report_line()]) + "\n").encode()


def _named(root):
    return [node for node in walk(root) if node.get("code")]
