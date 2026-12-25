"""Whole scenes for game engines: models, motions, effects, sounds, interfaces, lamps, sky and shots as objects of the engine on
its own time line, as a project that opens and plays, as a folder to unpack, or straight into a project of the user.

manifest.py says what a scene is, once for every engine. An engine is a module in ENGINES with

    PLAYS                kinds of LEAVE_OUT that it can play
    FOLDER               where a scene lies in a project it is unpacked into, with {name}
    build(scene, grant)  {path below the folder: bytes, str or Path}, everything of the delivery but the manifest and the README
    shared(scene)        [engine_place.Shared], the scripts it needs
    project(scene)       {path below the root: content}, what makes a project of its own out of it, with {scene} for the folder
    OPENS                what to open of such a project, with {name}
    usage(scene)         lines of the README: what to open, how to play it and what to change where
    differs(scene)       what looks, moves or sounds different there, in words
    FORMATS              those of FORMATS that there are, when it is not all of them
    check_tools(store)             refuses when a program is missing without which nothing can be made, when there is such
    check_project(store, folder)   refuses a project it cannot be used with, when there are such
    check_editor(scene)            refuses the editor that is here when it cannot take this scene, when there are such
    import_with(scene)             only for Unreal: see engine_place.place
"""

from __future__ import annotations

import json
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from ... import scenes
from ...editors import EDITOR_SPECS
from ...engine_place import NAME, RECORD, SHARED, Shared, check_paths, check_ready, deliveries, first_name, place, plain_name, shared_record, unpacked, with_name, write_file
from ...i18n import tr
from ...presets import paid_export
from ...sound_design import deal
from ...store import Problem, Store
from ...workflow import procs
from . import blender, godot, unity, unreal
from .manifest import FILE, SCHEMA, Names, Scene, gathered

ENGINES = {"godot": godot, "unity": unity, "unreal": unreal, "blender": blender}
FORMATS = ("project", "package")  # one that opens by itself, or what is unpacked into one that is there
# What a person may agree to go without: `effects` and `interfaces` where the engine cannot play them, and `sounds` that are still missing.
LEAVE_OUT = ("effects", "sounds", "interfaces")
README = "README.md"


def engine(target: Any):
    """The module of an engine, or an error that says where a scene can go."""
    if target not in ENGINES:
        raise Problem(400, tr("不支持的导出引擎：{target}。可选：{allowed}。", target=target, allowed=", ".join(ENGINES)))
    return ENGINES[target]


# ------------------------------------------------------------------------------------------------- what it goes without
def leave_out(raw: Any) -> list[str]:
    """The checked `leaveOut` of a request."""
    if raw is None:
        return []
    if not isinstance(raw, list) or any(kind not in LEAVE_OUT for kind in raw):
        raise Problem(422, tr("{field} 需要是列表，可用 {names}", field="leaveOut", names="、".join(LEAVE_OUT)), code="SCENE_LEAVE_OUT")
    return raw


def _screen(store: Store, row: dict[str, Any]) -> str:
    """What an interface over the picture is called, for a sentence. Of one that cannot be read, the id."""
    from ... import ui_vector

    try:
        return next((one["name"] for one in ui_vector.load_document(store, row["projectId"])["artboards"] if one["id"] == row["artboardId"]), row["artboardId"])
    except Problem:
        return row["artboardId"]


def without(store: Store, scene: dict[str, Any], target: str) -> dict[str, list[dict[str, Any]]]:
    """What a package of this scene has to go without, by the kinds of LEAVE_OUT."""
    plays = engine(target).PLAYS
    found = {
        "effects": [] if "effects" in plays else [{"id": row["id"], "name": row["name"]} for row in scene["items"] if row["visible"]],
        "sounds": deal.missing(scene),
        "interfaces": [] if "interfaces" in plays else [{"id": row["id"], "name": _screen(store, row)} for row in scene["ui"]],
    }
    return {kind: rows for kind, rows in found.items() if rows}


def without_text(found: dict[str, list[dict[str, Any]]], target: str) -> list[str]:
    names, title = {kind: "、".join(row["name"] for row in rows) for kind, rows in found.items()}, EDITOR_SPECS[target]["name"]
    return [
        *([tr("{engine} 放不了这些特效：{names}。", engine=title, names=names["effects"])] if "effects" in found else []),
        *(deal.missing_text(found["sounds"]) if "sounds" in found else []),
        *([tr("{engine} 放不了这些界面：{names}。", engine=title, names=names["interfaces"])] if "interfaces" in found else []),
    ]


def check_complete(store: Store, scene: dict[str, Any], target: str, allowed: Any) -> dict[str, list[dict[str, Any]]]:
    """What the package goes without, or an error that lists it while `allowed` (`leaveOut`) does not name it."""
    agreed, found = leave_out(allowed), without(store, scene, target)
    asked = {kind: rows for kind, rows in found.items() if kind not in agreed}
    if asked:
        raise Problem(422, " ".join(without_text(asked, target)), code="SCENE_INCOMPLETE", extra={"leaveOut": list(found), **asked})
    return found


# ------------------------------------------------------------------------------------------------------------- outwards
def given(store: Store, *, scene: dict[str, Any] | None = None, scene_id: str | None = None, name: str | None = None) -> tuple[dict[str, Any], str, str]:
    """(scene, ident, title) of a request: a saved scene, or `scene` as it is now, which may be the state of a saved one."""
    saved = scenes.get_scene(store, scene_id, reveal=True) if scene_id is not None else None  # paid designs are opened, `authorize_export` looks at them
    if scene is None and saved is None:
        raise Problem(422, tr("请给出要导出的场景：scene（场景内容）或 sceneId（已保存场景的 ID）。"), code="SCENE_NOT_GIVEN")
    scene = saved["scene"] if scene is None else scene
    scenes.check_scene(scene)
    return scene, scene_id or f"scene-{uuid.uuid4().hex}", (name or "").strip() or (saved["name"] if saved else scene["name"])


def _authorized(store: Store, made: Scene):
    procs.check_stop()  # the last moment before the export of paid content goes on record
    return paid_export.authorize_export(store, target=f"scene_{made.target}", asset_ids=list(made.raw), vfx_items=made.paid)


def _files(made: Scene, grant) -> dict[str, bytes | str | Path]:
    """Everything of a delivery by its path below its folder."""
    files = engine(made.target).build(made, grant)  # it may add names of its own to the manifest
    about = {"schema": SCHEMA, "id": made.ident, "name": made.title, "target": made.target, **grant.manifest_fields(), "licenceNotice": grant.report_line(), **made.about}
    return {**files, FILE: json.dumps(about, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(), README: _readme(made, grant)}


def _differs(made: Scene) -> list[str]:
    """Everything that is not there as it is in the app, in words."""
    focused = any(screen.focus for part in made.documents.values() for screen in part.design.screens)
    return [*without_text(made.about["leftOut"], made.target), *engine(made.target).differs(made),
            *([tr("界面一出现，它第一个可以操作的控件就有焦点，键盘和手柄直接能用，所以显示成有焦点的样子；应用里的画面没有焦点。")] if focused else []), *made.notes]


def _readme(made: Scene, grant) -> str:
    differs = _differs(made)
    return "\n\n".join([
        f"# {made.title}", *engine(made.target).usage(made),
        tr("这里的文件改过以后，再次发送时不会被覆盖，AssetStudio 会列出改过的是哪些。想加自己的东西，新建一个场景，把这个场景放进去再改，更新就不会受影响。"),
        *(["## " + tr("和应用里不一样的地方"), "\n".join(f"- {one}" for one in differs)] if differs else []), grant.report_line()]) + "\n"


def _said(made: Scene, grant, findings: list[dict[str, Any]]) -> dict[str, Any]:
    """What an export or a delivery answers beside where it is."""
    about = made.about
    counts = {"models": len(about["actors"]), "vfx": len(about["effects"]), "audio": len(about["sounds"]), "interfaces": len(about["interfaces"]), "shots": len(about["shots"])}
    return {**grant.manifest_fields(), "licenceNotice": grant.report_line(), "leftOut": about["leftOut"], "counts": counts, "shotFindings": findings,
            "notes": _differs(made)}


def export(store: Store, scene: dict[str, Any], target: str, kind: str, *, title: str, ident: str, allowed: Any = None) -> dict[str, Any]:
    """Writes a scene as `kind`, one of FORMATS, into a new folder of the library: {path, open (what to open), manifestPath, target,
    format, name} and what `_said` says. Nothing is left there when it fails."""
    maker = engine(target)
    if kind not in (formats := getattr(maker, "FORMATS", FORMATS)):
        raise Problem(422, tr("不支持的格式 {format}，可用 {names}", format=kind, names="、".join(formats)), code="SCENE_FORMAT")
    left_out = check_complete(store, scene, target, allowed)
    if hasattr(maker, "check_tools"):
        maker.check_tools(store)
    made = gathered(store, scene, target, ident=ident, title=title, names=Names({}), left_out=left_out)
    grant, name = _authorized(store, made), first_name("scene", ident, title)
    folder, files = maker.FOLDER.format(name=name), {}
    for path, content in unpacked(target, "scene", ident, with_name(_files(made, grant), name)).items():
        files[f"{folder}/{path.replace(NAME, name)}"] = content
    for shared in maker.shared(made):
        files |= {f"{shared.folder}/{path}": content for path, content in unpacked(target, SHARED, shared.folder, shared.files).items()}
        files[f"{shared.folder}/{RECORD}"] = shared_record(shared, unpacked=True)
    if kind == "project":
        files |= {path: content.replace("{scene}", folder).replace(NAME, name).encode() for path, content in maker.project(made).items()}
    destination = _folder(store, "_".join(filter(None, (plain_name(title)[:24], target))))
    check_paths(destination / path for path in files)
    with tempfile.TemporaryDirectory(prefix="scene_", dir=store.stage) as temp:
        stage = Path(temp) / "scene"
        for path, content in files.items():
            write_file(content, stage / path)
        procs.check_stop()
        _move(stage, destination)
    return {"target": target, "format": kind, "name": title, "path": str(destination), "open": str(destination / (maker.OPENS.format(name=name) if kind == "project" else folder)),
            "manifestPath": str(destination / folder / FILE),
            **_said(made, grant, made.findings)}


def send(store: Store, scene: dict[str, Any], target: str, project_path: str, *, title: str, ident: str, replaces: str | None = None, allowed: Any = None) -> dict[str, Any]:
    """Puts a scene into a game project, or its new version where the last one is: the receipt of `engine_place.place` with what `_said` says."""
    maker = engine(target)
    check_ready(store, target, project_path)
    left_out = check_complete(store, scene, target, allowed)
    if hasattr(maker, "check_tools"):
        maker.check_tools(store)
    if hasattr(maker, "check_project"):
        maker.check_project(store, Path(project_path))
    names, notes = _names_there(store, target, project_path, replaces or ident)
    made = gathered(store, scene, target, ident=ident, title=title, names=names, left_out=left_out, project=Path(project_path))
    if hasattr(maker, "check_editor"):
        maker.check_editor(made)
    grant = _authorized(store, made)
    receipt = place(store, kind="scene", ident=ident, title=title, target=target, project_path=project_path, files=_files(made, grant), grant=grant, replaces=replaces,
                    shared=tuple(maker.shared(made)), import_with=maker.import_with(made) if hasattr(maker, "import_with") else None)
    said = _said(made, grant, made.findings)
    return {**receipt, **said, "notes": [*receipt["notes"], *notes, *said["notes"]]}


def _names_there(store: Store, target: str, project_path: str, ident: str) -> tuple[Names, list[str]]:
    """The names that an earlier delivery of a scene gave in this project."""
    folder = next((row["path"] for row in deliveries(store, kind="scene", ident=ident, target=target, project_path=project_path)["updatable"] if row["ident"] == ident), None)
    if folder is None:
        return Names({}), []
    try:
        names = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))["names"]
        if not isinstance(names, dict) or any(not isinstance(name, str) or not name or not name.replace("_", "a").isalnum() for name in names.values()):
            raise ValueError(FILE)
        return Names(names), []
    except (OSError, ValueError, KeyError, TypeError):
        return Names({}), [tr("工程里这个场景的 {file} 读不出来，物体的名称按现在的场景重新取了。", file=FILE)]


def _folder(store: Store, name: str) -> Path:
    parent = store.root / "exports" / "scenes"
    parent.mkdir(parents=True, exist_ok=True)
    return parent / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


def _move(stage: Path, destination: Path) -> None:
    """Retry only the final rename when Windows briefly locks a staged file."""
    backoff = (0.05, 0.1, 0.2, 0.4, 0.8)
    for attempt in range(len(backoff) + 1):
        try:
            # A concurrent export could claim the destination during a retry.
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(destination)
            stage.rename(destination)
            return
        except FileExistsError as exc:
            raise Problem(409, tr("导出目标已存在，未覆盖 {destination}", destination=destination)) from exc
        except OSError as exc:
            code = getattr(exc, "winerror", None)
            if code not in (5, 32, 33):
                raise
            if attempt == len(backoff):
                raise Problem(423, tr("尝试 {n} 次仍无法导出到 {destination}（WinError {code}）。请检查目录写入权限或关闭占用文件的程序后重试。", n=attempt + 1,
                                      destination=destination, code=code), code="SCENE_BUNDLE_LOCKED") from exc
            time.sleep(backoff[attempt])
