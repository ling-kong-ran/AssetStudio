"""Pictures of a scene, through the camera of its shots, with its interfaces over them."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from .. import vfx_textures
from ..i18n import tr
from ..store import Problem, Store
from ..vfx import stage
from . import camera, schema, sets


def _needs(item) -> set[str]:
    return {one["actorId"] for one in (item.get("socketBinding"), *(item.get("pointBindings") or ()), *(item.get("bodyBindings") or ())) if one}


def seen(scene: dict[str, Any], track: dict[str, Any], frame: int) -> dict[str, Any]:
    """The camera of a frame with what its lens is set to (ShotCamera in src/scene/picture/shots.ts)."""
    lens = scene["shots"][camera.shot_at(scene, frame)]["lens"]
    return {**camera.at(track, frame), "lens": {"focus": track["focus"][frame], "fStop": lens.get("fStop"), "sensor": lens.get("sensor", schema.SENSOR)}}


def _interfaces(store: Store, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The interface projects of these rows as they are now, by their id."""
    from .. import ui_vector

    documents = {name: ui_vector.load_document(store, name) for name in {row["projectId"] for row in rows}}
    for row in rows:
        if all(board["id"] != row["artboardId"] for board in documents[row["projectId"]]["artboards"]):
            raise Problem(404, tr("场景里的界面 {id} 不在它的界面工程里", id=row["artboardId"]), code="UI_ARTBOARD")
    return documents


def lacking(store: Store, rows: list[dict[str, Any]]) -> list[str]:
    """What the interfaces of a scene are drawn without: a picture leaves its place empty, a font is another one."""
    from ..ui_design import files, look

    names = sorted({name for document in _interfaces(store, rows).values() for name in look.named_files(document) if files.find(store, name) is None})
    return [tr("画面上的界面少了图片或字体文件：{names}", names=", ".join(names))] if names else []


def _over(store: Store, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """What the page draws the interfaces of a scene from. What it is drawn without, `lacking` says."""
    from ..ui_design import files, look
    from ..ui_design.schema import icons

    if not rows:
        return {}
    documents, faces = _interfaces(store, rows), look.faces()
    places = {name: files.find(store, name) for name in {*faces.values(), *(name for document in documents.values() for name in look.named_files(document))}}
    there = {name: (place.read_bytes(), look.MIMES[place.suffix]) for name, place in places.items() if place}
    return {"over": {"rows": rows, "documents": documents, "icons": icons(), "files": sorted(there), "faces": faces}, "files": there}


def covered(store: Store, rows: list[dict[str, Any]], frame: int, picture: bytes) -> bytes:
    """A PNG of a frame that the view of the app took (src/Viewport.tsx), with the interfaces of the scene over it as `stills` has them."""
    schema.refuse(schema.row_problems(rows, schema.UI, "ui"))
    with vfx_textures.read_texture_image(picture, ("PNG",)) as taken:
        width, height = taken.size
    return stage.covered(picture, frame, width, height, **_over(store, rows)) if rows else picture


def stills(store: Store, scene: dict[str, Any], track: dict[str, Any], files: Mapping[str, bytes], frames: list[int], *, width: int = 640,
           check_cancelled: Callable[[], None] = lambda: None) -> dict[int, bytes]:
    """PNG pictures of these frames in the shape of the scene, with its interfaces. `track`: from `camera.bake`. `files`: the
    GLB of every actor and the compiled effect of every item that is to be seen, by their id; a row without one is left
    out, and an effect is with the actor it needs."""
    actors = [row for row in scene["actors"] if row["id"] in files]
    there = {row["id"] for row in actors}
    items = [row for row in scene["items"] if row["visible"] and row["id"] in files and _needs(row) <= there]
    height = max(1, round(width * track["height"] / track["width"]))
    with stage.scene(
        sets.build(store, scene["set"]), actors=[stage.Actor(files[row["id"]], row) for row in actors],
        # The design is in the file.
        effects=[stage.Effect(files[row["id"]], {k: v for k, v in row.items() if k != "vfx"}) for row in items],
        fps=scene["fps"], check_cancelled=check_cancelled, **_over(store, scene["ui"]),
    ) as capture:
        return {f: capture(f, width, height, seen(scene, track, f)) for f in frames}
