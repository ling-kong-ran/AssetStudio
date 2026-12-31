"""`assetstudio.scene.v2`: a scene as every engine builds it, and the files it is made of.

`gathered` reads a scene once and says everything an engine needs to know, so that no engine works out anything about the scene
by itself. What is wrong with the scene is an error here, before an export is authorized.

    lengths      metres; right-handed, y up, the front of the scene looks along +z
    turn         degrees around the vertical, from +z towards +x
    rotation     [x, y, z, w]
    time         frames of `fps` from 0, unless a name says seconds. `to` and `end` are the first frame that is no longer part
    colours      linear, red green blue; `strength` lux for a sun, candela for the other lamps

    fps, frames, width, height                the picture has this shape
    models     [{id, node, name, bones, clips [{name, seconds}]}]      files of the library, by the id of their asset
    actors     [{id, node, name, model, position, turn, scale, pivot, visible, start, motion, events [{name, frame, bone}]}]
                 a point of the model stands at position + turn * scale * (point - pivot); pivot is in units of the file
                 motion null or {clip (index), speed, loop, seconds (of one round, at speed 1)}: at frame f it is at
                 max(0, f - start) / fps * speed, going round when it loops, else staying at its end
    designs    [{id, node, name, seconds, endless, points, shakes}]    effects; seconds until nothing is left of one that ends
    effects    [{id, node, name, design, position, turn, scale, intensity, quality, visible, start, end, hold, points}]
                 position is where it is at `start`. hold null or {actor, bone, offset}: from then on its place, not its turn, goes
                 along with a bone, `offset` metres along the axes of the bone however large the actor is. points: outside places
                 of the design that follow a bone in the same way, [{point, actor, bone, offset}]; one that is not here moves as
                 its design shows it. bone null: the actor itself. end null: seen to the end of the scene
    takes      [{id, node, name, seconds, loop, channels, rate}]       sounds of the library
    sounds     [{id, node, name, take, start, seconds, volume, muted, category, of}]   volume 1 is as recorded, 1.5 the most.
                 of: the row and its sound that brings it, null for one that a person put there
    documents  [{id, node, name, screens [id]}]                        interface projects
    interfaces [{id, node, name, document, screen, from, to, order}]   the higher order covers the lower
    controls   optional. Physical keys and selected players use scene row ids and original model clip indices.
               An action plays [actionFrom, actionTo) in scene frames, at actionSpeed times the timeline rate.
    shots      [{id, node, name, from, to, cut, sensor, fStop}]        cut: jumps to this shot, else it goes on from the last one
    camera     {position [3 numbers a frame], rotation [4], fov [1], focus [1], near, far}   looks along its -z, fov is the
                 height of the picture in degrees, focus metres. Between frames it goes over evenly, except into a cut
    set        built.json of the set: {scale, lights [{.., node}], haze, finish, nodes, bounds, notes}, see sets.py. Its files are
                 set.glb and sky.hdr. A surface of L cd/m2 becomes L * light before the tone curve. `Scene.around` is a picture laid
                 out like the sky that lights everything from all around in its place, already times `light`
    light      1 / (1.2 * 2 ^ exposure)
    leftOut    what the person agreed to go without, by its kind
    names      the name of everything in the engine, which a later delivery keeps
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ... import scenes
from ...engine_place import Names
from ...i18n import tr
from ...sound_design import engines as sound_engines
from ...sound_design import library
from ...store import Problem, Store
from ...ui_design import engines as ui_engines
from ...vfx import design as vfx_design
from ...vfx import gas
from ...vfx import item as vfx_item
from ...vfx import native
from ...vfx.compile import compile_design
from ...workflow import procs
from .. import bounds, camera, schema, sets
from ..glb import with_normals

SCHEMA = "assetstudio.scene.v2"
FILE = "scene.json"  # the manifest in a delivery
NEAR, FAR = 0.05, 4000.0  # metres in which the camera sees
EFFECT_FPS = 30


@dataclass(frozen=True)
class Scene:
    """The manifest without its licence, and what its files are made from. `effects` holds the design behind each entry of `designs`,
    `raw` the models of the library, with normals on every surface. `project`: the folder of the project it goes into, None where nobody
    can know that."""

    target: str
    ident: str
    title: str
    about: dict[str, Any]
    raw: dict[str, bytes]
    takes: dict[str, bytes]
    effects: dict[str, dict[str, Any]]
    documents: dict[str, ui_engines.Package]
    set: sets.Built
    around: Path  # see sets.around
    paid: list[dict[str, Any]]  # the effects as `paid_export.authorize_export` takes them
    notes: list[str]
    findings: list[dict[str, Any]]  # what is wrong with the shots
    store: Store
    project: Path | None


def gathered(store: Store, scene: dict[str, Any], target: str, *, ident: str, title: str, names: Names, left_out: dict[str, Any], project: Path | None = None) -> Scene:
    """`scene` has passed its check. `left_out`: what the package goes without, see `check_complete`."""
    scene, notes = copy.deepcopy(scene), []
    needed = {hold["actorId"] for row in scene["items"] if row["visible"] for hold in (row.get("socketBinding"), *(row.get("pointBindings") or ()), *(row.get("bodyBindings") or ())) if hold}
    actors = [row for row in scene["actors"] if row["visible"] or row["id"] in needed]
    items = [] if "effects" in left_out else [row for row in scene["items"] if row["visible"]]
    clips = scene["audioClips"]
    rows = [] if "interfaces" in left_out else scene["ui"]
    models, raw = _models(store, actors, names)
    notes += scenes.open_effects(items)
    designs, effects, bake_items = _designs(items, names, notes)
    procs.check_stop()
    cast = bounds.Cast(store, scene)
    track = camera.bake(store, scene)
    takes, waves = _takes(store, clips, target, names)
    for name in dict.fromkeys(name for effect in effects.values() for name in vfx_design.to_simulate(effect["graph"])):
        gas.png(name)  # simulated now, so that a computer that cannot do it says so in time
        procs.check_stop()
    built = sets.build(store, scene["set"])
    procs.check_stop()
    around = sets.around(built)
    procs.check_stop()
    documents = _documents(store, rows, target, notes)
    said, players = built.about, {row["id"]: row for row in designs}
    about = {
        "fps": scene["fps"], "frames": scene["frames"], "width": track["width"], "height": track["height"],
        "models": models, "actors": [_actor(store, scene, row, names) for row in actors],
        "designs": designs, "effects": [_effect(scene, row, cast, players, names) for row in items],
        "takes": takes, "sounds": [_sound(scene, row, names) for row in clips],
        "documents": [{"id": key, "node": names.of("document", key, made.design.name), "name": made.design.name, "screens": [one["id"] for one in made.screens]}
                      for key, made in documents.items()],
        "interfaces": [_interface(row, documents, names) for row in sorted(rows, key=lambda row: row["order"])],
        "shots": _shots(scene, track, names),
        "camera": {**{key: track[key] for key in ("position", "rotation", "fov", "focus")}, "near": NEAR, "far": FAR},
        "set": {**said, "lights": [{**light, "node": names.of("light", light["id"], light["id"])} for light in said["lights"]]},
        "light": 1 / (1.2 * 2 ** said["finish"]["exposure"]), "leftOut": left_out, "names": names.all,
    }
    if "controls" in scene:
        if target in ("godot", "unity"):
            _check_controls(scene["controls"], about)
            about["controls"] = scene["controls"]
        else:
            notes.append(tr("此引擎导出导演时间轴，不包含交互控制。"))
    return Scene(target, ident, title, about, raw, waves, effects, documents, built, around, bake_items, [*notes, *said["notes"]], track["findings"], store, project)


# ------------------------------------------------------------------------------------------------------------ the parts
def _check_controls(controls, about):
    """Check the actual export, after exclusions, clip lookup and effect durations are known."""
    counts = {m["id"]: len(m["clips"]) for m in about["models"]}
    available = {actor["id"]: counts[actor["model"]] for actor in about["actors"] if actor["visible"]}
    windows = {
        "itemIds": {row["id"]: (row["start"], row["end"]) for row in about["effects"]},
        "interfaceIds": {row["id"]: (row["from"], row["to"]) for row in about["interfaces"]},
        "audioIds": {row["id"]: (row["start"], row["start"] + row["seconds"] * about["fps"]) for row in about["sounds"]},
    }

    def require(ids, rows, action=None):
        for ident in ids:
            if ident not in rows:
                raise Problem(422, tr("导出场景缺少操控绑定的行 {id}。", id=ident), code="SCENE_CONTROL_BINDING")
            if action:
                start, end = rows[ident]
                if start >= action["actionTo"] or (end is not None and end <= action["actionFrom"]):
                    raise Problem(422, tr("行 {id} 与按键 {key} 的播放区间没有重叠。", id=ident, key=action["key"]), code="SCENE_CONTROL_BINDING")

    require(controls["hudIds"], windows["interfaceIds"])
    for player in controls["players"]:
        actor = player["actorId"]
        require([actor], available)
        for clip in [player.get("idleClip"), player.get("moveClip"), *(a.get("clipIndex") for a in player["actions"])]:
            if clip is not None and not 0 <= clip < available[actor]:
                raise Problem(422, tr("所选动作序号 {index} 不存在。", index=clip), extra={"actorId": actor})
        for action in player["actions"]:
            for key, rows in windows.items():
                require(action[key], rows, action)


def _models(store: Store, actors: list[dict[str, Any]], names: Names) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    models, raw = [], {}
    for actor in actors:
        asset = actor["assetId"]
        if asset in raw:
            continue
        body = bounds.model(store, asset)
        if not len(body.points):
            raise Problem(422, tr("「{id}」缺少可见网格，请先将动作绑定到具体角色模型后再组装场景。", id=actor["id"]), code="CHARACTER_BINDING_REQUIRED",
                          extra={"actorId": actor["id"], "assetId": asset})
        raw[asset], title, gltf = with_normals(store.read_asset_bytes(asset, purpose="internal")), store.asset(asset)["name"], body.doc.gltf
        clips = [{"name": clip.get("name") or f"Animation_{i}", "seconds": body.clips[i]["length"]} for i, clip in enumerate(gltf.get("animations") or ())]
        models.append({"id": asset, "node": names.of("model", asset, title), "name": title, "bones": bool(gltf.get("skins")), "clips": clips})
    return models, raw


def _actor(store: Store, scene: dict[str, Any], row: dict[str, Any], names: Names) -> dict[str, Any]:
    clips = bounds.model(store, row["assetId"]).clips
    if row["clipIndex"] >= max(1, len(clips)):
        raise Problem(422, tr("所选动作序号 {index} 不存在。", index=row["clipIndex"]), extra={"actorId": row["id"]})
    motion = {"clip": row["clipIndex"], "speed": row["speed"], "loop": row["loop"], "seconds": clips[row["clipIndex"]]["length"]} if clips else None
    return {**_stands(row), "node": names.of("actor", row["id"], row["name"]), "model": row["assetId"], "pivot": row["pivot"], "start": row["startFrame"], "motion": motion,
            "events": [{"name": one["name"], "frame": row["startFrame"] + one["frame"], "bone": one.get("socket")} for one in row.get("events") or ()]}


def _stands(row: dict[str, Any]) -> dict[str, Any]:
    return {"id": row["id"], "name": row["name"], "position": [row["x"], row["y"], row["z"]], "turn": row["rotation"], "scale": row["scale"], "visible": row["visible"]}


def _designs(items: list[dict[str, Any]], names: Names, notes: list[str]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Every design once, under the id of the first effect that shows it."""
    designs, effects, paid = [], {}, []
    for row in items:
        portable = scenes.bake_item(row)
        paid.append(portable)
        effect = vfx_item.source(portable, row["id"])
        native.check_ported(effect["graph"])
        if loose := check_point_bindings(row, effect["graph"]):
            notes.append(loose_points(effect["name"], loose))
        if loose := check_body_bindings(row, effect["graph"]):
            notes.append(loose_bodies(effect["name"], loose))
        if (marker := (row.get("triggerEvent") or {}).get("marker")) is not None:
            vfx_item.marker_frame(effect["graph"]["design"], marker)  # refused when the design has no such moment; `startFrame` counts it already
        same = next((key for key, other in effects.items() if (other["graph"], other["color"]) == (effect["graph"], effect["color"])), None)
        row["design"] = same or row["id"]
        if same:
            continue
        header, effects[row["id"]] = compile_design(effect["graph"], color=effect["color"]).header, effect
        last = header["phases"][-1]
        designs.append({"id": row["id"], "node": names.of("design", row["id"], effect["name"]), "name": effect["name"], "seconds": (header["total"] + last["tail"]) / EFFECT_FPS,
                        "endless": last["loop"], "points": [one["name"] for one in header["points"]],
                        "shakes": any(draw["type"] == "shake" for phase in header["phases"] for draw in phase["draws"])})
    return designs, effects, paid


def _effect(scene: dict[str, Any], row: dict[str, Any], cast: bounds.Cast, designs: dict[str, dict[str, Any]], names: Names) -> dict[str, Any]:
    held, design = row.get("socketBinding"), designs[row["design"]]
    end = row["startFrame"] + design["seconds"] * scene["fps"]
    return {**_stands(row), "position": cast.stands(row, [row["startFrame"]])[0].round(6).tolist(), "node": names.of("effect", row["id"], row["name"]), "design": row["design"],
            "intensity": row["intensity"], "quality": row.get("quality") or "high", "start": row["startFrame"], "end": None if design["endless"] else end,
            "hold": _bone(held, [row["x"], row["y"], row["z"]]) if held and held["mode"] == "follow" else None,
            "points": [{"point": one["point"], **_bone(one, one.get("offset") or [0, 0, 0])} for one in row.get("pointBindings") or ()]}


def _bone(held: dict[str, Any], offset: list[float]) -> dict[str, Any]:
    return {"actor": held["actorId"], "bone": None if held["boneName"] == schema.WHOLE else held["boneName"], "offset": offset}


def _takes(store: Store, clips: list[dict[str, Any]], target: str, names: Names) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    for clip in {clip["audioId"]: clip for clip in clips}.values():
        try:
            library.path(store, clip["audioId"])
        except Problem as exc:
            raise Problem(exc.status, tr("场景用到的声音「{name}」已经不在音效库里。换一个声音，或把它从时间轴上删掉。", name=clip["name"]), code="SCENE_SOUND_GONE") from exc
    idents = list(dict.fromkeys(clip["audioId"] for clip in clips))
    found = {take.id: (take, sound.loop) for sound in sound_engines.gathered(store, idents, target) for take in sound.takes}
    rows = [{"id": ident, "node": names.of("take", ident, take.name), "name": take.name, "seconds": take.seconds, "loop": loop, "channels": take.channels, "rate": take.rate}
            for ident in idents for take, loop in [found[ident]]]
    return rows, {ident: found[ident][0].wav for ident in idents}


def _sound(scene: dict[str, Any], clip: dict[str, Any], names: Names) -> dict[str, Any]:
    by = clip.get("by")
    owner = next(row for row in (*scene["actors"], *scene["items"]) if row["id"] == by["row"]) if by else None
    rule = next((one for one in owner.get("sounds") or () if one["id"] == by["sound"]), None) if owner else None
    # The sounds that one row brings for one reason are one voice on the time line.
    node = names.of("sound", f"{by['row']}/{by['sound']}", " ".join((owner["name"], (rule or {}).get("name") or clip["name"]))) if by else names.of("sound", clip["audioId"], clip["name"])
    return {"id": clip["id"], "node": node, "name": clip["name"], "take": clip["audioId"], "start": clip["startFrame"], "seconds": clip["durationSec"], "volume": clip["volume"],
            "muted": clip["muted"], "category": clip["category"], "of": by}


def _documents(store: Store, rows: list[dict[str, Any]], target: str, notes: list[str]) -> dict[str, ui_engines.Package]:
    from ... import ui_vector

    out = {}
    for ident in dict.fromkeys(row["projectId"] for row in rows):
        document = ui_vector.load_document(store, ident)
        wanted = list(dict.fromkeys(row["artboardId"] for row in rows if row["projectId"] == ident))
        if gone := [board for board in wanted if all(one["id"] != board for one in document["artboards"])]:
            raise Problem(404, tr("场景里的界面 {id} 不在它的界面工程里", id=gone[0]), code="UI_ARTBOARD")
        out[ident] = made = ui_engines.package(store, document, target, only=wanted, check_cancelled=procs.check_stop)
        notes += [f"{made.design.name}: {note}" for note in made.notes]
    return out


def _interface(row: dict[str, Any], documents: dict[str, ui_engines.Package], names: Names) -> dict[str, Any]:
    name = next(screen["name"] for screen in documents[row["projectId"]].screens if screen["id"] == row["artboardId"])
    return {"id": row["id"], "node": names.of("interface", row["id"], name), "name": name, "document": row["projectId"], "screen": row["artboardId"],
            "from": row["from"], "to": row["to"], "order": row["order"]}


def _shots(scene: dict[str, Any], track: dict[str, Any], names: Names) -> list[dict[str, Any]]:
    starts = [shot["from"] for shot in scene["shots"]] + [scene["frames"]]
    return [{"id": shot["id"], "node": names.of("shot", shot["id"], shot["name"]), "name": shot["name"], "from": start, "to": to, "cut": start in track["cuts"],
             "sensor": shot["lens"].get("sensor", schema.SENSOR), "fStop": shot["lens"].get("fStop")} for shot, start, to in zip(scene["shots"], starts, starts[1:])]


# ------------------------------------------------------------------------------------------------------ outside points
def check_point_bindings(item: dict[str, Any], graph: dict[str, Any] | None, actor_ids=None) -> list[str]:
    """Bindings name a point of the design and an actor of the scene. Returns the points that nothing in the scene moves:
    they move as the design's preview says. Without a `graph` the design is not known yet, and only the rest is checked."""
    rows = item.get("pointBindings") or []
    if actor_ids is not None:
        scenes.check_bindings(rows, f"{item['id']}.pointBindings", actor_ids)
    if graph is None:
        return []
    known = graph["design"].get("points", {})
    for row in rows:
        if row["point"] not in known:
            raise Problem(422, tr("特效「{id}」没有外部点 {point}，可用：{names}。", id=item["id"], point=row["point"], names=", ".join(known) or "-"))
    bound = {row["point"] for row in rows}
    return [name for name in vfx_item.points(graph) if name not in bound]


def check_body_bindings(item: dict[str, Any], graph: dict[str, Any] | None, actor_ids=None) -> list[str]:
    """The same for the models that its layers lie on or leave. For the returned ones stands what the design's preview says."""
    rows = item.get("bodyBindings") or []
    if actor_ids is not None:
        scenes.check_bindings(rows, f"{item['id']}.bodyBindings", actor_ids, "bodyBindings")
    if graph is None:
        return []
    known = graph["design"].get("bodies", {})
    for row in rows:
        if row["body"] not in known:
            raise Problem(422, tr("特效「{id}」没有外部模型 {body}，可用：{names}。", id=item["id"], body=row["body"], names=", ".join(known) or "-"))
    bound = {row["body"] for row in rows}
    return [name for name in vfx_item.bodies(graph) if name not in bound]


def loose_points(name: str, points: list[str]) -> str:
    return tr("特效「{name}」的外部点 {points} 没有绑定到角色，按设计里的预览运动。", name=name, points=", ".join(points))


def loose_bodies(name: str, bodies: list[str]) -> str:
    return tr("特效「{name}」的外部模型 {bodies} 没有绑定到角色，画面上是设计里的替身。", name=name, bodies=", ".join(bodies))
