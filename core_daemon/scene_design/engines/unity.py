"""A scene as a prefab, a scene and a Timeline of Unity 6000.3: its models, lamps, cameras, effects, sounds and interfaces are objects
of their own, and one PlayableDirector moves them all. For URP, or for the built-in render pipeline when it goes into a project that has it.

Unity counts x the other way (unity_models.py), and what looks along its -z in the scene looks along +z there.

Light. A lamp of intensity 1 gives a white surface that faces it the light 1, where a lux gives it 1 / pi, so
intensity = strength * light / pi, and the numbers before the tone curve are those of the app. The few things Unity has no component
for are in the scripts of bridges/scene/unity.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ... import blender
from ...engine_place import NAME, SHARED, Shared, as_part, bridge_scripts, unity_guid
from ...i18n import tr
from ...ui_design import engines as ui_engines
from ...ui_design.engines import unity as interfaces
from ...unity.files import CLIP, CUBE, MAIN, MAIN_SCRIPT, PICTURE, SOUND, SURFACE, Instance, Node, Prefab, Ref, imported, native as written_by_unity, rgba, settings, straight
from ...unity.materials import Materials, material, shaders, texture, written
from ...vfx import native
from ...workflow.edits import read_glb_bytes, write_glb_bytes
from .. import bounds, sets
from ..spread import with_copies
from . import unity_parts as parts
from . import unity_controls, unity_project
from .manifest import Names, Scene
from .places import around, frames_of, reach, towards
from .unity_models import Model, Track, animation, clip, curve, models, one_way, there, tracks, turned
from .unity_timeline import Timeline

PLAYS = frozenset({"effects", "interfaces"})
FOLDER = "Assets/AssetStudioScenes/Scenes/{name}"
RUNTIME = "Assets/AssetStudioScenes/Runtime"
OPENS = ""  # Unity opens the folder itself
check_project = unity_project.check
check_tools = blender.executable  # makes the models
SET = "set"  # the model of the set among those of the library, whose ids are longer
HERE = imported("GameObject"), imported("Transform")  # the first object of a model
EFFECT = -3263893289369040623, -5235480671249095915, 2012489617475383448, 7777675947355839528  # GameObject, Transform, StudioEffect and prefab of an effect
SCREEN = 3025802214702045767, 2581552890016429675, 5011684295449889604  # GameObject, Transform and UIDocument of a screen
PLACES = {"translation": "m_LocalPosition", "rotation": "m_LocalRotation", "scale": "m_LocalScale"}
SOFT_EDGE = 0.3  # share of the half angle of a spot over which it fades (SOFT_EDGE in src/scene/picture/lights.ts)
WIDEST, SHADED = 179.0, 150.0  # degrees of a spot: the most there is, and the most over which one picture of its shadows stays fine
USUAL = 5.0  # metres from a lamp that is aimed at nothing to what it lights
SKY_TINT = 0.98347  # what the panorama shader leaves of the light of its picture


def shared(made: Scene) -> list[Shared]:
    root = bridge_scripts() / "scene" / "unity"
    return [Shared(RUNTIME, {file.name: file for file in sorted(root.iterdir())}), shaders(), *([native.shared_player("unity")] if made.effects else []),
            *({part.shared.folder: part.shared for part in made.documents.values() if part.shared}.values())]


def build(made: Scene, grant) -> dict[str, bytes | str | Path]:
    return _Package(made, grant).all()


def project(made: Scene) -> dict[str, str]:
    return unity_project.files(made)


def _urp(made: Scene) -> bool:
    return made.project is None or unity_project.pipeline(made.project) is not None


def usage(made: Scene) -> list[str]:
    return [
        tr("Unity 6000.3 以上，{pipeline} · 打开场景 {scene}，按播放就开始：模型、灯光、天空、相机、特效和界面都是独立的物体。", scene=f"`{NAME}.unity`",
           pipeline="URP" if _urp(made) else "Built-in Render Pipeline"),
        *([tr("这个场景默认由玩家操作。移动和动作键见 {component}，要用原来的演出，在那里关闭 {option}，在根物体的 {director} 打开 {play}。",
              component="`Controls > Studio Scene Controls`", option="`Run On Start`", director="`Playable Director`", play="`Play On Awake`")] if made.about.get("controls") else []),
        *([tr("这里的材质是给 URP 的。工程用的是内置渲染管线时，请在应用里直接发送到那个工程，材质和灯光会按它的管线来写。")] if made.project is None else []),
        tr("在层级窗口选中 {root}，打开 {window}，就能拖动时间：角色、特效、声音、镜头和界面各有自己的轨道，可以移动、拉长、替换。", root=f"`{made.about['names']['scene/scene']}`",
           window="`Window > Sequencing > Timeline`"),
        tr("放进自己的关卡时，把预制体 {prefab} 拖进去，由游戏调用 {play}；播完或停下时会发出 {stopped}，它的镜头、特效、声音和界面随之收起，画面回到你的相机。要用关卡自己的天空和灯光，关掉它下面的 {set}。",
           prefab=f"`{NAME}.prefab`", play="`Play()`", stopped="`stopped`", set="`Set`"),
        tr("编辑时关卡显示的还是自己的天空，运行后才换成场景的。想在编辑时就看到，在 {set} 上右键组件 {component}，选 {item}。", set="`Set`", component="`Studio Set`", item="`Give Its Sky To This Level`"),
        tr("想让别的东西跟着骨骼，在 {cast} 下面的角色里找到那根骨骼，把东西放到它下面。换成自己的角色时，把角色放进 {cast}，再把时间轴上那条轨道的对象换成它。", cast="`Cast`"),
        f"```csharp\nusing UnityEngine;\nusing UnityEngine.Playables;\n\npublic class Opening : MonoBehaviour\n{{\n    [SerializeField] PlayableDirector scene; // {NAME}.prefab\n\n"
        "    void Start()\n    {\n        scene.stopped += director => Debug.Log(\"over\");\n        scene.Play();\n    }\n}\n```",
    ]


def differs(made: Scene) -> list[str]:
    about, urp = made.about, _urp(made)
    haze, finish, lamps = about["set"]["haze"], about["set"]["finish"], {light["type"] for light in about["set"]["lights"]}
    out = [tr("天空、地面和墙壁反射过来的光已经在应用里算好，放在 {file} 里。在 Unity 里移动灯、墙或屋顶后，这部分光不会跟着变；需要时可以自己烘焙光照。", file="`set/around.hdr`"),
           tr("屋顶下面和角落里照不到天空的地方，在这里会比应用里略亮。")]
    if haze and haze["falloff"]:
        out.append(tr("Unity 自带的雾高处和低处一样浓，这里按镜头的平均高度取浓度，高处和低处会和应用里略有不同。"))
    if haze and haze["sky"]:
        out.append(tr("Unity 自带的雾只有一个颜色，这里取天边一圈的平均值，迎着光的方向会和应用里略有不同。"))
    if "area" in lamps:
        out.append(tr("Unity 的面光源只能烘焙，这里换成同样亮的宽角度聚光灯，影子的边缘不会随距离变软，光滑表面上的反光也更小。"))
    if any(sound["volume"] > 1 for sound in about["sounds"]):
        out.append(tr("Unity 不能把声音放得比原来更响，音量超过 100% 的声音在这里是 100%。"))
    if any(design["shakes"] for design in about["designs"]):
        out.append(tr("特效带来的镜头震动只在游戏运行时出现，在编辑器里拖动时间时看不到。"))
    if not urp:
        lost = [name for name, there_is in ((tr("虚化"), any(shot["fStop"] for shot in about["shots"])), (tr("泛光"), finish["bloom"])) if there_is]
        out += [tr("内置渲染管线没有这些镜头效果，画面里不会出现：{names}。", names="、".join(lost))] if lost else []
        if lamps - {"sun"}:
            out.append(tr("内置渲染管线里灯光随距离变暗的方式不同，这里让灯在它照向的地方和应用里一样亮，更近和更远处会有出入。"))
    return [*out, *(unity_project.advice(made) if made.project else [])]


# ------------------------------------------------------------------------------------------------------------ the scene
class _Package:
    def __init__(self, made: Scene, grant):
        self.made, self.grant, self.about, self.urp = made, grant, made.about, _urp(made)
        self.fps, self.length = made.about["fps"], made.about["frames"] / made.about["fps"]
        self.files: dict[str, bytes | str | Path] = {}
        self.names, self.prefab = Names(self.about["names"]), Prefab("scene")
        self.line = Timeline("timeline", self.guid("timeline.playable"), self.fps, self.length)
        self.cast: dict[str, tuple[dict[str, Any], Node, Instance, Model]] = {}
        self.held: dict[tuple, int] = {}
        self.controls = unity_controls.Bindings(self.about)

    def guid(self, path: str) -> str:
        return unity_guid("scene", self.made.ident, path)

    def put(self, path: str, content: bytes | str | Path, how: tuple[str, dict[str, Any]]) -> str:
        """Writes a file and how Unity imports it, and says its identity."""
        self.files[path], self.files[f"{path}.meta"] = content, settings(*how, self.guid(path))
        return self.guid(path)

    @staticmethod
    def script(name: str, of: str = RUNTIME) -> Ref:
        return Ref(4800000 if name.endswith(".shader") else MAIN_SCRIPT, unity_guid(SHARED, of, name))

    def behaviour(self, part: str, script: str, fields: dict[str, Any], of: str = RUNTIME) -> tuple[str, str, dict[str, Any]]:
        return part, "MonoBehaviour", parts.component(self.script(script, of).guid, fields)

    def seconds(self, frame: float) -> float:
        return frame / self.fps

    def lasts(self, start: float, end: float | None) -> float:
        """Seconds from one frame to another. What is there to the end is there for a frame more, so that nothing goes at the last moment."""
        whole = self.about["frames"]
        return self.seconds((whole + 1 if end is None or end >= whole else end) - start)

    def all(self) -> dict[str, bytes | str | Path]:
        about, file = self.about, self.prefab
        copies = _written_out(self.made.set.file("set.glb").read_bytes(), about["set"]["nodes"])
        self.models = models(self.made.store, {**self.made.raw, SET: copies})
        self.motions = {row["id"]: self.model(row) for row in about["models"]}
        title = self.names.of("scene", "scene", self.made.title)
        root = file.object("scene", title, None, [("director", "PlayableDirector", self.line.director())])
        surroundings = self.set(root, copies)
        self.group("Cast", root, about["actors"], self.actor)
        self.group("Effects", root, [row for row in about["effects"] if row["visible"]], self.effect)
        self.group("Cameras", root, about["shots"], self.shot, [("Animator", "Animator", parts.animator())])
        self.group("Sounds", root, self.voices(), self.voice)
        self.group("Interfaces", root, about["interfaces"], self.interface)
        if about.get("controls"):
            fields = self.controls.fields(self)
            file.object("controls", "Controls", root, [self.behaviour("input", "StudioSceneControls.cs", fields)])
        self.put("timeline.playable", self.line.bytes(), written_by_unity(MAIN))
        self.put(f"{NAME}.prefab", file.text(), parts.PREFAB)
        self.put(f"{NAME}.unity", self.level(root, title, surroundings), parts.OTHER)
        about["names"] = self.names.all
        return self.files

    def group(self, title: str, root: Node, rows: list, one, components=()) -> None:
        if rows:
            node, track = self.prefab.object(title, title, root, components), self.line.track("Group", title, title)
            for row in rows:
                one(row, node, track)

    # ---------------------------------------------------------------------------------------------- models and motions
    def model(self, row: dict[str, Any]) -> list[list[Track]]:
        """Writes a model and the motions that are used of it, and says all its motions."""
        made, raw = self.models[row["id"]], self.made.raw[row["id"]]
        self.fbx(made, read_glb_bytes(raw), f"models/{row['node']}.fbx", f"models/{row['node']}", lambda index: 1)
        found, uses = tracks(raw, made), [actor["motion"] for actor in self.about["actors"] if actor["model"] == row["id"] and actor["motion"]]
        uses.extend(self.controls.motions(row))
        for index in dict.fromkeys(motion["clip"] for motion in uses):
            title = self.motion(row, index)
            loops = any(motion["loop"] for motion in uses if motion["clip"] == index)
            self.put(f"motions/{row['node']}/{title}.anim", clip(title, made, found[index], row["clips"][index]["seconds"], loops, self.fps), written_by_unity(CLIP))
        return found

    def motion(self, model: dict[str, Any], index: int) -> str:
        name = model["clips"][index]["name"]
        return self.names.of(f"motion of {model['id']}", f"{index} {name}", name)

    def fbx(self, made: Model, doc, file: str, folder: str, shines) -> None:
        """Writes a model, and its materials and their pictures into a folder."""
        title = Path(file).stem
        worn = Materials(doc, folder, title, urp=self.urp, put=self.put, named=self.names.of, shines=shines)
        self.put(file, made.fbx, parts.model(worn.all(made.materials)))
        self.made.notes.extend(worn.differences())

    def actor(self, row: dict[str, Any], group: Node, line: int) -> None:
        about = next(model for model in self.about["models"] if model["id"] == row["model"])
        made, motion = self.models[row["model"]], row["motion"]
        node = self.prefab.object(f"actor {row['id']}", row["node"], group, **_stands(row))
        # In its first pose also before the time line plays, and seen wherever its motion takes it.
        changes = [(imported("Transform", made.nodes[track.node].path), f"{PLACES[track.path]}.{axis}", float(value))
                   for track in (self.motions[row["model"]][motion["clip"]] if motion else ()) if track.path in PLACES for axis, value in zip("xyzw", track.values[0])]
        for index, kind in made.draws.items():
            at = imported(kind, made.nodes[index].path)
            changes += [(at, "m_UpdateWhenOffscreen", 1)] if kind == "SkinnedMeshRenderer" else []
            changes += [] if row["visible"] else [(at, "m_Enabled", 0)]
        model = self.prefab.instance(f"model of {row['id']}", self.guid(f"models/{about['node']}.fbx"), node, root=HERE, name="Model",
                                     position=there(-np.array(row["pivot"], float), "translation"), changes=changes)
        self.cast[row["id"]] = row, node, model, made
        if motion:
            title, start = self.motion(about, motion["clip"]), row["start"]
            track = self.line.track("Animation", f"actor {row['id']}", row["node"], group=line, moves=model.gets("Animator", "Animator", parts.animator()))
            once = max(motion["seconds"] / motion["speed"], 1 / self.fps)
            self.line.motion(track, f"motion of {row['id']}", title, self.seconds(start), max(self.lasts(start, None), 1 / self.fps) if motion["loop"] else once,
                             Ref(CLIP, self.guid(f"motions/{about['node']}/{title}.anim"), 2), speed=motion["speed"], loop=motion["loop"])

    def hold(self, held: dict[str, Any]) -> int:
        """The Transform of the object that is where something is held."""
        row, node, model, made = self.cast[held["actor"]]
        bone, offset = held["bone"], np.array(held["offset"], float)
        key = json.dumps([row["id"], bone, *offset.tolist()])
        if key not in self.held:
            title = self.names.of(f"hold of {row['id']}", key, f"{bone or 'Whole'} hold")
            if bone is None:
                self.held[key] = self.prefab.object(f"hold {key}", title, node, position=there(offset / row["scale"], "translation")).transform
            else:
                path, at = made.within(bounds.model(self.made.store, row["model"]).names[bone], offset / row["scale"])
                self.held[key] = model.holds(f"hold {key}", title, (imported("GameObject", path), imported("Transform", path)), position=at).transform
        return self.held[key]

    # -------------------------------------------------------------------------------------------------------- effects
    def effect(self, row: dict[str, Any], group: Node, line: int) -> None:
        design = next(one for one in self.about["designs"] if one["id"] == row["design"])
        folder, (root, _, player) = f"effects/{design['node']}", EFFECT[:3]
        file = f"{folder}/{design['node']}{native.ENTRY['unity']}"
        if file not in self.files:
            files = native.delivery(self.made.effects[design["id"]], "unity", self.grant)
            files.pop("README.txt")
            self.files |= as_part("unity", files, design["node"], ("vfx", design["id"]), ("scene", self.made.ident), folder)
        changes = [(player, "autoPlay", 0), (player, "intensity", float(row["intensity"])), (player, "quality", ("low", "medium", "high").index(row["quality"]))]
        changes += [(player, "points.Array.size", len(row["points"]))] if row["points"] else []
        for i, one in enumerate(row["points"]):
            changes += [(player, f"points.Array.data[{i}].name", one["point"]), (player, f"points.Array.data[{i}].source", Ref(self.hold(one)))]
        made = self.prefab.instance(f"effect {row['id']}", self.guid(file), group, root=EFFECT[:2], whole=EFFECT[3], name=row["node"], changes=changes, **_stands(row))
        if row["hold"]:
            made.gets("PositionConstraint", "PositionConstraint", parts.follows(self.hold(row["hold"])))
        # A frame more than all of it, so that nothing of its last moment stays.
        lasts = self.lasts(row["start"], None) if design["endless"] else design["seconds"] + 1 / self.fps
        self.line.control(self.line.track("Control", f"effect {row['id']}", row["node"], group=line), f"effect {row['id']}", design["name"], self.seconds(row["start"]), max(lasts, 1 / self.fps),
                          made.inner(root, "GameObject"), shows=False)
        self.controls.effects[row["id"]] = Ref(made.inner(root, "GameObject"))

    # --------------------------------------------------------------------------------------------------------- sounds
    def voices(self) -> list[list[dict[str, Any]]]:
        for take in self.about["takes"]:
            self.put(f"sounds/{take['node']}.wav", self.made.takes[take["id"]], parts.SOUNDS)
        voices: dict[str, list[dict[str, Any]]] = {}
        for sound in sorted(self.about["sounds"], key=lambda sound: sound["start"]):
            voices.setdefault(sound["node"], []).append(sound)
        return [*voices.values()]

    def voice(self, sounds: list[dict[str, Any]], group: Node, line: int) -> None:
        title, takes, lanes = sounds[0]["node"], {row["id"]: row for row in self.about["takes"]}, []
        for sound in sounds:  # the time line blends sounds that overlap on a track, so each of them gets one
            free = (lane for lane in lanes if lane[-1]["muted"] == sound["muted"] and self.seconds(sound["start"] - lane[-1]["start"]) >= lane[-1]["seconds"])
            lane = next(free, None)
            lanes.append([sound]) if lane is None else lane.append(sound)
        self.prefab.object(f"voice {title}", title, group, [(f"source {i}", "AudioSource", parts.voice()) for i in range(len(lanes))])
        for i, lane in enumerate(lanes):
            track = self.line.track("Audio", f"voice {title} {i}", title, group=line, moves=self.prefab.component(f"voice {title}", f"source {i}"), muted=lane[0]["muted"])
            for sound in lane:
                take = takes[sound["take"]]
                self.line.sound(track, f"sound {sound['id']}", sound["name"], self.seconds(sound["start"]), sound["seconds"], Ref(SOUND, self.guid(f"sounds/{take['node']}.wav")),
                                min(sound["volume"], 1), take["loop"])

    # -------------------------------------------------------------------------------------------------------- cameras
    def shot(self, shot: dict[str, Any], group: Node, line: int) -> None:
        about, track = self.about, self.about["camera"]
        if shot is about["shots"][0]:
            self.cuts = self.line.track("Control", "Shots", "Shots", group=line)
            self.moves = self.line.track("Animation", "Camera moves", "Moves", group=line, moves=self.prefab.component("Cameras", "Animator"))
        frames = frames_of(about["shots"], shot)
        long = shot["sensor"] / 2 / np.tan(np.radians(np.array(track["fov"])[frames]) / 2)
        rows = {"places": there(np.reshape(track["position"], (-1, 3))[frames], "translation"), "turns": one_way(_looking(np.reshape(track["rotation"], (-1, 4))[frames])),
                "m_FocalLength": long[:, None], "m_FocusDistance": np.array(track["focus"])[frames][:, None]}
        lens = parts.camera(fov=track["fov"][shot["from"]], sensor=(shot["sensor"] * about["width"] / about["height"], shot["sensor"]), length=long[0], focus=track["focus"][shot["from"]],
                            aperture=shot["fStop"] or 22, near=track["near"], far=track["far"])
        more = [("data", "MonoBehaviour", parts.camera_data())] if self.urp else [
            self.behaviour("picture", "StudioPicture.cs", {"shader": self.script("Picture.shader"), "vignette": about["set"]["finish"]["vignette"]})]
        more += [self.behaviour("lens", "StudioLens.cs", {})] if shot["fStop"] and self.urp else []
        more += [self.behaviour("shake", "StudioCameraShake.cs", {}, native.PLAYER["unity"])] if any(design["shakes"] for design in about["designs"]) else []
        eye = self.prefab.object(f"shot {shot['id']}", shot["node"], group, [("camera", "Camera", lens), *more], position=rows["places"][0], rotation=rows["turns"][0], active=False)
        self.line.control(self.cuts, f"shot {shot['id']}", shot["name"], self.seconds(shot["from"]), self.lasts(shot["from"], shot["to"]), eye.object, shows=True)
        times = np.array(frames) / self.fps - self.seconds(shot["from"])
        if moving := {what: straight(times, values) for what, values in rows.items() if np.abs(values - values[0]).max() > 1e-7}:
            by_path = {what: [{"curve": moving[what], "path": shot["node"]}] if what in moving else [] for what in ("places", "turns")}
            content = animation(shot["node"], times[-1], False, self.fps, moves=by_path["places"], turns=by_path["turns"],
                                floats=[curve(shot["node"], "Camera", what, moving[what]) for what in ("m_FocalLength", "m_FocusDistance") if what in moving])
            file = self.put(f"cameras/{shot['node']}.anim", content, written_by_unity(CLIP))
            self.line.motion(self.moves, f"moves of {shot['id']}", shot["name"], self.seconds(shot["from"]), self.lasts(shot["from"], shot["to"]), Ref(CLIP, file, 2), holds=False)

    # ----------------------------------------------------------------------------------------------------- interfaces
    def interface(self, row: dict[str, Any], group: Node, line: int) -> None:
        document = next(one for one in self.about["documents"] if one["id"] == row["document"])
        part, folder = self.made.documents[document["id"]], f"interfaces/{document['node']}"
        if f"{folder}/{interfaces.PANEL}" not in self.files:
            self.files |= as_part("unity", ui_engines.delivery(part, self.grant), document["node"], ("ui", part.ident), ("scene", self.made.ident), folder)
        # What lies over what is said between panels, and two documents never share one.
        above = 1 + self.about["interfaces"].index(row)
        panel = self.put(f"interfaces/{row['node']}.asset", interfaces.panel_at(self.files[f"{folder}/{interfaces.PANEL}"], row["node"], above), written_by_unity(MAIN))
        screen = next(one for one in part.screens if one["id"] == row["screen"])
        made = self.prefab.instance(f"interface {row['id']}", self.guid(f"{folder}/{screen['path']}"), group, root=SCREEN[:2], name=row["node"],
                                    changes=[(SCREEN[0], "m_IsActive", 0), (SCREEN[2], "m_PanelSettings", Ref(MAIN, panel, 2))])
        target = made.inner(SCREEN[0], "GameObject")
        self.controls.screens[row["id"]] = Ref(target)
        track = self.line.track("Activation", f"interface {row['id']}", row["node"], group=line, moves=target)
        self.line.shown(track, f"interface {row['id']}", row["name"], self.seconds(row["from"]), self.lasts(row["from"], row["to"]))

    # -------------------------------------------------------------------------------------------------------- the set
    def set(self, root: Node, copies: bytes) -> dict[str, Any]:
        """Writes the set as a prefab of its own, and says what a level needs to know of what is around it."""
        about, light, file, doc = self.about["set"], self.about["light"], Prefab("set"), read_glb_bytes(copies)
        own = {part["material"] for node in doc.gltf["nodes"] if not node["extras"]["model"] for part in doc.gltf["meshes"][node["mesh"]]["primitives"]}
        self.fbx(self.models[SET], doc, "set/set.fbx", "set", lambda index: light if index in own else 1)
        sky = Ref(PICTURE, self.put("set/sky.hdr", self.made.set.file("sky.hdr"), texture(mips=False, repeat=(0, 1))))
        mirrored = Ref(CUBE, self.put("set/around.hdr", _turned_to(self.made.around), texture(cube=True, repeat=(1, 1))))
        seen = Ref(SURFACE, self.put("set/sky.mat", material("sky", parts.PANORAMA, textures={"_MainTex": (sky, None, None)}, colors={"_Tint": rgba((0.5, 0.5, 0.5), 0.5)}, floats={
            "_Exposure": float(written(about["scale"] * light / SKY_TINT)), "_Mapping": 1, "_ImageType": 0, "_Rotation": 180}), written_by_unity(SURFACE)), 2)
        haze = self.haze()
        made = file.object("set", "Set", None, [self.behaviour("set", "StudioSet.cs", {"sky": seen, "around": mirrored, "ambient": light_around(self.made.around), **haze})])
        model = self.models[SET]
        file.instance("model", self.guid("set/set.fbx"), made, root=HERE, name="Model", changes=[
            (imported(model.draws[i], model.nodes[i].path), "m_CastShadows", 0) for i, node in enumerate(doc.gltf["nodes"]) if not node["extras"]["shadow"]])
        for lamp in about["lights"]:
            self.lamp(file, made, lamp)
        if self.urp:
            look = Ref(MAIN, self.put("set/look.asset", parts.look("look", parts.picture(about["finish"], self.about["height"])), written_by_unity(MAIN)), 2)
            file.object("look", "Look", made, [("volume", "MonoBehaviour", parts.component(parts.SCRIPTS["Volume"], {
                "m_IsGlobal": 1, "priority": 1, "blendDistance": 0, "weight": 1, "sharedProfile": look}))])
        guid = self.put("set/set.prefab", file.text(), parts.PREFAB)
        self.prefab.instance("set", guid, root, root=(made.object, made.transform), name="Set")
        return parts.surroundings(seen, mirrored, **haze)

    def haze(self) -> dict[str, Any]:
        about = self.about["set"]
        if not (haze := about["haze"]):
            return {"haze": 0, "hazeColor": rgba((0, 0, 0)), "hazeDensity": 0}
        heights = np.reshape(self.about["camera"]["position"], (-1, 3))[:, 1]
        return {"haze": 1, "hazeColor": rgba(written(np.array(haze["color"]) * about["scale"] * self.about["light"])),
                "hazeDensity": haze["density"] * float(np.exp(-haze["falloff"] * np.maximum(heights, 0)).mean())}

    def lamp(self, file: Prefab, parent: Node, light: dict[str, Any]) -> None:
        most = max(max(light["color"]), 1e-9)
        strength = light["strength"] * most * self.about["light"] / math.pi
        far = math.dist(light["at"], light["to"]) if "to" in light else None
        kind, shape = light["type"], {}
        if kind != "sun":
            shape["reach"] = reach(light, self.about["light"])
            # URP measures a pixel of the shadow where the reach ends, and that of a bright lamp ends far behind what it lights.
            shape["bias"] = min(1.0, (far or USUAL) / shape["reach"])
            if not self.urp:  # there it is 1 / (1 + 25 * (metres / reach) ** 2): as bright as in the app where it is aimed at
                shape["reach"] = 5 * far if far and not light.get("range") else shape["reach"]
                strength *= 50 / shape["reach"] ** 2
        if kind in ("area", "spot"):
            kind, shape = "spot", shape | opening(light, self.urp)
        if not self.urp and not unity_project.linear_lamps(self.made.project):
            strength = float(written(strength))
        rows = [("light", "Light", parts.light(kind, written(np.array(light["color"]) / most), strength, shadow=light["shadow"], urp=self.urp, **shape))]
        rows += [("data", "MonoBehaviour", parts.light_data())] if self.urp else []
        file.object(f"lamp {light['id']}", light["node"], parent, rows, position=there(np.array(light["at"], float), "translation"),
                    rotation=_looking(turned(towards(light["at"], light["to"]))[None])[0] if far else (0, 0, 0, 1))

    # ------------------------------------------------------------------------------------------------------ the level
    def level(self, root: Node, title: str, surroundings: dict[str, Any]) -> bytes:
        """A scene of Unity that plays it: with the sky and the light of the set, and with the first picture before it plays."""
        file, director = Prefab("level"), self.prefab.component("scene", "director")
        file.put("RenderSettings", 2, surroundings)
        file.put("LightmapSettings", 3, parts.NOTHING_BAKED)
        playable = bool(self.about.get("controls"))
        changes = [(director, "m_InitialState", int(not playable)), (director, "m_WrapMode", 0), (self.prefab.id(f"shot {self.about['shots'][0]['id']}"), "m_IsActive", 1)]
        if playable:
            changes.append((self.prefab.component("controls", "input"), "runOnStart", 1))
        made = file.instance("scene", self.guid(f"{NAME}.prefab"), None, root=(root.object, root.transform), name=title, changes=changes)
        ears = file.object("listener", "Listener", None, [("listener", "AudioListener", {})])
        file.put("SceneRoots", 9223372036854775807, {"m_ObjectHideFlags": 0, "m_Roots": [Ref(made.at), Ref(ears.transform)]})
        return file.text()


# ---------------------------------------------------------------------------------------------------------------- sums
def _stands(row: dict[str, Any]) -> dict[str, Any]:
    return {"position": there(np.array(row["position"], float), "translation"), "rotation": there(turned(around(row["turn"])), "rotation"), "scale": [row["scale"]] * 3}


def opening(light: dict[str, Any], urp: bool) -> dict[str, float]:
    """The degrees of the spot of Unity that shines as a spot or a lamp with an area does in the app."""
    if light["type"] == "area":  # falls off to its sides nearly as the cosine does, and gives as much light in all
        half = math.radians(WIDEST if urp and not light["shadow"] else SHADED) / 2
        inner = 0.75 - math.cos(half) / 2
    else:  # half as bright as in its middle at the same angle
        half = math.radians(min(WIDEST, light["angle"])) / 2
        inner = math.cos(half) + (math.cos(half * (1 - SOFT_EDGE)) - math.cos(half)) * math.sqrt(0.5)
    return {"angle": math.degrees(2 * half), "inner": 2 * math.degrees(math.acos(inner))}


def _looking(rows: np.ndarray) -> np.ndarray:
    """Rotations of what looks along its -z in the scene, as those of what looks along its +z in Unity: turned half around its up."""
    x, y, z, w = there(np.asarray(rows, float), "rotation").T
    return np.stack([-z, w, x, -y], -1)


def _written_out(raw: bytes, nodes: list[dict[str, Any]]) -> bytes:
    """The model of a set with every copy a node, and with every node what the set says of it."""
    about, doc = {node["name"]: node for node in nodes}, read_glb_bytes(raw)
    for node in doc.gltf["nodes"]:
        said = about[node["name"]]
        node["extras"] = {"shadow": said["shadow"], "model": bool(said.get("model"))}
    return with_copies(write_glb_bytes(doc))


def _turned_to(file: Path) -> bytes:
    """A picture of what is all around, turned to where Unity begins when it makes a cube of it."""
    seen = sets.pixels(file)
    return sets.radiance(np.roll(seen, -seen.shape[1] // 4, axis=1))


def light_around(file: Path) -> list[float]:
    """What a matt surface gets from the light of a picture around it, as the 27 numbers of a SphericalHarmonicsL2."""
    seen = sets.pixels(file).astype(float)
    rows, columns = seen.shape[:2]
    up, side = (0.5 - (np.arange(rows) + 0.5) / rows) * np.pi, ((np.arange(columns) + 0.5) / columns - 0.5) * 2 * np.pi
    flat, y = np.cos(up)[:, None], np.broadcast_to(np.sin(up)[:, None], (rows, columns))
    x, z = -flat * np.cos(side), flat * np.sin(side)
    shares = [(1, 1), (2, y), (2, z), (2, x), (15 / 4, x * y), (15 / 4, y * z), (5 / 16, 3 * z * z - 1), (15 / 4, x * z), (15 / 16, x * x - y * y)]
    weight = flat / (flat.sum() * columns)
    return [float((seen[..., color] * weight * axis).sum() * share) for color in range(3) for share, axis in shares]
